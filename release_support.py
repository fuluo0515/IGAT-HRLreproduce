"""Shared portable paths and verification for the GitHub release."""

import hashlib
import json
import math
import os
from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = Path(os.environ.get('IGAT_HRL_ASSETS', SOURCE_DIR / 'assets')).expanduser().resolve()
METRICS_CSV = Path(os.environ.get('IGAT_HRL_METRICS_CSV', ASSETS_DIR / 'data/metrics_unlabel.csv')).expanduser().resolve()


def prediction_digest(records):
    digest = hashlib.sha256()
    for record in records:
        encoded = json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        digest.update((encoded + '\n').encode('utf-8'))
    return digest.hexdigest()


def verify_release(config, data_utils, load_policy, predict_records, evaluate_records, write_predictions, replay_dir):
    import numpy as np

    manifest = json.loads((SOURCE_DIR / 'reference_assets.json').read_text(encoding='utf-8'))
    reference = manifest['profiles'][config.PROFILE]
    for relative, expected in {**manifest['shared_assets'], reference['policy']: reference['policy_sha256']}.items():
        asset = METRICS_CSV if relative == 'data/metrics_unlabel.csv' else ASSETS_DIR / relative
        if not asset.is_file():
            raise FileNotFoundError(f'Required asset missing: {asset}')
        if data_utils.sha256(asset) != expected:
            raise ValueError(f'Asset does not match the reference: {asset}')

    data_utils.check_mapping_authority()
    data_utils.load_checkpoint(config.IGAT_MODEL_PATH, 'IGAT', config)
    load_policy()
    for name, count in (('train.npz', 604), ('test_single.npz', 440), ('test_multi.npz', 1290)):
        with np.load(config.DATA_DIR / name, allow_pickle=False) as cache:
            if cache['Y'].shape != (count, 64, 52) or cache['Y'].dtype != np.bool_:
                raise ValueError(f'Unexpected binary state shape in {name}')

    if replay_dir:
        out = Path(replay_dir).resolve()
        out.mkdir(parents=True, exist_ok=False)
        for kind, summary_name in (('S', 'single_summary.json'), ('M', 'multi_summary.json')):
            records = predict_records(kind)
            expected = reference['frozen'][kind]
            if prediction_digest(records) != expected['prediction_sha256']:
                raise ValueError(f'{kind} predictions do not match the archived action sequences and rankings')
            summary, _, _ = evaluate_records(kind, records)
            scores = summary['event_macro']
            if kind == 'M':
                scores = scores['AllRootsHit']
            for name, value in expected['top'].items():
                if not math.isclose(scores[name], value, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f'{kind} {name} does not match the reference score')
            write_predictions(out / f'{kind}_predictions.jsonl', records)
            data_utils.dump(out / summary_name, summary)
    print(json.dumps({'variant': config.PROFILE, 'asset_hashes_match': True,
                      'frozen_predictions_and_scores_match': bool(replay_dir)}))
    return manifest
