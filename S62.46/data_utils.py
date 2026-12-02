"""Shared data contract and checkpoint metadata; importing never starts training."""
import ast
import csv
import hashlib
import json
import numbers
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ARCHITECTURE_VERSION = 'component_attention_standardized_v3'


def fit_baseline_scaler(baselines, training_rows):
    """Per-metric mean/std across training graphs and components; no test fitting."""
    rows = np.asarray(training_rows)
    if rows.ndim != 1 or not len(rows) or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError('Explicit integer training row IDs are required')
    if len(set(rows.tolist())) != len(rows):
        raise ValueError('Duplicate rows in scaler fitting')
    source = np.asarray(baselines)
    if source.ndim != 3 or (rows < 0).any() or (rows >= len(source)).any():
        raise ValueError('Invalid training baseline tensor/row IDs')
    selected = np.asarray(source[rows], dtype=np.float64)
    if not np.isfinite(selected).all():
        raise ValueError('Scaler fitting requires finite, available training baselines')
    flattened = selected.reshape(-1, selected.shape[-1])
    mean = flattened.mean(axis=0)
    scale = flattened.std(axis=0, ddof=0)
    constant = flattened.min(axis=0) == flattened.max(axis=0)
    # Detect exact constants explicitly: summation roundoff must not create tiny scales.
    mean[constant] = flattened[0, constant]
    scale[constant | (scale == 0)] = 1.
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid fitted input normalization')
    return dict(method='per_metric_training_baseline_mean_std', ddof=0,
                fit_scope='training_rows_only', mean=mean.tolist(), scale=scale.tolist(),
                constant_feature_indices=np.flatnonzero(constant).tolist(),
                fit_graph_count=len(rows), fit_component_count=selected.shape[1])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(value, num_nodes=None, num_features=None):
    """Preserve single pairs / scenario lists; '*' is an evaluation-only marker."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f'Invalid label: {value!r}') from error
    is_single = isinstance(value, tuple)
    pairs = [value] if is_single else value
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f'Label must be a pair or a nonempty list of pairs: {value!r}')
    checked = []
    for pair in pairs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f'Invalid root-cause pair: {pair!r}')
        node, feature = pair
        if isinstance(node, bool) or not isinstance(node, numbers.Integral):
            raise ValueError('Service ID must be an integer')
        node = int(node)
        if isinstance(feature, bool) or not (isinstance(feature, numbers.Integral) or feature == '*'):
            raise ValueError('Metric ID must be an integer or the string "*"')
        feature = int(feature) if isinstance(feature, numbers.Integral) else feature
        if (node, feature) == (-1, -1):
            if len(pairs) != 1:
                raise ValueError('Normal sentinel cannot be mixed with fault roots')
        elif node < 0 or (num_nodes is not None and node >= num_nodes):
            raise ValueError('Service ID out of range')
        elif feature != '*' and (feature < 0 or (num_features is not None and feature >= num_features)):
            raise ValueError('Metric ID out of range')
        checked.append((node, feature))
    return checked[0] if is_single else checked


def root_pairs(value):
    parsed = parse_label(value)
    if parsed is None:
        return []
    return [parsed] if isinstance(parsed, tuple) else parsed


def training_roots(value):
    pairs = root_pairs(value)
    if not pairs or any(node < 0 or not isinstance(feature, int) for node, feature in pairs):
        raise ValueError('Training requires explicit integer service-metric ground truth')
    return tuple(pairs)


@dataclass(frozen=True)
class FaultEvent:
    event_id: str
    kind: str
    split: str
    start: str
    end: str
    rows: tuple
    label: object
    confidence: str


def load_metrics(csv_path, nodes, features, event_mapping_path):
    """Validate the full chronology before selecting any training/test samples."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = ['Time', 'label'] + [f'{n}_{f}' for n in nodes for f in features] + ['dataset_split']
    with path.open(encoding='utf-8-sig', newline='') as stream:
        if next(csv.reader(stream)) != expected:
            raise ValueError('CSV columns/order differ from para.py')
    frame = pd.read_csv(path, encoding='utf-8-sig', dtype={'Time': str, 'label': str, 'dataset_split': str})
    frame['dataset_split'] = frame['dataset_split'].fillna('')
    if not frame['dataset_split'].isin(['', 'train', 'test']).all():
        raise ValueError('Unknown dataset_split')
    timestamps = pd.to_datetime(frame['Time'], errors='raise')
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing or timestamps.duplicated().any():
        raise ValueError('Time must be valid, unique and strictly increasing')
    values = frame[expected[2:-1]].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError('CSV contains Inf; this entry point does not impute data')
    labels = [parse_label(v, len(nodes), len(features)) for v in frame['label']]
    frame['label'] = pd.Series(labels, index=frame.index, dtype=object)
    time_values = timestamps.to_numpy(dtype='datetime64[ns]')
    assigned = np.zeros(len(frame), dtype=bool)
    event_ids, events = set(), []
    with Path(event_mapping_path).open(encoding='utf-8-sig', newline='') as stream:
        for record in csv.DictReader(stream):
            event_id = record['event_id']
            if event_id in event_ids:
                raise ValueError(f'Duplicate event ID: {event_id}')
            event_ids.add(event_id)
            start, end = np.datetime64(record['start'], 'ns'), np.datetime64(record['end'], 'ns')
            if end <= start:
                raise ValueError(f'Invalid event interval: {event_id}')
            rows = np.flatnonzero((time_values >= start) & (time_values < end))
            if not len(rows) or len(rows) != int(record['matched_rows']):
                raise ValueError(f'Event timestamp coverage changed: {event_id}')
            if rows.tolist() != json.loads(record['source_row_ids']):
                raise ValueError(f'Event source row mapping changed: {event_id}')
            if assigned[rows].any():
                raise ValueError(f'Overlapping event intervals: {event_id}')
            assigned[rows] = True
            split = record['dataset_split']
            label = parse_label(record['label'], len(nodes), len(features))
            raw_roots = json.loads(record['roots'])
            if [n for n, _ in root_pairs(label)] != [nodes.index(r['node']) for r in raw_roots]:
                raise ValueError(f'Injected service mismatch: {event_id}')
            if split == 'train':
                training_roots(label)
                if record['kind'] != 'S':
                    raise ValueError('Multi-root scenarios must never enter training')
            elif split != 'test' or any(f != '*' for _, f in root_pairs(label)):
                raise ValueError(f'Test labels must be service-only: {event_id}')
            for i in rows:
                if labels[i] != label or frame.iloc[i]['dataset_split'] != split:
                    raise ValueError(f'CSV event label/split mismatch: {event_id}, row {i}')
            events.append(FaultEvent(event_id, record['kind'], split, record['start'], record['end'],
                                     tuple(map(int, rows)), label, record['confidence']))
    for i in np.flatnonzero(~assigned):
        if labels[i] != (-1, -1) or frame.iloc[i]['dataset_split'] != '':
            raise ValueError(f'Background must have (-1,-1) and an empty split: row {i}')
    return frame, events


def model_metadata(config):
    return dict(architecture=ARCHITECTURE_VERSION, nodes=list(config.nodes),
                input_normalization='per_metric_training_baseline_mean_std_ddof0',
                feature_types=list(config.feature_types), edges=[list(e) for e in config.edges],
                In_dim=int(config.In_dim), Out_dim=int(config.Out_dim), feat_dim=int(config.feat_dim),
                hidden_dim=int(config.hidden_dim), n_states=int(config.n_states),
                n_actions=int(config.n_actions), feature_states=int(config.feature_states),
                feature_actions=int(config.feature_actions),
                cold_start_sha256=sha256(config.COLD_START_NPZ_PATH),
                detection=dict(MEM_MAD=config.MEM_MAD_THRESHOLD_COEFFICIENT,other_MAD=3.0,zero_MAD='q99',cold='baseline_unchanged_floor_applied',normal_deviation_floor_sha256=sha256(config.NORMAL_DEVIATION_FLOOR_PATH),floor_method='q90_fallback', historical_threshold_sha256=sha256(config.HISTORICAL_THRESHOLD_PATH), historical_threshold_method='eq8_screened_fault_history'))


def save_checkpoint(path, kind, payload, config):
    import os
    import torch
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    torch.save(dict(format_version=2, kind=kind, metadata=model_metadata(config), **payload), temporary)
    os.replace(temporary, destination)


def load_checkpoint(path, kind, config, device='cpu'):
    import torch
    if not Path(path).is_file():
        raise FileNotFoundError(f'{kind} checkpoint not found: {path}; train it explicitly first')
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get('format_version') != 2 or saved.get('kind') != kind:
        raise ValueError('Unsupported checkpoint format; use the current-dimension training entry point')
    if saved.get('metadata') != model_metadata(config):
        raise ValueError('Checkpoint architecture, node/metric order, graph or cold-start metadata mismatch')
    if kind == 'IGAT':
        state = saved.get('model_state', {})
        stats = saved.get('input_normalization', {})
        if 'normalization_fitted' not in state or not bool(state['normalization_fitted'].item()):
            raise ValueError('IGAT checkpoint has no fitted training input normalization')
        if stats.get('fit_scope') != 'training_rows_only' or stats.get('ddof') != 0:
            raise ValueError('IGAT input normalization fitting scope is invalid')
        for key, field in [('input_mean', 'mean'), ('input_scale', 'scale')]:
            if key not in state:
                raise ValueError('IGAT checkpoint lacks normalization buffers')
            values = state[key].detach().cpu().numpy()
            if values.shape != (len(config.feature_types),) or not np.isfinite(values).all():
                raise ValueError('IGAT input normalization shape or values invalid')
            if not np.array_equal(values, np.asarray(stats.get(field, []), dtype=np.float64)):
                raise ValueError('IGAT saved normalization buffers and statistics disagree')
            if key == 'input_scale' and (values <= 0).any():
                raise ValueError('IGAT input normalization scales must be positive')
    return saved


import random
import torch
import para as c
with np.load(c.NORMAL_DEVIATION_FLOOR_PATH,allow_pickle=False) as _floor_file:
    _NORMAL_DEVIATION_FLOOR = _floor_file['floor'].copy()
    assert _floor_file['nodes'].tolist()==c.nodes and _floor_file['feature_types'].tolist()==c.feature_types
    assert _NORMAL_DEVIATION_FLOOR.shape==(64,52) and np.isfinite(_NORMAL_DEVIATION_FLOOR).all() and (_NORMAL_DEVIATION_FLOOR>=0).all()
with np.load(c.HISTORICAL_THRESHOLD_PATH, allow_pickle=False) as _history:
    _HISTORICAL_THRESHOLD = _history['threshold'].copy()
    assert _history['nodes'].tolist() == c.nodes and _history['feature_types'].tolist() == c.feature_types
    assert _HISTORICAL_THRESHOLD.shape == (64, 52)
    assert not np.isinf(_HISTORICAL_THRESHOLD).any() and not (_HISTORICAL_THRESHOLD < 0).any()
from more_signal import IntervenedGNN_Net
torch.set_num_threads(1)
def dump(path,value):
 Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def seed(value=42):
 random.seed(value);np.random.seed(value);torch.manual_seed(value)
def normal(value):
 try:return ast.literal_eval(str(value))==(-1,-1)
 except (ValueError,SyntaxError):return False
def states(values,normals,rows):
 Y=np.zeros((len(rows),64,52),bool);B=np.zeros((len(rows),64,52),float)
 for i,row in enumerate(rows):
  past=normals[:np.searchsorted(normals,row)][-30:];assert (past<row).all()
  if len(past)==30:
   hist=values[past];baseline=np.median(hist,axis=0);devhist=np.abs(hist-baseline[None]);mad=np.median(devhist,axis=0)
   coefficient=np.full(52,c.MAD_THRESHOLD_COEFFICIENT);coefficient[2]=c.MEM_MAD_THRESHOLD_COEFFICIENT
   threshold=np.where(mad>0,coefficient*c.MAD_NORMAL_CONSISTENCY*mad,np.quantile(devhist,.99,axis=0))
  else:baseline=c.baseline_np;threshold=c.thresholds_np
  threshold=np.maximum(threshold,_NORMAL_DEVIATION_FLOOR)
  threshold=np.where(np.isfinite(_HISTORICAL_THRESHOLD),_HISTORICAL_THRESHOLD,threshold)
  delta=values[row]-baseline;dev=np.abs(delta)
  eligible=np.isfinite(dev)&np.where(threshold==0,dev>0,dev>=threshold)
  eligible[:,0]&=delta[:,0]<0
  for f in [1,2,35]:eligible[:,f]&=delta[:,f]>0
  Y[i]=eligible;B[i]=baseline
 return Y,B
def load_igat(path, device):
    saved = load_checkpoint(path, 'IGAT', c, device)
    model = IntervenedGNN_Net(c.In_dim, c.hidden_dim, c.Out_dim).to(device)
    model.load_state_dict(saved['model_state'])
    return model.eval().requires_grad_(False)

def load_model(path=None):
    return load_igat(path or c.IGAT_MODEL_PATH,"cpu")

def predict(model,B,ix,pairs):
    result=[];edge=torch.tensor(c.edges).t()
    with torch.no_grad():
        for st in range(0,len(ix),32):
            jj=ix[st:st+32];b=torch.tensor(B[jj],dtype=torch.float64);s=torch.zeros_like(b);flags=torch.zeros(len(jj),64,1)
            for j,(n,f) in enumerate(pairs[st:st+32]):s[j,n,f]=1;flags[j,n]=1
            out=model(torch.cat([b,s],2).reshape(-1,104),torch.cat([edge+j*64 for j in range(len(jj))],1),flags.reshape(-1,1),batch=torch.arange(len(jj)).repeat_interleave(64))>0
            result.append(out.reshape(-1,64,52).numpy())
    return np.concatenate(result)


def check_mapping_authority():
    """The user-specified mapping is authoritative; snapshot must match."""
    if not Path(c.EVENT_MAPPING_PATH).is_file():
        raise FileNotFoundError(c.EVENT_MAPPING_PATH)
    if sha256(c.EVENT_MAPPING_PATH) != sha256(c.LOCAL_EVENT_MAPPING_PATH):
        raise ValueError('Authoritative mapping and packaged snapshot differ')


def prepare_caches(output_dir, verify_against=None):
    """Rebuild actual ALL-anomaly masks from raw CSV and the authoritative map."""
    check_mapping_authority()
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=False)
    frame,events=load_metrics(c.CSV_PATH,c.nodes,c.feature_types,c.EVENT_MAPPING_PATH)
    columns=[n+'_'+f for n in c.nodes for f in c.feature_types]
    values=frame[columns].to_numpy(float).reshape(-1,64,52)
    normal_rows=np.flatnonzero(np.array([normal(x) for x in frame.label]))
    report={}
    for key,split,kind,filename in [('train','train','S','train.npz'),('S','test','S','test_single.npz'),('M','test','M','test_multi.npz')]:
        selected=[e for e in events if e.split==split and e.kind==kind]
        items=[(row,e) for e in selected for row in e.rows]
        if kind=='M':items.sort(key=lambda item:item[0])
        rows=np.array([row for row,e in items],int)
        ids=np.array([e.event_id for row,e in items])
        Y,B=states(values,normal_rows,rows)
        roots=(np.array([training_roots(e.label)[0] for row,e in items],int) if split=='train'
               else np.array([root_pairs(e.label)[0][0] for row,e in items],int) if kind=='S'
               else np.zeros((len(items),2),int))
        data=dict(B=B,Y=Y,roots=roots,ids=ids,rows=rows)
        if key in ['train','S']:data['V']=values[rows]
        np.savez_compressed(output_dir/filename,**data)
        if verify_against:
            old=np.load(Path(verify_against)/filename)
            assert set(old.files)==set(data),f'Cache fields differ: {key}'
            for name,value in data.items():
                assert np.array_equal(value,old[name]),f'Rebuilt {key}.{name} differs'
        report[key]=dict(events=len(selected),rows=len(rows),binary_shape=[64,52],all_anomalies_retained=True,
                         baseline_strictly_past_normal=True,reference_exact_match=bool(verify_against))
    dump(output_dir/'rebuild_verification.json',report)
    return report



def supplement_ranking(pairs, initial_y, baseline, values, minimum_services=None):
    """Append unselected INITIAL abnormal pairs by abs(V-B), until 10 distinct services."""
    minimum_services = c.SUPPLEMENT_MIN_SERVICES if minimum_services is None else minimum_services
    ranked = [tuple(map(int,p)) for p in pairs]
    seen = {n for n,f in ranked}
    if len(seen) >= minimum_services:
        return ranked
    excluded = set(ranked)
    dev = np.abs(np.asarray(values,dtype=float)-np.asarray(baseline,dtype=float))
    other = [tuple(map(int,p)) for p in np.argwhere(initial_y)
             if tuple(map(int,p)) not in excluded and np.isfinite(dev[tuple(p)])]
    other.sort(key=lambda p:(-float(dev[p]),p[0],p[1]))
    for pair in other:
        ranked.append(pair);seen.add(pair[0])
        if len(seen) >= minimum_services:
            break
    return ranked

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Rebuild full-binary caches without overwriting')
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--verify-against')
    args=parser.parse_args()
    print(json.dumps(prepare_caches(args.output_dir,args.verify_against)))
