"""Binary hierarchical RCA with configurable paper-core rewards: train, predict, score, verify."""
import argparse,collections,csv,datetime,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import para as config
import data_utils as du
from data_utils import dump,seed,sha256,parse_label
from RL_brain_dqn import Agents,InitialReplay
torch.set_num_threads(1)
class Simulation:
 def __init__(self,data,igat_path=None):
  self.B=data['B'];self.Y=data['Y'].astype(bool);self.ids=data['ids'];self.rows=data['rows'];self.roots=data['roots']
  self.model=du.load_model(igat_path);self.cache={}
 def predict(self,ix,pairs):
  keys=[int(i)*3328+int(n)*52+int(f) for i,(n,f) in zip(ix,pairs)]
  missing=[j for j,k in enumerate(keys) if k not in self.cache]
  if missing:
   jj=np.array(missing);pred=du.predict(self.model,self.B,ix[jj],pairs[jj])
   for j,p in zip(jj,pred):self.cache[keys[j]]=np.packbits(p)
  return np.stack([np.unpackbits(self.cache[k]).reshape(64,52).astype(bool) for k in keys])
def _base_reward(states,pred,pairs,roots,scheme):
 y=states.reshape(len(states),-1).astype(float);p=pred.reshape(len(states),-1).astype(float);sse=((y-p)**2).sum(1);sst=((y-y.mean(1,keepdims=True))**2).sum(1)
 r2=np.where(sst>0,1-sse/np.maximum(sst,1e-30),np.where(sse==0,1.,0.));exact=(pairs==roots).all(1);metric=pairs[:,1]==roots[:,1];service=pairs[:,0]==roots[:,0]
 rv=-config.INTERVENTION_COST+(states&pred).sum((1,2))+config.GOODNESS_WEIGHT*(r2-1)+config.SERVICE_ROOT_PAIR_BONUS*exact
 root_metric_count=np.ones(len(roots),dtype=int) # training Gamma has ONE root pair
 rm=np.where(metric,config.METRIC_MATCH_REWARD/root_metric_count,-config.METRIC_MISMATCH_PENALTY)+config.METRIC_ROOT_PAIR_BONUS*exact
 if scheme=='service_credit':rv=rv+10*service;rm=rm+10*service
 return rm,rv

def reward(states,pred,pairs,roots,scheme=config.REWARD_SCHEME):
    # Keep reference operation order (base count, then correction), avoiding
    # floating-point changes from simplifying the expression to0.2*count.
    rm,rv=_base_reward(states,pred,pairs,roots,scheme)
    rv=rv+(config.RECOVERED_WEIGHT-1.)*(states&pred).sum((1,2))
    if scheme=="service_credit":
        credit=(config.SERVICE_CREDIT-10.)*(pairs[:,0]==roots[:,0])
        rm=rm+credit;rv=rv+credit
    return rm,rv
def rollout(env,indices,agents,*,training=False,buffer=None,rng=None,explore=0.,scheme='paper',max_steps=10,candidates='initial'):
  if rng is None:rng=np.random.default_rng(0)
  states=env.Y[indices].copy();initial=states.copy();used=np.zeros_like(states);visited=np.zeros((len(indices),64),bool)
  logs=[[] for _ in indices];traces=[[] for _ in indices];losses=[];support=initial
  if candidates=='initial_callees':
   adjacency=np.zeros((64,64),np.int16)
   for a,b in config.edges:adjacency[a,b]=1
   support=initial|(np.einsum('uv,num->nvm',adjacency,initial.astype(np.int16))>0)
  for step in range(max_steps):
   available=(support if candidates in ['initial','initial_callees'] else states)&~used
   available[~states.any((1,2))]=False
   metric,node=agents.choose(states,available,explore if training else 0.,rng);active=np.flatnonzero(node>=0)
   if not len(active):break
   pairs=np.stack([node[active],metric[active]],1);pred=env.predict(indices[active],pairs)
   nxt=states.copy();nxt[active]&=~pred;used[active,node[active],metric[active]]=True
   following=(support if candidates in ['initial','initial_callees'] else nxt)&~used
   done=(~nxt.any((1,2)))|(~following.any((1,2)))|(step+1==max_steps);following[done]=False
   if training:
    roots=env.roots[indices[active]].astype(int);rm,rv=reward(states[active],pred,pairs,roots,scheme)
    # Eq21-30 coefficients stay constant for ALL paper reward terms.
    # Only the explicitly additional SERVICE credit may decay after discovery.
    was_found=visited[active,roots[:,0]]
    scale=np.where(was_found,config.POST_ROOT_EXTRA_SERVICE_WEIGHT,1.)
    extra_adjustment=(scale-1.)*config.SERVICE_CREDIT*(pairs[:,0]==roots[:,0])
    rm=rm+extra_adjustment;rv=rv+extra_adjustment
   for j,i in enumerate(active):
    logs[i].append((int(node[i]),int(metric[i])));trace=dict(step=step+1,service_id=int(node[i]),feature_id=int(metric[i]),remaining=int(nxt[i].sum()),recovered=int((states[i]&pred[j]).sum()),done=bool(done[i]))
    if training:
     trace.update(metric_reward=float(rm[j]),service_reward=float(rv[j]))
     t=(np.packbits(states[i]),int(metric[i]),int(node[i]),float(rm[j]),float(rv[j]),np.packbits(nxt[i]),np.packbits(following[i]),bool(done[i]))
     buffer.append_with_step(t,step)
    traces[i].append(trace);visited[i,node[i]]=True
   if training and len(buffer)>=config.min_size:losses.append(agents.update(buffer,rng))
   states=nxt
  return logs,traces,losses

def summarize(records,key='ranked_pairs'):
 groups=defaultdict(list)
 for r in records:
  rank=list(dict.fromkeys(n for n,m in r[key]));root=int(r['root_service_id']);groups[r['event_id']].append([int(root in rank[:k]) for k in [1,3,5]])
 return dict(events=len(groups),samples=len(records),event_macro=dict(zip(['Top1','Top3','Top5'],map(float,np.mean([np.mean(v,0) for v in groups.values()],0)))))

def _training_evaluate(env,agents,*,data,config,formal=False):
 records=[];frame_times=None
 if formal:
  import pandas as pd
  frame_times=pd.read_csv(du.c.CSV_PATH,usecols=['Time']).Time
 for start in range(0,len(env.Y),32):
  ii=np.arange(start,min(start+32,len(env.Y)));logs,traces,_=rollout(env,ii,agents,max_steps=config['max_steps'],candidates=config['candidates'])
  for i,pairs,trace in zip(ii,logs,traces):
   excluded=set(pairs);other=[tuple(map(int,p)) for p in np.argwhere(env.Y[i]) if tuple(map(int,p)) not in excluded]
   if 'V' in data.files:
    dev=np.abs(data['V'][i]-data['B'][i]);other.sort(key=lambda p:(-dev[p],p))
   else:other.sort()
   root=int(env.roots[i] if formal else env.roots[i,0])
   r=dict(event_id=str(env.ids[i]),source_row_id=int(env.rows[i]),root_service_id=root,executed_pairs=pairs,ranked_pairs=pairs+other,trace=trace)
   if formal:r.update(Time=str(frame_times.iloc[int(env.rows[i])]),reference_label=[root,'*'],dataset_split='test')
   records.append(r)
 return dict(full=summarize(records),executed_only=summarize(records,'executed_pairs')),records
def service_ranking(pairs):
    if not isinstance(pairs, list):
        raise ValueError('ranked_pairs must be a list, including for empty predictions')
    seen, services = set(), []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('Malformed predicted service-metric pair')
        node, feature = pair
        if type(node) is not int or type(feature) is not int:
            raise ValueError('Prediction IDs must be integers')
        if not (0 <= node < len(config.nodes) and 0 <= feature < len(config.feature_types)):
            raise ValueError('Prediction ID out of range')
        if node not in seen:
            seen.add(node)
            services.append(node)
    return services

def expected_single_events(path):
    events = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for event in csv.DictReader(stream):
            if event['kind'] != 'S' or event['dataset_split'] != 'test':
                continue
            key = event['event_id']
            if key in events:
                raise ValueError('Duplicate expected event ID')
            label = parse_label(event['label'], len(config.nodes), len(config.feature_types))
            if not isinstance(label, tuple) or label[1] != '*':
                raise ValueError('Expected single-root service-only label')
            rows = json.loads(event['source_row_ids'])
            if len(rows) != int(event['matched_rows']) or len(rows) != len(set(rows)):
                raise ValueError('Invalid expected row coverage')
            events[key] = dict(root=label[0], rows=set(rows), start=datetime.datetime.fromisoformat(event['start']),
                               end=datetime.datetime.fromisoformat(event['end']))
    if not events:
        raise ValueError('No single-root test events in the mapping')
    return events

def score_single_records(records, expected):
    details, seen = [], set()
    for record in records:
        key = record.get('event_id')
        if key not in expected or record.get('dataset_split') != 'test':
            raise ValueError(f'Prediction is not a permitted S test event: {key}')
        event = expected[key]
        row = record.get('source_row_id')
        if type(row) is not int or row not in event['rows'] or (key, row) in seen:
            raise ValueError(f'Duplicate/unknown source row: {key}, {row}')
        time = datetime.datetime.fromisoformat(record['Time'])
        if not event['start'] <= time < event['end']:
            raise ValueError('Prediction time outside the event half-open interval')
        reference = record.get('reference_label')
        # JSON serializes a single Python tuple as [service_id, "*"].
        if isinstance(reference, list) and len(reference) == 2 and type(reference[0]) is int:
            reference = tuple(reference)
        reference = parse_label(reference, len(config.nodes), len(config.feature_types))
        if reference != (event['root'], '*'):
            raise ValueError('Reference label does not match the independent event mapping')
        if 'ranked_pairs' not in record:
            raise ValueError('Missing ranked_pairs')
        ranked = service_ranking(record['ranked_pairs'])
        rank = ranked.index(event['root']) + 1 if event['root'] in ranked else None
        details.append(dict(event_id=key, source_row_id=row, Time=record['Time'],
            root_service_id=event['root'], root_service=config.nodes[event['root']],
            root_service_rank=rank, Top1=int(rank is not None and rank <= 1),
            Top3=int(rank is not None and rank <= 3), Top5=int(rank is not None and rank <= 5),
            service_ranking=json.dumps(ranked),
            service_names=json.dumps([config.nodes[n] for n in ranked], ensure_ascii=False)))
        seen.add((key, row))
    required = {(key, row) for key, event in expected.items() for row in event['rows']}
    if seen != required:
        raise ValueError(f'Incomplete test results: missing {len(required - seen)} rows; wait for localization to finish')
    details.sort(key=lambda d: (d['Time'], d['source_row_id']))
    grouped = collections.defaultdict(list)
    for detail in details:
        grouped[detail['event_id']].append(detail)
    event_scores = []
    for key in sorted(expected):
        rows = grouped[key]
        event_scores.append(dict(event_id=key, root_service=config.nodes[expected[key]['root']],
            samples=len(rows), **{f'Top{k}': sum(row[f'Top{k}'] for row in rows) / len(rows) for k in [1, 3, 5]}))
    summary = dict(events=len(expected), samples=len(details), level='service',
        deduplication='first occurrence of each service in ranked_pairs',
        ranking_source='full ranked_pairs, including supplementary pairs',
        primary_aggregation='mean sample hit rate within each event, then equal mean across events',
        event_macro={f'Top{k}': sum(row[f'Top{k}'] for row in event_scores) / len(event_scores) for k in [1, 3, 5]},
        sample_micro={f'Top{k}': sum(row[f'Top{k}'] for row in details) / len(details) for k in [1, 3, 5]},
        empty_rankings=sum(json.loads(row['service_ranking']) == [] for row in details),
        missing_rows=0, duplicate_rows=0)
    return summary, details, event_scores

def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

DEFAULT_K=(1,3,5,10)
def multi_reference(value):
    # JSON arrays lose the tuple distinction used by Python/CSV labels.
    if isinstance(value, list):
        value = [tuple(pair) if isinstance(pair, list) else pair for pair in value]
    pairs = parse_label(value, len(config.nodes), len(config.feature_types))
    if not isinstance(pairs, list) or len(pairs) < 2 or any(feature != '*' for _, feature in pairs):
        raise ValueError('Expected a complete multi-root scenario with service-only wildcard labels')
    return pairs

def expected_multi_events(path):
    events, all_rows = {}, set()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for event in csv.DictReader(stream):
            if event['kind'] != 'M' or event['dataset_split'] != 'test':
                continue
            key = event['event_id']
            if key in events:
                raise ValueError('Duplicate expected event ID')
            label = multi_reference(event['label'])
            injected = json.loads(event['roots'])
            if [node for node, _ in label] != [config.nodes.index(root['node']) for root in injected]:
                raise ValueError('Mapping label disagrees with the original injected components')
            rows = json.loads(event['source_row_ids'])
            if (not rows or any(type(row) is not int or row < 0 for row in rows)
                    or len(rows) != int(event['matched_rows']) or len(rows) != len(set(rows))
                    or all_rows.intersection(rows)):
                raise ValueError('Invalid or overlapping expected row coverage')
            all_rows.update(rows)
            start, end = (datetime.datetime.fromisoformat(event[field]) for field in ['start', 'end'])
            if end <= start:
                raise ValueError('Invalid event interval')
            events[key] = dict(roots={node for node, _ in label}, label=label,
                               rows=set(rows), start=start, end=end)
    if not events:
        raise ValueError('No multi-root test events in the mapping')
    return events

def score_multi_records(records, expected, ks=DEFAULT_K):
    if not expected:
        raise ValueError('No expected test scenarios')
    ks = tuple(ks)
    if not ks or any(type(k) is not int or k <= 0 for k in ks) or len(ks) != len(set(ks)):
        raise ValueError('Top-k values must be unique positive integers')
    details, seen = [], set()
    for record in records:
        key = record.get('event_id')
        if key not in expected or record.get('dataset_split') != 'test':
            raise ValueError(f'Prediction is not a permitted M test event: {key}')
        event = expected[key]
        row = record.get('source_row_id')
        if type(row) is not int or row not in event['rows'] or (key, row) in seen:
            raise ValueError(f'Duplicate/unknown source row: {key}, {row}')
        time = datetime.datetime.fromisoformat(record['Time'])
        if not event['start'] <= time < event['end']:
            raise ValueError('Prediction time outside the event half-open interval')
        if multi_reference(record.get('reference_label')) != event['label']:
            raise ValueError('Reference scenario differs from the independent event mapping')
        if 'ranked_pairs' not in record:
            raise ValueError('Missing ranked_pairs')
        ranked = service_ranking(record['ranked_pairs'])
        roots = event['roots']
        if not roots:
            raise ValueError('A multi-root scenario must have known root services')
        root_ranks = {node: ranked.index(node) + 1 if node in ranked else None for node in sorted(roots)}
        detail = dict(event_id=key, source_row_id=row, Time=record['Time'],
            root_service_ids=json.dumps(sorted(roots)),
            root_services=json.dumps([config.nodes[node] for node in sorted(roots)], ensure_ascii=False),
            root_service_count=len(roots), root_pair_count=len(event['label']),
            root_service_ranks=json.dumps(root_ranks),
            service_ranking=json.dumps(ranked),
            service_names=json.dumps([config.nodes[node] for node in ranked], ensure_ascii=False))
        for k in ks:
            found = len(roots.intersection(ranked[:k]))
            detail.update({f'FoundRoots@{k}': found, f'AllRootsHit@{k}': int(found == len(roots)),
                           f'RootRecall@{k}': found / len(roots), f'AnyRootHit@{k}': int(found > 0)})
        details.append(detail)
        seen.add((key, row))
    required = {(key, row) for key, event in expected.items() for row in event['rows']}
    if seen != required:
        raise ValueError(f'Incomplete test results: missing {len(required - seen)} rows; wait for localization to finish')
    details.sort(key=lambda d: (d['Time'], d['source_row_id']))
    grouped = collections.defaultdict(list)
    for detail in details:
        grouped[detail['event_id']].append(detail)
    metric_fields = [f'{metric}@{k}' for metric in ['AllRootsHit', 'RootRecall', 'AnyRootHit'] for k in ks]
    event_scores = []
    for key in sorted(expected):
        rows = grouped[key]
        event_scores.append(dict(event_id=key,
            root_service_ids=json.dumps(sorted(expected[key]['roots'])),
            root_services=json.dumps([config.nodes[node] for node in sorted(expected[key]['roots'])], ensure_ascii=False),
            root_service_count=len(expected[key]['roots']), root_pair_count=len(expected[key]['label']),
            samples=len(rows), **{field: sum(row[field] for row in rows) / len(rows) for field in metric_fields}))

    def aggregate(rows):
        return {metric: {f'Top{k}': sum(row[f'{metric}@{k}'] for row in rows) / len(rows) for k in ks}
                for metric in ['AllRootsHit', 'RootRecall', 'AnyRootHit']}

    summary = dict(events=len(expected), samples=len(details), level='distinct root services', top_k=list(ks),
        deduplication='first occurrence of each service in full ranked_pairs, including supplementary pairs',
        primary_metric='AllRootsHit: all distinct true root services must occur in the top-k',
        partial_metric='RootRecall: found distinct root services / total distinct root services',
        any_metric='AnyRootHit: at least one true root service occurs in the top-k',
        primary_aggregation='mean per-sample scores inside each event, then equal mean across events; no single event ranking is constructed',
        event_macro=aggregate(event_scores), sample_micro=aggregate(details),
        root_service_count_distribution=dict(collections.Counter(len(event['roots']) for event in expected.values())),
        root_pair_count_distribution=dict(collections.Counter(len(event['label']) for event in expected.values())),
        empty_rankings=sum(json.loads(row['service_ranking']) == [] for row in details),
        missing_rows=0, duplicate_rows=0)
    return summary, details, event_scores


def train_policy(run_dir,igat_path=config.IGAT_MODEL_PATH,compare_reference=False):
    out=Path(run_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    du.check_mapping_authority();seed(config.SEED)
    data=np.load(config.TRAIN_CACHE);env=Simulation(data,igat_path)
    agents=Agents(config.GAMMA)
    for opt in [agents.mo,agents.so]:
        for group in opt.param_groups:group['lr']=config.DQN_LEARNING_RATE
    rng=np.random.default_rng(config.SEED);buffer=InitialReplay(maxlen=config.REPLAY_CAPACITY)
    cfg=dict(config.TRAINING_CONFIG)
    cfg.update(passes=config.HRL_TRAIN_PASSES,gamma=config.GAMMA,max_steps=config.MAX_INTERVENTION_STEPS,
               replay_capacity=config.REPLAY_CAPACITY,seed=config.SEED,learning_rate=config.DQN_LEARNING_RATE,
               recovered_weight=config.RECOVERED_WEIGHT,extra_service_credit=config.SERVICE_CREDIT,
               state_shape=[64,52],selection='fixed final epoch; no formal test loaded during training')
    dump(out/'config.json',cfg);history=[];start=time.time()
    for epoch in range(1,config.HRL_TRAIN_PASSES+1):
        explore=max(config.EXPLORATION_END,config.EXPLORATION_START-
            (config.EXPLORATION_START-config.EXPLORATION_END)*(epoch-1)/max(1,config.HRL_TRAIN_PASSES-1))
        order=np.concatenate([np.flatnonzero(env.ids==e) for e in rng.permutation(np.unique(env.ids))])
        ll=[];count=0
        for begin in range(0,len(order),config.ENV_BATCH_SIZE):
            _,trace,loss=rollout(env,order[begin:begin+config.ENV_BATCH_SIZE],agents,training=True,
                buffer=buffer,rng=rng,explore=explore,scheme=config.REWARD_SCHEME,
                max_steps=config.MAX_INTERVENTION_STEPS,candidates=config.CANDIDATES)
            count+=sum(map(len,trace));ll.extend(loss)
        record=dict(epoch=epoch,updates=agents.updates,transitions=count,exploration=explore,
                    seconds=time.time()-start,cache_entries=len(env.cache))
        if ll:record.update(metric_td_loss=float(np.mean(ll,0)[0]),service_td_loss=float(np.mean(ll,0)[1]))
        if epoch in [1,10,25,50,config.HRL_TRAIN_PASSES]:
            score,_=_training_evaluate(env,agents,data=data,config=cfg);record['training']=score
            print('HRL',json.dumps(record),flush=True)
        history.append(record);dump(out/'training_history.json',history)
    agents.save(out/'final.pt',cfg,igat_path=igat_path)
    if compare_reference:
        saved=torch.load(config.HRL_MODEL_PATH,map_location='cpu',weights_only=True)
        for name in ['metric','service','metric_target','service_target']:
            actual=getattr(agents,name).state_dict()
            assert set(actual)==set(saved[name])
            assert all(torch.equal(v,saved[name][k]) for k,v in actual.items()),f'{name} differs'
        assert agents.updates==saved['updates']
        dump(out/'training_verification.json',dict(all_four_networks_bit_exact=True,updates=agents.updates))
        print('All four retrained DQN networks match reference exactly',flush=True)
    return out/'final.pt'


def load_policy(policy_path=config.HRL_MODEL_PATH,igat_path=config.IGAT_MODEL_PATH):
    saved=torch.load(policy_path,map_location='cpu',weights_only=True)
    assert sha256(igat_path)==saved['igat_sha256'],'Policy/IGAT hash mismatch'
    cfg=saved['config']
    assert cfg.get('post_root_label_weight',1.)==config.POST_ROOT_LABEL_WEIGHT,'Post-root reward mismatch'
    assert cfg.get('post_root_extra_service_weight')==config.POST_ROOT_EXTRA_SERVICE_WEIGHT
    assert cfg.get('td_huber_delta',1.)==getattr(config,'TD_HUBER_DELTA',1.)
    assert cfg['effective_reward_parameters']=={k:float(getattr(config,k)) for k in config.REWARD_PARAMETER_KEYS}
    assert cfg['replay_sampling']==config.REPLAY_SAMPLING,'Replay configuration mismatch'
    expected=dict(state_shape=[64,52],metric_network='ContextMetricQ',service_network='ContextServiceQ',
                  scheme=config.REWARD_SCHEME,candidates=config.CANDIDATES,
                  gamma=config.GAMMA,max_steps=config.MAX_INTERVENTION_STEPS,
                  recovered_weight=config.RECOVERED_WEIGHT,extra_service_credit=config.SERVICE_CREDIT,
                  learning_rate=config.DQN_LEARNING_RATE,replay_capacity=config.REPLAY_CAPACITY,
                  seed=config.SEED,passes=config.HRL_TRAIN_PASSES,
                  mem_mad_threshold_coefficient=config.MEM_MAD_THRESHOLD_COEFFICIENT)
    for k,v in expected.items():assert cfg[k]==v,f'Policy/config mismatch: {k}'
    agents=Agents(cfg['gamma'])
    for name in ['metric','service','metric_target','service_target']:
        getattr(agents,name).load_state_dict(saved[name]);getattr(agents,name).eval()
    agents.updates=saved['updates']
    return agents,cfg


def predict_records(kind,policy_path=config.HRL_MODEL_PATH,igat_path=config.IGAT_MODEL_PATH,permuted_roots=False):
    du.check_mapping_authority()
    agents,cfg=load_policy(policy_path,igat_path);before=agents.updates
    data=np.load(config.S_CACHE if kind=='S' else config.M_CACHE)
    env=Simulation(data,igat_path)
    if permuted_roots:env.roots=np.roll(env.roots,1,axis=0)+1
    elif kind=='M':assert not env.roots.any()
    columns=[n+'_'+f for n in config.nodes for f in config.feature_types]
    frame=pd.read_csv(config.CSV_PATH,usecols=['Time']+columns)
    times=frame.Time
    values=frame[columns].to_numpy(float).reshape(-1,64,52)
    records=[]
    for start in range(0,len(env.Y),config.ENV_BATCH_SIZE):
        ii=np.arange(start,min(start+config.ENV_BATCH_SIZE,len(env.Y)))
        logs,traces,_=rollout(env,ii,agents,max_steps=cfg['max_steps'],candidates=cfg['candidates'])
        for i,pairs,trace in zip(ii,logs,traces):
            ranked=du.supplement_ranking(pairs,env.Y[i],env.B[i],values[int(env.rows[i])])
            rec=dict(event_id=str(env.ids[i]),source_row_id=int(env.rows[i]),Time=str(times.iloc[int(env.rows[i])]),
                     dataset_split='test',executed_pairs=pairs,ranked_pairs=ranked,trace=trace,
                     supplementary_pair_count=len(ranked)-len(pairs))
            records.append(rec)
    # Ground truth is attached only after ALL decisions are finished.
    expected=expected_single_events(config.EVENT_MAPPING_PATH) if kind=='S' else expected_multi_events(config.EVENT_MAPPING_PATH)
    for rec in records:
        event=expected[rec['event_id']]
        rec['reference_label']=[event['root'],'*'] if kind=='S' else event['label']
        if kind=='S':rec['root_service_id']=event['root']
    assert agents.updates==before
    return records


def evaluate_records(kind,records):
    if kind=='S':return score_single_records(records,expected_single_events(config.EVENT_MAPPING_PATH))
    return score_multi_records(records,expected_multi_events(config.EVENT_MAPPING_PATH))


def write_predictions(path,records):
    path=Path(path)
    if path.exists():raise FileExistsError(f'Refuse overwrite: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for rec in records:f.write(json.dumps(rec)+'\n')


def verify(replay_dir=None):
    """Check local bundle hashes and optionally rerun all frozen predictions."""
    du.check_mapping_authority()
    report=json.loads((config.RESULTS_DIR/'verification.json').read_text(encoding='utf-8'))
    assert report['status']=='complete','Bundle validation is not complete'
    import sys
    for name in ['para','data_utils','more_signal','RL_brain_dqn']:
        assert Path(sys.modules[name].__file__).resolve().parent==config.ROOT,'Nonlocal module: '+name
    for relative,digest in report['bundle_sha256'].items():
        assert sha256(config.ROOT/relative)==digest,f'Bundle changed: {relative}'
    assert sha256(config.CSV_PATH)==report['metrics_csv_sha256']
    du.load_checkpoint(config.IGAT_MODEL_PATH,'IGAT',config);load_policy()
    for name,count in [('train.npz',604),('test_single.npz',440),('test_multi.npz',1290)]:
        data=np.load(config.DATA_DIR/name)
        assert data['Y'].shape==(count,64,52) and data['Y'].dtype==np.bool_
    if replay_dir:
        out=Path(replay_dir).resolve();out.mkdir(parents=True,exist_ok=False)
        for kind,summary_name in [('S','single_summary.json'),('M','multi_summary.json')]:
            actual=predict_records(kind)
            old=[json.loads(t) for t in (config.RESULTS_DIR/(kind+'_predictions.jsonl')).read_text(encoding='utf-8').splitlines()]
            assert json.loads(json.dumps(actual))==old,kind+' predictions differ'
            summary,_,_=evaluate_records(kind,actual)
            assert json.loads(json.dumps(summary))==json.loads((config.RESULTS_DIR/summary_name).read_text(encoding='utf-8'))
            write_predictions(out/(kind+'_predictions.jsonl'),actual);dump(out/summary_name,summary)
        dump(out/'verification.json',dict(predictions_and_summaries_exact=True))
    print(json.dumps(dict(bundle_hashes_match=True,authoritative_labels_match=True,replayed=bool(replay_dir))))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['train','predict','evaluate','verify'],required=True)
    parser.add_argument('--kind',choices=['S','M'])
    parser.add_argument('--policy',default=str(config.HRL_MODEL_PATH))
    parser.add_argument('--igat',default=str(config.IGAT_MODEL_PATH))
    parser.add_argument('--run-dir');parser.add_argument('--output')
    parser.add_argument('--predictions');parser.add_argument('--compare-reference',action='store_true')
    parser.add_argument('--replay-dir',help='Fresh directory for complete prediction and trace verification')
    args=parser.parse_args()
    if args.mode=='train':
        if not args.run_dir:parser.error('--run-dir is required; reference models are never overwritten')
        train_policy(args.run_dir,args.igat,args.compare_reference)
    elif args.mode=='predict':
        if not args.kind or not args.output:parser.error('--kind and --output are required')
        write_predictions(args.output,predict_records(args.kind,args.policy,args.igat))
    elif args.mode=='evaluate':
        if not args.kind or not args.predictions:parser.error('--kind and --predictions are required')
        with Path(args.predictions).open(encoding='utf-8') as f:records=[json.loads(x) for x in f if x.strip()]
        summary,_,_=evaluate_records(args.kind,records)
        if args.output:
            if Path(args.output).exists():raise FileExistsError(args.output)
            dump(args.output,summary)
        print(json.dumps(summary),flush=True)
    else:verify(args.replay_dir)


if __name__=='__main__':main()
