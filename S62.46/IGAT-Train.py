"""Complete selected IGAT: Adam19 then L-BFGS200, unchanged binary BCE."""
import argparse,json
from pathlib import Path
import numpy as np,torch
import para as config
from more_signal import IntervenedGNN_Net
from data_utils import seed,dump,fit_baseline_scaler,save_checkpoint,sha256,check_mapping_authority
torch.set_num_threads(1)

def train(output,compare_reference=False):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(f'Refuse overwrite: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    check_mapping_authority();seed(config.SEED)
    d=np.load(config.TRAIN_CACHE);B=d['B'];Y=d['Y'];roots=d['roots'];N=len(B)
    assert len(np.unique(d['ids']))==61 and N==604
    scale=fit_baseline_scaler(B,np.arange(N))
    model=IntervenedGNN_Net(config.In_dim,config.hidden_dim,config.Out_dim)
    model.set_input_normalization(scale['mean'],scale['scale'])
    opt=torch.optim.Adam(model.parameters(),lr=config.IGAT_LEARNING_RATE)
    edge=torch.tensor(config.edges).t();rng=np.random.default_rng(config.SEED);history=[]
    for epoch in range(1,config.IGAT_EPOCHS+1):
        model.train();total=0.
        for ix in np.array_split(rng.permutation(N),int(np.ceil(N/10))):
            b=torch.tensor(B[ix],dtype=torch.float64);s=torch.zeros_like(b);flags=torch.zeros(len(ix),64,1)
            for j,(n,f) in enumerate(roots[ix]):s[j,n,f]=1;flags[j,n]=1
            logits=model(torch.cat([b,s],2).reshape(-1,104),
                torch.cat([edge+j*64 for j in range(len(ix))],1),flags.reshape(-1,1),
                batch=torch.arange(len(ix)).repeat_interleave(64))
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(Y[ix].reshape(-1,52),dtype=torch.float32))
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config.IGAT_GRAD_CLIP,error_if_nonfinite=True)
            opt.step();total+=float(loss.detach())*len(ix)
        history.append(dict(epoch=epoch,bce=total/N))
        dump(output.with_suffix('.history.json'),history)
        print('IGAT',epoch,'/',config.IGAT_EPOCHS,'BCE',total/N,flush=True)
    model=optimize_lbfgs(model,B,Y,roots,history,output)
    save_checkpoint(output,'IGAT',dict(model_state=model.state_dict(),input_normalization=scale,
        training_event_ids=np.unique(d['ids']).tolist(),training_source_row_ids=d['rows'].tolist(),
        completed_epochs=config.IGAT_EPOCHS,full_batch_updates=config.IGAT_LBFGS_OUTER_STEPS,optimization='lbfgs',training_anomaly_history_policy=f'consistent_normal_only_MAD3_MEM{config.MEM_MAD_THRESHOLD_COEFFICIENT:g}_plus_eq8_screened_fault_history_with_q90_fallback',
        selection='fixed_final_epoch',training_csv_sha256=sha256(config.CSV_PATH)),config)
    if compare_reference:
        old=torch.load(config.IGAT_MODEL_PATH,map_location='cpu',weights_only=True)['model_state']
        assert all(torch.equal(v,old[k]) for k,v in model.state_dict().items())
        dump(output.with_suffix('.verification.json'),dict(reference_model_tensors_bit_exact=True))
        print('IGAT retraining tensors match reference exactly',flush=True)


def optimize_lbfgs(model,B,Y,roots,history,output):
    """Exact original 61-unique-input / 604-binary-target L-BFGS continuation."""
    model.train().requires_grad_(True)
    keys={};unique=[];inverse=[]
    for i in range(len(B)):
        key=(B[i].tobytes(),tuple(roots[i]))
        if key not in keys:keys[key]=len(unique);unique.append(i)
        inverse.append(keys[key])
    assert len(unique)==61
    index=np.array(unique);base=torch.tensor(B[index],dtype=torch.float64)
    signal=torch.zeros_like(base);flags=torch.zeros(len(index),64,1)
    for j,(n,f) in enumerate(roots[index]):signal[j,n,f]=1;flags[j,n]=1
    edge=torch.tensor(config.edges).t()
    x=torch.cat([base,signal],2).reshape(-1,104)
    edges=torch.cat([edge+j*64 for j in range(len(index))],1)
    batch=torch.arange(len(index)).repeat_interleave(64);target=torch.tensor(Y,dtype=torch.float32);inv=torch.tensor(inverse)
    opt=torch.optim.LBFGS(model.parameters(),lr=config.IGAT_LBFGS_LR,max_iter=config.IGAT_LBFGS_MAX_ITER,
        max_eval=config.IGAT_LBFGS_MAX_EVAL,history_size=config.IGAT_LBFGS_HISTORY_SIZE,
        line_search_fn=config.IGAT_LBFGS_LINE_SEARCH,tolerance_grad=1e-7,tolerance_change=1e-10)
    evaluations=0
    for step in range(1,config.IGAT_LBFGS_OUTER_STEPS+1):
        def closure():
            nonlocal evaluations
            opt.zero_grad()
            logits=model(x,edges,flags.reshape(-1,1),batch=batch).reshape(len(index),64,52).index_select(0,inv)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
            assert torch.isfinite(loss);loss.backward();evaluations+=1
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            return loss
        opt.step(closure)
        if step%10==0:
            model.eval()
            with torch.no_grad():
                logits=model(x,edges,flags.reshape(-1,1),batch=batch).reshape(len(index),64,52).index_select(0,inv)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
            model.train();history.append(dict(stage='lbfgs',step=step,bce=float(loss),closure_evaluations=evaluations))
            dump(output.with_suffix('.history.json'),history);print('LBFGS',step,float(loss),flush=True)
    return model

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,help='New checkpoint path; existing models are never overwritten')
    parser.add_argument('--compare-reference',action='store_true')
    args=parser.parse_args();train(args.output,args.compare_reference)
