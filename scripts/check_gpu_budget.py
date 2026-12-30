"""GPU7 bounded full-shape preflight, not an accuracy or latency benchmark."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path('/data1/mlhomework')
sys.path.insert(0,str(ROOT/'scripts'))
from run_experiment import gpu_snapshot, gpu_free_mib
sys.path.insert(0,str(ROOT/'code/ReChorus/src'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch_size',type=int,default=64)
    parser.add_argument('--report_name',default='gpu7_fullshape_preflight_20261015.json')
    args=parser.parse_args()
    if '/' in args.report_name or not args.report_name.endswith('.json'):
        parser.error('report_name must be a JSON basename')
    destination=ROOT/'results'/args.report_name
    with destination.open('x') as f:
        json.dump(dict(status='running',pid=os.getpid(),cases=[]),f)
    record=dict(status='running',pid=os.getpid(),cases=[],batch_size=args.batch_size)
    exit_code=0
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='7':
            raise ValueError('Only physical GPU7 is allowed')
        record['gpu_start']=gpu_snapshot()
        if gpu_free_mib(record['gpu_start'])<1800:
            record['status']='skipped_insufficient_vram'
            raise RuntimeError('Insufficient free VRAM; no CUDA allocation attempted')
        import torch
        from models.sequential.ReaRecERL import ReaRecERL
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.cuda.set_per_process_memory_fraction(.055,0)
        audit=json.loads((ROOT/'results/data_audit.json').read_text())
        item_num=max(x['items'] for x in audit.values())+1
        for steps in [0,2,4]:
            p=argparse.ArgumentParser()
            ReaRecERL.parse_model_args(p)
            a=p.parse_args([])
            for key,value in dict(device=torch.device('cuda:0'),history_max=50,emb_size=64,
                                  num_layers=2,num_heads=2,inner_size=256,dropout=.2,
                                  input_dropout=.2,reason_step=steps,kl_weight=.05,buffer=0).items():
                setattr(a,key,value)
            torch.manual_seed(42)
            model=ReaRecERL(a,SimpleNamespace(n_users=args.batch_size+1,n_items=item_num)).to(a.device)
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            target=torch.randint(1,item_num,(args.batch_size,),device=a.device)
            feed=dict(history_items=torch.randint(1,item_num,(args.batch_size,50),device=a.device),
                      lengths=torch.full((args.batch_size,),50,device=a.device),
                      target_id=target,item_id=target[:,None],batch_size=args.batch_size)
            torch.cuda.reset_peak_memory_stats()
            losses=[]
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                output=model(feed)
                loss=model.loss(output)
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite loss')
                loss.backward()
                checks=[torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                if not torch.stack(checks).all(): raise FloatingPointError('Non-finite gradient')
                optimizer.step()
                losses.append(float(loss.detach()))
            torch.cuda.synchronize()
            process_memory=subprocess.check_output(['nvidia-smi','-i','7',
                '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
            own=[line for line in process_memory.splitlines() if line.split(',')[0].strip()==str(os.getpid())]
            case=dict(reason_step=steps,states=steps+1,history_length=50,catalog=item_num-1,
                      losses=losses,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      process_memory_snapshot=own)
            record['cases'].append(case)
            destination.write_text(json.dumps(record,indent=2))
            print(json.dumps(case),flush=True)
            del optimizer,model,output,loss,feed,checks,target
            gc.collect()
            torch.cuda.empty_cache()
        record['status']='succeeded'
    except BaseException as error:
        if record['status']=='running':
            record['status']='oom' if type(error).__name__=='OutOfMemoryError' else 'failed'
        record['error']=traceback.format_exc()
        print(record['error'],file=sys.stderr)
        exit_code=1
    finally:
        record['exit_code']=exit_code
        destination.write_text(json.dumps(record,indent=2))
    return exit_code


if __name__=='__main__':
    sys.exit(main())
