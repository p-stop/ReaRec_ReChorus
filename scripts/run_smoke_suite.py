"""Small sequential integration grid. Stop CUDA tests immediately on any failed run."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/data1/mlhomework')
MODELS=['SASRec','GRU4Rec','SASRecCE','GRU4RecCE','ReaRecERL']
DATASETS=['Grocery_and_Gourmet_Food','MovieLens_1M']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    args=parser.parse_args()
    stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    suite_file=ROOT/'results'/('smoke_suite_'+args.device+'_'+stamp+'.json')
    suite=dict(device=args.device,status='running',runs=[])
    suite_file.write_text(json.dumps(suite,indent=2))
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7' if args.device=='cuda' else '',
               OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
               TMPDIR=str(ROOT/'tmp'),TORCH_HOME=str(ROOT/'cache/torch'))
    failed=False
    for dataset in DATASETS:
        for model in MODELS:
            run_id='smoke_'+args.device+'_'+dataset+'_'+model+'_'+stamp
            cmd=[sys.executable,'-I',str(ROOT/'scripts/run_experiment.py'),'--model',model,
                 '--dataset',dataset,'--run_id',run_id,'--device',args.device,'--purpose','smoke',
                 '--epoch','2','--max_train_samples','128','--max_eval_samples','64',
                 '--batch_size','8','--eval_batch_size','8','--dropout','0.2',
                 '--emb_size','64','--history_max','50','--seed','42']
            if model in ['SASRec','SASRecCE','ReaRecERL']:
                cmd += ['--num_layers','2','--num_heads','2']
            if model in ['SASRecCE','ReaRecERL']:
                cmd += ['--inner_size','256','--input_dropout','0.2','--reason_step','2','--kl_weight','0.05']
            log=ROOT/'results'/(run_id+'.log')
            with log.open('x') as output:
                process=subprocess.run(cmd,env=env,cwd=ROOT/'scripts',stdout=output,stderr=subprocess.STDOUT)
            state=ROOT/'runs'/run_id/'status.json'
            status=json.loads(state.read_text())['status'] if state.exists() else 'failed_before_status'
            result=dict(run_id=run_id,status=status,exit_code=process.returncode,log=str(log),reused=False)
            suite['runs'].append(result)
            suite_file.write_text(json.dumps(suite,indent=2))
            print(json.dumps(result),flush=True)
            if process.returncode or status!='succeeded':
                failed=True
                if args.device=='cuda':
                    suite['status']='stopped_on_failure_no_more_cuda'
                    suite_file.write_text(json.dumps(suite,indent=2))
                    return 1
    suite['status']='failed' if failed else 'succeeded'
    suite_file.write_text(json.dumps(suite,indent=2))
    return int(failed)


if __name__=='__main__':
    sys.exit(main())
