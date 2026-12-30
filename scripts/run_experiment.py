"""Strict ReChorus entry point; test evaluation is explicit and off by default."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path('/data1/mlhomework')
for variable, relative in {'TMPDIR': 'tmp', 'TORCH_HOME': 'cache/torch',
                           'CUDA_CACHE_PATH': 'cache/cuda', 'TRITON_CACHE_DIR': 'cache/triton',
                           'XDG_CACHE_HOME': 'cache/xdg'}.items():
    path = ROOT / relative
    path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(path)
sys.path.insert(0, str(ROOT / 'code/ReChorus/src'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_snapshot():
    return subprocess.check_output(['nvidia-smi', '-i', '7',
        '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip()


def gpu_free_mib(snapshot):
    fields = [field.strip() for field in snapshot.split(',')]
    if len(fields) != 4 or fields[0] != '7' or fields[1] != 'GPU-69cf55d7-a502-584f-4500-24afefc33238':
        raise RuntimeError('GPU7 identity changed or unexpected nvidia-smi output')
    free = int(fields[2].split()[0])
    if free < 0:
        raise ValueError('Invalid free GPU memory')
    return free


def cancelled(signum, frame):
    raise KeyboardInterrupt('Signal ' + str(signum))


def main():
    initial = argparse.ArgumentParser(add_help=False)
    initial.add_argument('--model', choices=['SASRec','GRU4Rec','SASRecCE','GRU4RecCE','ReaRecERL'], required=True)
    selected, _ = initial.parse_known_args()
    import numpy as np
    import torch
    from helpers.FairSeqReader import FairSeqReader
    from helpers.FairRunner import FairRunner
    from models.sequential.FairBaselines import SASRecFair, GRU4RecFair, GRU4RecCE
    from models.sequential.SASRecCE import SASRecCE
    from models.sequential.ReaRecERL import ReaRecERL
    classes=dict(SASRec=SASRecFair, GRU4Rec=GRU4RecFair, SASRecCE=SASRecCE,
                 GRU4RecCE=GRU4RecCE, ReaRecERL=ReaRecERL)
    cls=classes[selected.model]
    parser=argparse.ArgumentParser(parents=[initial])
    FairSeqReader.parse_data_args(parser)
    FairRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--run_id', required=True)
    parser.add_argument('--purpose', choices=['smoke','pilot','tune','formal'], default='smoke')
    parser.add_argument('--max_train_samples', type=int, default=0)
    parser.add_argument('--max_eval_samples', type=int, default=0)
    parser.add_argument('--evaluate_test', action='store_true')
    parser.set_defaults(path=str(ROOT/'data/processed'), num_workers=0, epoch=1, history_max=50,
                        batch_size=8, eval_batch_size=8, buffer=0, topk='10,20',
                        main_metric='NDCG@10', test_all=1, test_epoch=-1)
    args=parser.parse_args()
    if '/' in args.run_id or args.run_id.startswith('.'):
        parser.error('run_id must be a simple non-hidden directory name')
    if args.purpose!='smoke' and (args.max_train_samples or args.max_eval_samples):
        parser.error('Pilot, tuning and formal runs must use the full dataset')
    if args.evaluate_test and args.purpose!='formal':
        parser.error('Only locked formal runs may inspect held-out test metrics')
    if args.test_epoch!=-1 or args.num_workers>2 or not 1<=args.threads<=4:
        parser.error('Use test_epoch=-1, workers<=2, and 1..4 threads')
    if args.main_metric!='NDCG@10' or args.test_all!=1:
        parser.error('Protocol locks NDCG@10 selection and full-catalog evaluation')
    args.run_dir=str(ROOT/'runs'/args.run_id)
    run=Path(args.run_dir)
    run.mkdir(exist_ok=False)
    args.log_file=str(run/'train.log')
    args.model_path=str(run/'best.pt')
    args.train=1
    record=dict(status='running', exit_code=None, started=datetime.datetime.now().astimezone().isoformat(),
                config=vars(args).copy(), upstream=json.loads((ROOT/'docs/upstream_versions.json').read_text()),
                code_sha256={str(p.relative_to(ROOT)):sha256(p) for base in [ROOT/'code/ReChorus/src',ROOT/'scripts']
                             for p in base.rglob('*.py')},
                data_sha256={p.name:sha256(p) for p in (Path(args.path)/args.dataset).iterdir() if p.is_file()},
                versions=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
                pid=os.getpid(), gpu=None)
    (run/'status.json').write_text(json.dumps(record,indent=2))
    signal.signal(signal.SIGTERM,cancelled)
    start=time.perf_counter()
    exit_code=0
    try:
        if args.device=='cuda':
            if os.environ.get('CUDA_VISIBLE_DEVICES') not in ['7','GPU-69cf55d7-a502-584f-4500-24afefc33238']:
                raise ValueError('Only physical GPU7 is allowed')
            record['gpu']=gpu_snapshot()
            free_mib=gpu_free_mib(record['gpu'])
            if free_mib<1800:
                record['status']='skipped_insufficient_vram'
                raise RuntimeError('GPU7 has less than 1800 MiB free; no CUDA allocation attempted')
            args.device=torch.device('cuda:0')
            torch.cuda.set_per_process_memory_fraction(.055,0)  # allocator cap ~1.32 GiB; context is additional
        else:
            if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':
                raise ValueError('CPU run requires CUDA_VISIBLE_DEVICES empty')
            args.device=torch.device('cpu')
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        corpus=FairSeqReader(args)
        model=cls(args,corpus).to(args.device)
        data={phase:cls.Dataset(model,corpus,phase) for phase in ['train','dev','test']}
        for phase,dataset in data.items():
            limit=args.max_train_samples if phase=='train' else args.max_eval_samples
            if limit:
                for key in dataset.data:
                    dataset.data[key]=dataset.data[key][:limit]
            dataset.prepare()
        record['sample_counts']={phase:len(dataset) for phase,dataset in data.items()}
        (run/'status.json').write_text(json.dumps(record,indent=2))
        runner=FairRunner(args)
        runner.train(data)
        metrics=dict(best_epoch=runner.best_epoch, dev=runner.evaluate(data['dev']),
                     parameters=model.count_variables(), epochs=runner.epoch_records,
                     subset=bool(args.max_train_samples or args.max_eval_samples),
                     sample_counts=record['sample_counts'],
                     checkpoint_bytes=Path(args.model_path).stat().st_size)
        (run/'dev_ranks.json').write_text(json.dumps(runner.last_ranks))
        if args.evaluate_test:
            metrics['test']=runner.evaluate(data['test'])
            (run/'test_ranks.json').write_text(json.dumps(runner.last_ranks))
        if args.device.type=='cuda':
            metrics['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            metrics['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        (run/'metrics.json').write_text(json.dumps(metrics,indent=2))
        record['status']='succeeded'
    except KeyboardInterrupt:
        record['status']='cancelled'
        record['error']=traceback.format_exc()
        exit_code=130
    except BaseException as error:
        if record['status']=='running':
            record['status']='oom' if isinstance(error,torch.cuda.OutOfMemoryError) else 'failed'
        record['error']=traceback.format_exc()
        print(record['error'],file=sys.stderr)
        exit_code=1
    finally:
        if record['gpu'] is not None:
            try:
                record['gpu_end']=gpu_snapshot()
            except Exception as snapshot_error:
                record['gpu_end_error']=str(snapshot_error)
        record.update(exit_code=exit_code, elapsed_seconds=time.perf_counter()-start,
                      ended=datetime.datetime.now().astimezone().isoformat())
        (run/'status.json').write_text(json.dumps(record,indent=2))
    return exit_code


if __name__=='__main__':
    sys.exit(main())
