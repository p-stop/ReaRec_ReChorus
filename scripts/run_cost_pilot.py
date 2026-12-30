"""Execute a frozen cost-pilot plan sequentially; halt on any failure."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT=Path('/data1/mlhomework')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',default=str(ROOT/'configs/stage3_cost_pilot_20261015.json'))
    args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text())
    suite_path=ROOT/'results'/('stage3_cost_suite_'+plan['created']+'.json')
    suite=dict(status='running',pid=os.getpid(),plan=args.plan,
               started=datetime.datetime.now().astimezone().isoformat(),
               runs=[dict(run_id=r['run_id'],status='planned') for r in plan['runs']])
    with suite_path.open('x') as f:json.dump(suite,f,indent=2)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2',TMPDIR=str(ROOT/'tmp'),TORCH_HOME=str(ROOT/'cache/torch'),
               CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),TRITON_CACHE_DIR=str(ROOT/'cache/triton'),
               XDG_CACHE_HOME=str(ROOT/'cache/xdg'))
    exit_code=0
    try:
        for planned,entry in zip(plan['runs'],suite['runs']):
            if shutil.disk_usage(ROOT).free<5*2**30:
                raise RuntimeError('Less than 5 GiB of free project storage; stopping')
            command=[sys.executable,'-I',str(ROOT/'scripts/run_experiment.py')]+planned['argv']
            log=ROOT/'results'/(entry['run_id']+'.log')
            with log.open('x') as output:
                process=subprocess.Popen(command,env=env,cwd=ROOT/'scripts',stdout=output,stderr=subprocess.STDOUT)
                entry.update(status='running',pid=process.pid,log=str(log))
                suite_path.write_text(json.dumps(suite,indent=2))
                print(json.dumps(dict(event='started',**entry)),flush=True)
                code=process.wait()
            state_path=ROOT/'runs'/entry['run_id']/'status.json'
            state=json.loads(state_path.read_text()) if state_path.exists() else dict(status='failed_before_status')
            entry.update(status=state['status'],exit_code=code)
            suite_path.write_text(json.dumps(suite,indent=2))
            print(json.dumps(dict(event='finished',**entry)),flush=True)
            if code or state['status']!='succeeded':
                raise RuntimeError('Pilot failed; no further CUDA runs will be started')
        suite['status']='succeeded'
    except BaseException:
        suite['status']='stopped_on_failure'
        suite['error']=traceback.format_exc()
        print(suite['error'],file=sys.stderr)
        exit_code=1
    finally:
        suite['exit_code']=exit_code
        suite['ended']=datetime.datetime.now().astimezone().isoformat()
        suite_path.write_text(json.dumps(suite,indent=2))
    return exit_code


if __name__=='__main__':
    sys.exit(main())
