import sys
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT = Path('/data1/mlhomework')
sys.path.insert(0, str(ROOT / 'code/ReChorus/src'))
from helpers.FairSeqReader import FairSeqReader


def audit(name):
    corpus = FairSeqReader(SimpleNamespace(path=str(ROOT/'data/processed'), dataset=name, sep='\t'))
    all_df = corpus.all_df
    result = dict(users=corpus.n_users-1, items=corpus.n_items-1, events=len(all_df),
                  duplicate_triples=int(all_df.duplicated(['user_id','item_id','time']).sum()),
                  repeated_user_item=int(all_df.duplicated(['user_id','item_id']).sum()),
                  tied_user_time=int(all_df.duplicated(['user_id','time']).sum()),
                  missing_timestamps=int(all_df.time.isna().sum()), splits={})
    phases=['train','dev','test']
    for phase, df in corpus.data_df.items():
        repeats = 0
        for uid, iid, time, pos in df.itertuples(index=False, name=None):
            prefix=corpus.user_his[uid][:pos]
            keys=corpus.event_keys[uid][:pos]
            assert all(t <= time for _, t in prefix)
            assert all(p <= phases.index(phase) for p, _ in keys)
            assert corpus.user_his[uid][pos] == (iid,time)
            repeats += int(iid in {i for i,_ in prefix})
        length=df.position.to_numpy()
        result['splits'][phase]=dict(rows=len(df), usable=int((length>0).sum()),
            empty_history=int((length==0).sum()), repeated_targets=repeats,
            lengths={str(q):float(np.quantile(length,q)) for q in [0,.25,.5,.75,.95,1]},
            sha256=hashlib.sha256((ROOT/'data/processed'/name/(phase+'.csv')).read_bytes()).hexdigest())
    return result


if __name__=='__main__':
    results={name:audit(name) for name in ['Grocery_and_Gourmet_Food','MovieLens_1M']}
    (ROOT/'results/data_audit.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
