"""Reproduce framework data protocols without executing downloaded notebooks."""
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

ROOT = Path('/data1/mlhomework')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_dataset(name, frames, mapping, source, protocol):
    destination = ROOT / 'data/processed' / name
    destination.mkdir(exist_ok=False)
    for phase, frame in frames.items():
        frame[['user_id', 'item_id', 'time']].to_csv(destination / (phase + '.csv'), sep='\t', index=False)
    (destination / 'mapping.json').write_text(json.dumps(mapping, sort_keys=True))
    provenance = dict(source=source, protocol=protocol,
                      sha256={p.name: digest(p) for p in destination.iterdir() if p.is_file()})
    (destination / 'provenance.json').write_text(json.dumps(provenance, indent=2))


def grocery():
    source = ROOT / 'upstream/ReChorus/data/Grocery_and_Gourmet_Food'
    frames = {p: pd.read_csv(source / (p + '.csv'), sep='\t',
                            usecols=['user_id', 'item_id', 'time']) for p in ('train', 'dev', 'test')}
    all_df = pd.concat(frames.values())
    mapping = {kind: {str(i): int(i) for i in sorted(all_df[kind].unique())}
               for kind in ['user_id', 'item_id']}
    save_dataset('Grocery_and_Gourmet_Food', frames, mapping,
                 {p + '.csv': digest(source / (p + '.csv')) for p in frames},
                 'Preserve upstream split and mapped IDs. ASIN/reviewerID mapping not included upstream; '
                 'identity mapping refers to framework IDs, not original Amazon IDs. Drop sampled negatives; full catalog evaluation.')


def movielens():
    archive = ROOT / 'data/raw/movielens_download/ml-1m.zip'
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError('Corrupt member: ' + bad)
        # Read a single named data member, never extract executable or path-traversal entries.
        with z.open('ml-1m/ratings.dat') as f:
            frame = pd.read_csv(f, sep='::', engine='python',
                                names=['original_user', 'original_item', 'rating', 'time'],
                                dtype={'original_user': str, 'original_item': str})
    original_count = len(frame)
    # The notebook computes the 5-core using positive (rating >= 4) frequencies.
    while True:
        positive = frame[frame.rating >= 4]
        users, items = positive.original_user.value_counts(), positive.original_item.value_counts()
        reduced = frame[frame.original_user.isin(users[users >= 5].index) &
                        frame.original_item.isin(items[items >= 5].index)]
        if len(reduced) == len(frame):
            break
        frame = reduced
    # Explicit UTC calendar days replace the notebook's machine-local datetime conversion.
    minimum_day = int(frame.time.min() // 86400)
    positive = frame[frame.rating >= 4].copy()
    positive['day'] = positive.time // 86400 - minimum_day
    max_day = int(positive.day.max())
    boundary1, boundary2 = int(max_day * .8), int(max_day * .9)
    frames = dict(train=positive[positive.day <= boundary1].copy(),
                  dev=positive[(positive.day > boundary1) & (positive.day <= boundary2)].copy(),
                  test=positive[positive.day > boundary2].copy())
    users, items = set(frames['train'].original_user), set(frames['train'].original_item)
    dropped = {}
    for phase in ('dev', 'test'):
        before = len(frames[phase])
        frames[phase] = frames[phase][frames[phase].original_user.isin(users) &
                                      frames[phase].original_item.isin(items)].copy()
        dropped[phase] = before - len(frames[phase])
    mapping = dict(user_id={old: new for new, old in enumerate(sorted(users), 1)},
                   item_id={old: new for new, old in enumerate(sorted(items), 1)})
    for frame in frames.values():
        frame['user_id'] = frame.original_user.map(mapping['user_id'])
        frame['item_id'] = frame.original_item.map(mapping['item_id'])
    save_dataset('MovieLens_1M', frames, mapping,
                 dict(url='https://files.grouplens.org/datasets/movielens/ml-1m.zip',
                      sha256=digest(archive), original_ratings=original_count,
                      filtered_ratings=len(positive), dropped_unknown=dropped,
                      minimum_UTC_day=minimum_day, split_day_boundaries=[boundary1, boundary2]),
                 'Framework notebook TopK: rating>=4; iterative positive 5-core; global calendar-day '
                 '80/90 percent boundaries (not per-user leave-one-out); retain train-known dev/test IDs; '
                 'lexicographically sorted source string ID mapping. Explicit UTC timezone. Full catalog instead of sampled negatives.')


if __name__ == '__main__':
    for name, fn in [('Grocery_and_Gourmet_Food', grocery), ('MovieLens_1M', movielens)]:
        if (ROOT / 'data/processed' / name).exists():
            print(name, 'already exists; refusing to overwrite')
        else:
            fn()
            print(name, 'prepared')
