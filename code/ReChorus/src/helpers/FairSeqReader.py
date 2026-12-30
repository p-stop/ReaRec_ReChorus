"""Safe numeric reader with stable event identities; no pickle or eval."""
from pathlib import Path
import numpy as np
import pandas as pd
from helpers.SeqReader import SeqReader
from models.BaseModel import SequentialModel


class FairSeqReader(SeqReader):
    def _read_data(self):
        self.data_df = {}
        for phase in ('train', 'dev', 'test'):
            df = pd.read_csv(Path(self.prefix) / self.dataset / (phase + '.csv'),
                             sep=self.sep, usecols=['user_id', 'item_id', 'time'])
            if df.isna().any().any():
                raise ValueError('Missing event fields')
            for col in df:
                numeric = pd.to_numeric(df[col], errors='raise')
                if not np.isfinite(numeric).all() or (numeric != numeric.astype('int64')).any():
                    raise ValueError('Event fields must be finite integers')
                df[col] = numeric.astype('int64')
            if (df[['user_id', 'item_id']] < 1).any().any():
                raise ValueError('Zero is reserved for padding')
            self.data_df[phase] = df.reset_index(drop=True)
        self.all_df = pd.concat(self.data_df.values(), ignore_index=True)
        self.n_users = int(self.all_df.user_id.max()) + 1
        self.n_items = int(self.all_df.item_id.max()) + 1
        if set(self.all_df.item_id) != set(range(1, self.n_items)):
            raise ValueError('Catalog must use contiguous positive IDs')

    def _append_his_info(self):
        parts = []
        for order, (phase, df) in enumerate(self.data_df.items()):
            parts.append(df.assign(_phase=order, _row=np.arange(len(df))))
        events = pd.concat(parts, ignore_index=True).sort_values(
            ['user_id', 'time', '_phase', '_row'], kind='stable')
        self.user_his = {}
        self.event_keys = {}
        positions = [np.empty(len(df), dtype=np.int64) for df in self.data_df.values()]
        last_phase = {}
        for uid, iid, time, phase, row in events.itertuples(index=False, name=None):
            if phase < last_phase.get(uid, 0):
                raise ValueError('A held-out event precedes a training/earlier-split event')
            last_phase[uid] = phase
            history = self.user_his.setdefault(uid, [])
            positions[phase][row] = len(history)
            history.append((iid, time))
            self.event_keys.setdefault(uid, []).append((phase, row))
        for phase, position in zip(self.data_df, positions):
            self.data_df[phase]['position'] = position


class FairDataset(SequentialModel.Dataset):
    def _get_feed_dict(self, index):
        uid, target = int(self.data['user_id'][index]), int(self.data['item_id'][index])
        position = int(self.data['position'][index])
        history = self.corpus.user_his[uid][:position]
        if self.model.history_max > 0:
            history = history[-self.model.history_max:]
        candidates = [target]
        if self.phase == 'train' and not getattr(self.model, 'uses_ce', False):
            candidates += list(self.data['neg_items'][index])
        return dict(user_id=uid, item_id=np.asarray(candidates, dtype=np.int64),
                    target_id=target, position=position,
                    history_items=np.asarray([x[0] for x in history], dtype=np.int64),
                    history_times=np.asarray([x[1] for x in history], dtype=np.int64),
                    lengths=len(history))

    def actions_before_epoch(self):
        if getattr(self.model, 'uses_ce', False):
            return
        if any(len(self.corpus.train_clicked_set[u]) >= self.corpus.n_items - 1
               for u in set(self.data['user_id'])):
            raise ValueError('No legal training negative for a user')
        super().actions_before_epoch()
