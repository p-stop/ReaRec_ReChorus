import torch
from torch.nn import functional as F
from helpers.FairSeqReader import FairDataset
from models.sequential.SASRec import SASRec, SASRecBase
from models.sequential.GRU4Rec import GRU4Rec, GRU4RecBase


class SASRecFair(SASRec):
    reader, runner = 'FairSeqReader', 'FairRunner'
    Dataset = FairDataset

    def full_scores(self, feed_dict):
        feed = dict(feed_dict, item_id=feed_dict['target_id'][:, None])
        vector = SASRecBase.forward(self, feed)['u_v'][:, 0]
        return vector @ self.i_embeddings.weight[1:].T


class GRU4RecFair(GRU4Rec):
    reader, runner = 'FairSeqReader', 'FairRunner'
    Dataset = FairDataset

    def full_scores(self, feed_dict):
        feed = dict(feed_dict, item_id=feed_dict['target_id'][:, None])
        vector = GRU4RecBase.forward(self, feed)['u_v'][:, 0]
        return vector @ self.i_embeddings.weight[1:].T


class GRU4RecCE(GRU4RecFair):
    uses_ce = True

    @staticmethod
    def parse_model_args(parser):
        parser = GRU4RecFair.parse_model_args(parser)
        parser.add_argument('--temperature', type=float, default=0.07)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.temperature <= 0:
            raise ValueError('Temperature must be positive')
        self.temperature = args.temperature

    def full_scores(self, feed_dict):
        return super().full_scores(feed_dict) / self.temperature

    def forward(self, feed_dict):
        logits = self.full_scores(feed_dict)
        return dict(prediction=logits.gather(1, feed_dict['item_id'] - 1),
                    logits=logits, target_id=feed_dict['target_id'])

    def loss(self, out_dict):
        return F.cross_entropy(out_dict['logits'], out_dict['target_id'] - 1)
