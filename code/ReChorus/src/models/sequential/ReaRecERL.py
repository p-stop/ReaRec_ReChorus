"""ERL port: shared author backbone, K+1 states, CE minus detached-reference KL."""
import torch
from torch import nn
from torch.nn import functional as F
from models.BaseModel import SequentialModel
from helpers.FairSeqReader import FairDataset
from utils.rearec_layers import TransformerEncoder


def pairwise_kl(logits):
    steps = logits.shape[1]
    if steps <= 1:
        return logits.sum() * 0.0
    log_probs = logits.log_softmax(-1)
    probs = log_probs.exp()
    reference = log_probs.detach()
    total = logits.new_zeros(())
    # Match the author's ordered off-diagonal pairs without B*T*T*catalog storage.
    for i in range(steps):
        for j in range(steps):
            if i != j:
                # Equivalent KL, but avoid differentiating log(softmax) at underflowed zeros.
                total = total + (probs[:, j] * (log_probs[:, j] - reference[:, i])).sum(-1).mean()
    return total / (steps * (steps - 1))


class ReaRecERL(SequentialModel):
    reader, runner = 'FairSeqReader', 'FairRunner'
    Dataset = FairDataset
    uses_ce = True
    supports_reasoning = True
    extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'reason_step', 'kl_weight']

    @staticmethod
    def parse_model_args(parser):
        parser = SequentialModel.parse_model_args(parser)
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--num_layers', type=int, default=2)
        parser.add_argument('--num_heads', type=int, default=2)
        parser.add_argument('--inner_size', type=int, default=256)
        parser.add_argument('--hidden_act', default='gelu')
        parser.add_argument('--layer_norm_eps', type=float, default=1e-12)
        parser.add_argument('--initializer_range', type=float, default=0.02)
        parser.add_argument('--input_dropout', type=float, default=0.2)
        parser.add_argument('--temperature', type=float, default=0.07)
        parser.add_argument('--reason_step', type=int, default=2)
        parser.add_argument('--kl_weight', type=float, default=0.05)
        parser.add_argument('--reason_position', type=int, choices=[0, 1], default=1)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.reason_step = args.reason_step if self.supports_reasoning else 0
        if self.reason_step < 0 or args.temperature <= 0 or args.history_max <= 0:
            raise ValueError('Invalid reasoning steps, temperature or history length')
        self.temperature = args.temperature
        self.kl_weight = args.kl_weight if self.supports_reasoning else 0.0
        self.reason_position = bool(args.reason_position)
        self.initializer_range = args.initializer_range
        self.item_emb = nn.Embedding(self.item_num, args.emb_size, padding_idx=0)
        self.pos_emb = nn.Embedding(self.history_max + 1, args.emb_size, padding_idx=self.history_max)
        self.trm_encoder = TransformerEncoder(
            n_layers=args.num_layers, n_heads=args.num_heads, hidden_size=args.emb_size,
            inner_size=args.inner_size, hidden_dropout_prob=self.dropout,
            attn_dropout_prob=self.dropout, hidden_act=args.hidden_act,
            layer_norm_eps=args.layer_norm_eps)
        self.input_norm = nn.LayerNorm(args.emb_size, eps=args.layer_norm_eps)
        self.input_dropout = nn.Dropout(args.input_dropout)
        if self.reason_step:
            self.reason_pos_emb = nn.Embedding(self.reason_step, args.emb_size)
        self.apply(self.init_weights)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
            self.pos_emb.weight[self.history_max].zero_()

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.initializer_range)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode_states(self, feed_dict):
        history, lengths = feed_dict['history_items'], feed_dict['lengths']
        batch, width = history.shape
        if width > self.history_max or (lengths <= 0).any() or (lengths > width).any():
            raise ValueError('Invalid history lengths')
        indices = torch.arange(width, device=history.device)
        valid = indices[None, :] < lengths[:, None]
        if ((history > 0) != valid).any():
            raise ValueError('Expected right-padded positive history IDs')
        positions = indices[None, :].expand(batch, -1).masked_fill(~valid, self.history_max)
        hidden = self.item_emb(history) + self.pos_emb(positions)
        causal = indices[:, None] >= indices[None, :]
        allowed = causal[None, None] & valid[:, None, None, :]
        mask = torch.zeros_like(allowed, dtype=hidden.dtype).masked_fill(~allowed, -1e10)
        caches = [None] * len(self.trm_encoder.layer)
        states = []
        for step in range(self.reason_step + 1):
            hidden = self.input_dropout(self.input_norm(hidden))
            for layer_index, layer in enumerate(self.trm_encoder.layer):
                hidden, caches[layer_index] = layer(hidden, mask, caches[layer_index])
            state = hidden[torch.arange(batch, device=history.device), lengths - 1] if step == 0 else hidden[:, -1]
            states.append(state)
            if step == self.reason_step:
                break
            hidden = state[:, None, :]
            if self.reason_position:
                hidden = hidden + self.reason_pos_emb.weight[step][None, None, :]
            # Keep padded history keys masked, and expose only already-generated latent tokens.
            keys = torch.cat([valid, torch.ones(batch, step + 1, device=history.device, dtype=torch.bool)], dim=1)
            mask = torch.zeros(batch, 1, 1, keys.shape[1], device=history.device,
                               dtype=hidden.dtype).masked_fill(~keys[:, None, None, :], -1e10)
        return torch.stack(states, dim=1)

    def forward(self, feed_dict):
        states = self.encode_states(feed_dict)
        logits = states.mean(1) @ self.item_emb.weight[1:].T / self.temperature
        prediction = logits.gather(1, feed_dict['item_id'] - 1)
        return dict(prediction=prediction, logits=logits, states=states,
                    target_id=feed_dict['target_id'])

    def full_scores(self, feed_dict):
        return self(feed_dict)['logits']

    def loss(self, out_dict):
        ce = F.cross_entropy(out_dict['logits'], out_dict['target_id'] - 1)
        if self.kl_weight == 0 or self.reason_step == 0:
            out_dict['loss_components'] = {'ce': ce.detach(), 'kl': ce.detach().new_zeros(())}
            return ce
        step_logits = out_dict['states'] @ self.item_emb.weight[1:].T / self.temperature
        kl = pairwise_kl(step_logits)
        out_dict['loss_components'] = {'ce': ce.detach(), 'kl': kl.detach()}
        return ce - self.kl_weight * kl
