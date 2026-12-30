"""ReChorus runner extension: prefix-only filtering, validation-only selection."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from helpers.BaseRunner import BaseRunner
from utils import utils


def filtered_ranks(scores, targets, histories):
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite catalog scores')
    scores = scores.clone()
    positive = scores.gather(1, (targets - 1)[:, None]).clone()
    for row, history in enumerate(histories):
        if history:
            columns = torch.as_tensor(sorted(set(history)), device=scores.device) - 1
            scores[row, columns] = -torch.inf
    scores.scatter_(1, (targets - 1)[:, None], positive)
    # Pessimistic tie policy, identical to BaseRunner.evaluate_method.
    return (scores >= positive).sum(-1)


def rank_metrics(ranks, topks=(10, 20)):
    ranks = np.asarray(ranks)
    if ranks.size == 0 or (ranks < 1).any():
        raise ValueError('No valid ranks')
    return {name + '@' + str(k): float(np.mean((ranks <= k) / np.log2(ranks + 1)
                    if name == 'NDCG' else ranks <= k))
            for k in topks for name in ('NDCG', 'HR')}


class FairRunner(BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        self.run_dir = Path(args.run_dir)
        self.epoch_records = []
        self.best_epoch = None

    def _loader(self, dataset, training):
        return DataLoader(dataset, batch_size=self.batch_size if training else self.eval_batch_size,
                          shuffle=training, num_workers=self.num_workers,
                          collate_fn=dataset.collate_batch, pin_memory=bool(self.pin_memory))

    def fit(self, dataset, epoch=-1):
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        dataset.actions_before_epoch()
        model.train()
        losses = []
        component_sums = {}
        started = time.perf_counter()
        loader = self._loader(dataset, True)
        for batch_index, batch in enumerate(loader, 1):
            batch = utils.batch_to_gpu(batch, model.device)
            candidates = batch['item_id']
            permutation = torch.rand_like(candidates, dtype=torch.float32).argsort(-1)
            batch['item_id'] = candidates.gather(1, permutation)
            model.optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            restored = torch.empty_like(output['prediction'])
            restored.scatter_(1, permutation, output['prediction'])
            output['prediction'] = restored
            loss = model.loss(output)
            for name, value in output.get('loss_components', {}).items():
                if not torch.isfinite(value):
                    raise FloatingPointError('Non-finite loss component: ' + name)
                component_sums[name] = component_sums.get(name, 0.) + float(value) * batch['batch_size']
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            gradient_checks = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
            if gradient_checks and not torch.stack(gradient_checks).all():
                diagnostic = dict(epoch=epoch, batch=batch_index, loss=float(loss.detach()),
                                  bad_parameters=[name for name, p in model.named_parameters()
                                                  if p.grad is not None and not torch.isfinite(p.grad).all()])
                if 'states' in output and hasattr(model, 'item_emb'):
                    with torch.no_grad():
                        logits = output['states'] @ model.item_emb.weight[1:].T / model.temperature
                        diagnostic.update(logits_finite=bool(torch.isfinite(logits).all()),
                                          logits_min=float(logits.min()), logits_max=float(logits.max()),
                                          zero_probabilities=int((logits.softmax(-1) == 0).sum()))
                        torch.save(logits.detach().cpu(), self.run_dir / 'failure_step_logits.pt')
                (self.run_dir / 'failure_diagnostic.json').write_text(json.dumps(diagnostic, indent=2))
                raise FloatingPointError('Non-finite gradient')
            model.optimizer.step()
            losses.extend([float(loss.detach())] * batch['batch_size'])
            if batch_index == 1 or batch_index % 200 == 0 or batch_index == len(loader):
                progress = dict(stage='training', epoch=epoch, batch=batch_index,
                                batches=len(loader), samples=len(losses),
                                elapsed_seconds=time.perf_counter()-started,
                                mean_loss=float(np.mean(losses)))
                (self.run_dir / 'progress.json').write_text(json.dumps(progress, indent=2))
                print(json.dumps(progress), flush=True)
        if not losses:
            raise ValueError('Empty training set')
        self.last_loss_components = {name: value / len(losses) for name, value in component_sums.items()}
        return float(np.mean(losses))

    @torch.inference_mode()
    def evaluate(self, dataset, topks=None, metrics=None):
        model = dataset.model
        model.eval()
        ranks, user_ids = [], []
        for batch in self._loader(dataset, False):
            histories = [[x[0] for x in dataset.corpus.user_his[int(uid)][:int(pos)]]
                         for uid, pos in zip(batch['user_id'], batch['position'])]
            batch = utils.batch_to_gpu(batch, model.device)
            scores = model.full_scores(batch)
            rank = filtered_ranks(scores, batch['target_id'], histories)
            ranks.extend(rank.cpu().tolist())
            user_ids.extend(batch['user_id'].cpu().tolist())
        self.last_ranks = {'user_id': user_ids, 'rank': ranks}
        return rank_metrics(ranks, topks or self.topk)

    def train(self, data_dict):
        model, best, stale = data_dict['train'].model, -float('inf'), 0
        if self.epoch < 1:
            raise ValueError('epoch must be positive')
        for epoch in range(1, self.epoch + 1):
            if model.device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            loss = self.fit(data_dict['train'], epoch)
            if model.device.type == 'cuda':
                torch.cuda.synchronize()
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            validation = self.evaluate(data_dict['dev'])
            if model.device.type == 'cuda':
                torch.cuda.synchronize()
            record = dict(epoch=epoch, loss=loss, dev=validation, train_seconds=train_seconds,
                          validation_seconds=time.perf_counter() - start)
            record['loss_components'] = self.last_loss_components
            self.epoch_records.append(record)
            print(json.dumps(record), flush=True)
            with (self.run_dir / 'epochs.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
            score = validation[self.main_metric]
            if score > best:
                best, stale, self.best_epoch = score, 0, epoch
                model.save_model()
            else:
                stale += 1
            if self.early_stop > 0 and stale >= self.early_stop:
                break
        model.load_state_dict(torch.load(model.model_path, map_location=model.device, weights_only=True))
