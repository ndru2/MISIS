"""Train action/STOP policies from eligible, labelled observations."""
from __future__ import annotations

from pathlib import Path
import random
import time

import torch
from torch import nn

from .data import masked_bce
from .features import FEATURE_VERSION, tensorize
from .policy import NavigationPolicy


def train(records, *, variant='gat', seed=0, epochs=30, hidden=64, lr=1e-3,
          initial_model=None):
    if not records or epochs < 1:
        raise ValueError('Training needs labelled records and positive epochs')
    for record in records:
        if (record.get('split') != 'train' or not record.get('training_eligible')
                or record.get('review_decision') not in ('accept', 'construction_verified')):
            raise ValueError('Every state needs explicit train eligibility and reviewed labels')
        if not record.get('label_source'):
            raise ValueError('Every state needs label provenance')
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = NavigationPolicy(hidden=hidden, variant=variant)
    if initial_model is not None:
        if initial_model.config != model.config:
            raise ValueError('Fine-tuning requires the same model configuration')
        model.load_state_dict(initial_model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    prepared = [(tensorize(r['observation']), r['action_labels'], r['stop_label']) for r in records]
    history = []
    started = time.monotonic()
    for epoch in range(epochs):
        model.train()
        order = list(range(len(prepared)))
        rng.shuffle(order)
        total = 0
        for i in order:
            data, action_labels, stop_label = prepared[i]
            opt.zero_grad()
            actions, stop = model(data)
            loss = masked_bce(actions, action_labels)
            loss = loss + masked_bce(stop.reshape(1), [stop_label])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
        history.append({'epoch': epoch + 1, 'loss': total / len(prepared)})
    model.eval()
    return model, {'seed': seed, 'epochs': epochs, 'lr': lr, 'weight_decay': 1e-4,
                   'initialization': 'pretrained_weights' if initial_model is not None else 'random',
                   'optimizer': 'fresh AdamW; optimizer state not resumed',
                   'records': len(records), 'history': history,
                   'training_seconds': time.monotonic() - started}


def save_checkpoint(path, model, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'format': 'graph-navigation-v1', 'features': FEATURE_VERSION,
                'config': model.config, 'state_dict': model.state_dict(),
                'metadata': metadata}, path)


def load_checkpoint(path):
    # A checkpoint has tensor weights and primitive metadata, never a pickled model.
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('format') != 'graph-navigation-v1' or data.get('features') != FEATURE_VERSION:
        raise ValueError('Incompatible graph policy checkpoint')
    model = NavigationPolicy(**data['config'])
    model.load_state_dict(data['state_dict'])
    model.eval()
    return model, data['metadata']
