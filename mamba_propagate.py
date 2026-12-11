# Mamba hit filter: for each seed cone, predict which hits belong to the track.
# Sequence per cone = seed hits first, then the other hits ordered by detector layer, then by d_phi.

import comet_ml  
import argparse
import os

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from mamba_ssm import Mamba   
from plot_debug import *

# ---------------------------------------------------------------
# settings
# ---------------------------------------------------------------
cfg = dict(
    data_path='/shared/ML/data/pu200seed_cones_train_onethousand.parquet',
    ckpt_path='/shared/ML/data/mamba_propagate_pu200_120e.pt',
    batch_size=32,
    max_iters=3000,        # overwritten if epochs is set
    epochs=None,           # if None = use max_iters
    eval_interval=250,
    eval_iters=50,
    learning_rate=3e-4,
    d_model=64,
    n_layers=4,
    d_state=16,
    train_frac=0.9,
    exclude_seeds=True,     # seeds are trivial positives: leave them out of loss and metrics
    comet_project='mamba-propagate',
)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# is_seed must stay last (it is not normalised)
FEATURES = ['x', 'y', 'z', 'r', 'd_eta', 'd_phi', 'layer_rank', 'is_seed']


# ---------------------------------------------------------------
# data
# ---------------------------------------------------------------
def compute_layer_rank(df):
    # global layer order: rank each (volume_id, layer_id) by its mean radius
    stats = (
        df.select(pl.col('volume_id').explode(), pl.col('layer_id').explode(), pl.col('r').explode())
          .group_by('volume_id', 'layer_id')
          .agg(pl.col('r').mean().alias('r_mean'))
          .sort('r_mean')
    )
    return {(int(v), int(l)): i for i, (v, l) in enumerate(zip(stats['volume_id'], stats['layer_id']))}


def build_sequence(row, layer_rank):
    """Returns features, labels and the permutation `order` (sequence position -> original hit position)."""
    n_layers_det = len(layer_rank)
    hit_index = np.asarray(row['hit_index'])
    rank = np.array([layer_rank.get((int(v), int(l)), 0) for v, l in zip(row['volume_id'], row['layer_id'])],
                    dtype=np.float32)
    cols = dict(row)
    cols['layer_rank'] = rank / max(n_layers_det - 1, 1)
    feats = np.stack([np.asarray(cols[c], dtype=np.float32) for c in FEATURES], axis=1)
    labels = np.asarray(row['on_track'], dtype=np.float32)
    is_seed = np.asarray(row['is_seed'], dtype=bool)

    # seeds in seed order, then the rest ordered by layer (primary) and d_phi (secondary)
    pos_of = {h: i for i, h in enumerate(hit_index.tolist())}
    seed_pos = [pos_of[h] for h in row['seed_hit_index']]
    rest = np.flatnonzero(~is_seed)
    d_phi = np.asarray(row['d_phi'])
    rest = rest[np.lexsort((d_phi[rest], rank[rest]))]
    order = np.concatenate([seed_pos, rest]).astype(int)
    return feats[order], labels[order], order


def make_batch(items, dev):
    # items: list of (features, labels); right-padded, the Mamba is causal so padding does not affect real hits
    L = max(len(l) for _, l in items)
    x = torch.zeros(len(items), L, len(FEATURES))
    y = torch.zeros(len(items), L)
    mask = torch.zeros(len(items), L, dtype=torch.bool)
    for b, (f, l) in enumerate(items):
        x[b, :len(l)] = torch.from_numpy(f)
        y[b, :len(l)] = torch.from_numpy(l)
        mask[b, :len(l)] = True
    return x.to(dev), y.to(dev), mask.to(dev)


# ---------------------------------------------------------------
# model
# ---------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d, d_state):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mamba = Mamba(d_model=d, d_state=d_state, d_conv=4, expand=2)

    def forward(self, x):
        return x + self.mamba(self.norm(x))


class MambaHitFilter(nn.Module):
    def __init__(self, n_features, d_model, n_layers, d_state, pos_weight=1.0):
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)
        self.blocks = nn.Sequential(*[Block(d_model, d_state) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight)))

    # compute the logits and loss
    def forward(self, x, y=None, loss_mask=None):
        logits = self.head(self.norm(self.blocks(self.embed(x)))).squeeze(-1)   # (B, L)
        loss = None
        if y is not None:
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pos_weight, reduction='none')
            loss = (loss * loss_mask).sum() / loss_mask.sum().clamp(min=1)
        return logits, loss


def eval_mask(x, mask):
    # hits counted in loss / metrics: real hits, and not the seeds if requested
    if cfg['exclude_seeds']:
        return mask & (x[..., -1] < 0.5)
    return mask

# ---------------------------------------------------------------
# training
# ---------------------------------------------------------------
def train():
    experiment = comet_ml.Experiment(
        project_name=cfg['comet_project'],
        disabled=not os.environ.get('COMET_API_KEY'),   
    )
    experiment.log_parameters(cfg)
    experiment.log_parameters({'features': ','.join(FEATURES), 'device': device})

    torch.manual_seed(0)
    np.random.seed(0)

    df = pl.read_parquet(cfg['data_path'])
    layer_rank = compute_layer_rank(df)
    print(f'{len(layer_rank)} detector layers')

    seqs = [build_sequence(r, layer_rank)[:2] for r in df.iter_rows(named=True)]
    event_ids = df['event_id'].to_numpy()

    # split by event so cones of the same event do not leak
    unique_ev = np.unique(event_ids)
    train_ev = set(unique_ev[:int(cfg['train_frac'] * len(unique_ev))].tolist())
    train_data = [s for s, e in zip(seqs, event_ids) if e in train_ev]
    val_data = [s for s, e in zip(seqs, event_ids) if e not in train_ev]

    # normalise with train statistics (is_seed untouched)
    # compute mean and std for all features
    all_f = np.concatenate([f for f, _ in train_data])
    mean, std = all_f.mean(0), all_f.std(0) + 1e-6
    mean[-1], std[-1] = 0.0, 1.0
    train_data = [((f - mean) / std, l) for f, l in train_data]
    val_data = [((f - mean) / std, l) for f, l in val_data]

    # class imbalance, counted on the hits that enter the loss
    n_pos = n_tot = 0
    for f, l in train_data:
        keep = (f[:, -1] < 0.5) if cfg['exclude_seeds'] else np.ones(len(l), dtype=bool)
        n_pos += l[keep].sum()
        n_tot += keep.sum()
    pos_weight = (n_tot - n_pos) / max(n_pos, 1)
    if cfg['epochs'] is not None:
        cfg['max_iters'] = max(1, int(cfg['epochs'] * len(train_data) / cfg['batch_size']))
    print(f'train cones {len(train_data)}, val cones {len(val_data)}, pos_weight {pos_weight:.1f}, max_iters {cfg["max_iters"]}')
    experiment.log_parameters({'pos_weight': float(pos_weight), 'n_train': len(train_data), 'n_val': len(val_data),
                               'max_iters': cfg['max_iters']})

    train_perm, train_pos = np.random.permutation(len(train_data)), 0

    def get_train_batch():
        # shuffled pass over the training cones: no repeats within an epoch
        nonlocal train_perm, train_pos
        if train_pos + cfg['batch_size'] > len(train_perm):   # epoch finished: reshuffle
            train_perm, train_pos = np.random.permutation(len(train_data)), 0
        ix = train_perm[train_pos:train_pos + cfg['batch_size']]
        train_pos += cfg['batch_size']
        return make_batch([train_data[i] for i in ix], device)

    def get_eval_batch(split):
        # random sampling used only for evaluation, it does not touch the training order
        data = train_data if split == 'train' else val_data
        ix = np.random.choice(len(data), size=min(cfg['batch_size'], len(data)), replace=False)
        return make_batch([data[i] for i in ix], device)

    model = MambaHitFilter(len(FEATURES), cfg['d_model'], cfg['n_layers'], cfg['d_state'], pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    n_par = sum(p.numel() for p in model.parameters())
    print(f'{n_par / 1e3:.0f}k parameters')
    experiment.log_parameter('n_parameters', n_par)

    @torch.no_grad()# periodic evaluation
    def estimate_metrics():
        model.eval()
        out = {}
        for split in ('train', 'val'):
            losses, tp, fp, fn = [], 0, 0, 0
            all_p, all_y = [], []
            for _ in range(cfg['eval_iters']):
                x, y, m = get_eval_batch(split)
                em = eval_mask(x, m)
                logits, loss = model(x, y, em)
                pred = (logits > 0) & em
                tp += (pred & (y > 0.5)).sum().item()
                fp += (pred & (y < 0.5)).sum().item()
                fn += (~pred & (y > 0.5) & em).sum().item()
                losses.append(loss.item())
                all_p.append(torch.sigmoid(logits)[em].cpu().numpy())
                all_y.append(y[em].cpu().numpy() > 0.5)
            all_p, all_y = np.concatenate(all_p), np.concatenate(all_y)
            auc = roc_auc_score(all_y, all_p) if 0 < all_y.sum() < len(all_y) else float('nan')
            out[split] = dict(loss=float(np.mean(losses)), prec=tp / max(tp + fp, 1),
                              rec=tp / max(tp + fn, 1), auc=auc)
        model.train()
        return out

    best_val = float('inf')
    for it in range(cfg['max_iters']):
        #evaluate every eval interval
        if it % cfg['eval_interval'] == 0 or it == cfg['max_iters'] - 1:
            res = estimate_metrics()
            print(f'step {it}: ' + ' | '.join(
                f"{k} loss {v['loss']:.4f} prec {v['prec']:.3f} rec {v['rec']:.3f} auc {v['auc']:.4f}" for k, v in res.items()))
            for split, v in res.items():
                experiment.log_metrics({f'{split}_{k}': val for k, val in v.items()}, step=it)
            if res['val']['loss'] < best_val:
                best_val = res['val']['loss']
                torch.save(dict(
                    state_dict=model.state_dict(), cfg=cfg, features=FEATURES, mean=mean, std=std,
                    layer_rank=list(layer_rank.items()), pos_weight=float(pos_weight),
                ), cfg['ckpt_path'])

        x, y, mask = get_train_batch()
        _, loss = model(x, y, eval_mask(x, mask))
        optimizer.zero_grad(set_to_none=True)
        loss.backward() # calculate gradients
        optimizer.step() # "weight update"
        experiment.log_metric('train_step_loss', loss.item(), step=it)

    print(f'best val loss {best_val:.4f}, checkpoint: {cfg["ckpt_path"]}')
    experiment.log_model('mamba_propagate', cfg['ckpt_path'])
    experiment.end()

# ---------------------------------------------------------------
# inference
# ---------------------------------------------------------------
@torch.no_grad()
def infer(data_path, out_path, threshold, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    c = ckpt['cfg']
    layer_rank = {tuple(k): v for k, v in ckpt['layer_rank']}
    mean, std = ckpt['mean'], ckpt['std']

    model = MambaHitFilter(len(ckpt['features']), c['d_model'], c['n_layers'], c['d_state'], ckpt['pos_weight']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    df = pl.read_parquet(data_path)
    rows = list(df.iter_rows(named=True))
    built = [build_sequence(r, layer_rank) for r in rows]
    items = [((f - mean) / std, l) for f, l, _ in built]

    probs_all = []
    bs = 64
    for i in range(0, len(items), bs):
        x, y, m = make_batch(items[i:i + bs], device)
        p = torch.sigmoid(model(x)[0]).cpu().numpy()
        for j in range(p.shape[0]):
            n = len(items[i + j][1])
            orig = np.empty(n, dtype=np.float32)
            orig[built[i + j][2]] = p[j, :n]        # back to the original hit order of the cone
            probs_all.append(orig)

    out = pl.DataFrame({
        'event_id': df['event_id'],
        'track_id': df['track_id'],
        'hit_index': df['hit_index'],
        'pred_prob': [p.tolist() for p in probs_all],
        'pred_on_track': [(p > threshold).tolist() for p in probs_all],
    })
    out.write_parquet(out_path)
    print(f'saved {out.height} cones to {out_path}')

    # metrics, if the file has labels (seeds excluded)
    if 'on_track' in df.columns:
        tp = fp = fn = 0
        for r, p in zip(rows, probs_all):
            keep = ~np.asarray(r['is_seed'], dtype=bool)
            pred, true = (p > threshold)[keep], np.asarray(r['on_track'], dtype=bool)[keep]
            tp += (pred & true).sum(); fp += (pred & ~true).sum(); fn += (~pred & true).sum()
        print(f'precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}  (threshold {threshold})')
        from sklearn.metrics import roc_auc_score
        keep_all = [~np.asarray(r['is_seed'], dtype=bool) for r in rows]
        y_all = np.concatenate([np.asarray(r['on_track'], dtype=bool)[k] for r, k in zip(rows, keep_all)])
        p_all = np.concatenate([p[k] for p, k in zip(probs_all, keep_all)])
        print(f'AUC {roc_auc_score(y_all, p_all):.4f}')
        hit_miss_correlation(rows, probs_all, threshold)
        plot_rejection_vs_purity(p_all, y_all, os.path.splitext(out_path)[0])
        plot_purity_vs_efficiency(p_all, y_all, os.path.splitext(out_path)[0])
        plot_threshold_scan(p_all, y_all, os.path.splitext(out_path)[0])
        plot_roc(p_all, y_all, os.path.splitext(out_path)[0])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    t = sub.add_parser('train')
    t.add_argument('--epochs', type=float, default=None, help='number of epochs (overrides max_iters)')
    t.add_argument('--max_iters', type=int, default=None, help='number of iterations')
    p = sub.add_parser('infer')
    p.add_argument('--data', default=cfg['data_path'])
    p.add_argument('--out', default='/shared/ML/data/mamba_predictions.parquet')
    p.add_argument('--ckpt', default=cfg['ckpt_path'])
    p.add_argument('--threshold', type=float, default=0.5)
    args = ap.parse_args()

    if args.mode == 'train':
        if args.max_iters is not None:
            cfg['max_iters'] = args.max_iters
        if args.epochs is not None:
            cfg['epochs'] = args.epochs
        train()
    else:
        infer(args.data, args.out, args.threshold, args.ckpt)