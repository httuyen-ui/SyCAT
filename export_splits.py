#!/usr/bin/env python3
"""Export the train / validation / test partition of every fold.

The partition is NOT stored as data: it is regenerated here by calling the same
functions the training runs call, so it cannot drift from what was actually run.
Each row is a (Drug_id, SE_id, Label) triple, the same identifiers used in the
saved per-pair predictions.

The benchmark itself is not redistributed. Run scripts/setup_upstream.sh first
so that src/data/ holds the upstream files.

Usage
-----
    python src/export_splits.py --seed 1
    python src/export_splits.py --seed 2
    python src/export_splits.py --seed 1 --verify predictions/hstrans_20261111_080547

Paths are taken relative to the repository root, so the script can be run from
anywhere.
"""
import argparse
import hashlib
import json
import os
import sys

# common.py reads data/ and imports Net.py with paths relative to src/, so run
# from there whatever directory this script was invoked from.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import common

COLS = ['Drug_id', 'SE_id', 'Label']


def at_root(p):
    """Resolve a path given on the command line against the repository root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def make_splits(seed, folds, val_frac, log=print):
    """Reproduce the fold partition exactly as common.py builds it."""
    common.set_determinism(seed)
    df_all = common.load_everything(seed, log)
    kf = StratifiedKFold(folds, random_state=seed, shuffle=True)
    splits = list(kf.split(np.zeros(len(df_all)), df_all['Label'].values))

    out = []
    for fold, (tr_idx, te_idx) in enumerate(splits):
        df_tr_full, df_te = df_all.iloc[tr_idx], df_all.iloc[te_idx]
        rng = np.random.RandomState(seed * 100 + fold)
        perm = rng.permutation(len(df_tr_full))
        n_val = int(len(df_tr_full) * val_frac)
        df_va = df_tr_full.iloc[perm[:n_val]]
        df_tr = df_tr_full.iloc[perm[n_val:]]
        out.append(dict(fold=fold, train=df_tr, val=df_va, test=df_te))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def write(seed, folds, val_frac, outdir):
    outdir = at_root(outdir)
    root = os.path.join(outdir, f'seed{seed}')
    os.makedirs(root, exist_ok=True)
    man = dict(seed=seed, folds=folds, val_frac=val_frac, files={}, counts={})

    for s in make_splits(seed, folds, val_frac):
        k = s['fold']
        for name in ('train', 'val', 'test'):
            df = s[name][COLS].astype({'Drug_id': int, 'SE_id': int})
            p = os.path.join(root, f'fold{k}_{name}.csv')
            df.to_csv(p, index=False)
            rel = os.path.relpath(p, outdir)
            man['files'][rel] = sha256(p)
            man['counts'][rel] = len(df)
        tot = sum(len(s[n]) for n in ('train', 'val', 'test'))
        print(f'  fold {k}: train {len(s["train"]):,} | val {len(s["val"]):,} '
              f'| test {len(s["test"]):,} | total {tot:,}')

    with open(os.path.join(root, 'manifest.json'), 'w') as f:
        json.dump(man, f, indent=2)
    print(f'  -> {root}')


def verify(seed, folds, val_frac, pred_dir, model):
    """Check the exported test folds against the saved predictions."""
    pred_dir = at_root(pred_dir)
    ok = True
    for s in make_splits(seed, folds, val_frac, log=lambda *a: None):
        k = s['fold']
        di = np.load(os.path.join(pred_dir, f'{model}_fold{k}_drug_ids.npy'))
        si = np.load(os.path.join(pred_dir, f'{model}_fold{k}_se_ids.npy'))
        lb = np.load(os.path.join(pred_dir, f'{model}_fold{k}_labels.npy'))
        a = np.stack([s['test']['Drug_id'].values.astype(np.int64),
                      s['test']['SE_id'].values.astype(np.int64),
                      s['test']['Label'].values.astype(np.float64)], 1)
        b = np.stack([di.astype(np.int64), si.astype(np.int64),
                      lb.astype(np.float64)], 1)
        same = a.shape == b.shape and np.array_equal(a, b)
        print(f'  fold {k}: {"identical" if same else "MISMATCH"} '
              f'({len(a):,} vs {len(b):,} pairs)')
        ok = ok and same
    print('  verification:', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--out', default='dataset')
    ap.add_argument('--verify', metavar='PRED_DIR',
                    help='compare the exported test folds with saved predictions')
    ap.add_argument('--model', default='hstrans')
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(0 if verify(a.seed, a.folds, a.val_frac,
                                     a.verify, a.model) else 1)
    write(a.seed, a.folds, a.val_frac, a.out)
