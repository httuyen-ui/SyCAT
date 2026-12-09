#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calibrate_overlap.py — Do chuan cac chi so xep hang theo tung thuoc.

VAN DE
======
Cong thuc (25) trong bai so sanh "top-k du doan" voi "top-k nhan that". Nhan chi
co 5 bac, ma trung vi moi thuoc chi co 27 cap co nhan nen k = 3. Mot thuoc
thuong co hon 3 cap cung mang nhan 4 hoac 5, nen "top 3 that" thuc chat la 3 cai
duoc chon TUY Y trong so cac cai bang diem. Mo hinh du doan so thuc se pha the
hoa khac di.

Hau qua do duoc tren du lieu that: mot mo hinh doan DUNG Y HET nhan that cung
chi dat Overlap@10% ~ 0.47, khong phai 1.0. Trong khi bang trong bai ghi 0.436 —
tuc 92% cua tran. Khong mo hinh that nao dat duoc muc do, nen con so 0.436 gan
nhu chac chan duoc tinh bang mot dinh nghia khac.

FILE NAY DO BON CHI SO, moi chi so kem moc ngau nhien va moc tran
=================================================================
  overlap        Cong thuc (25) nguyen van. Giu de so sanh voi bai cu.
  overlap_tie    Nhu tren nhung tinh la trung neu nhan that cua muc duoc chon
                 LON HON HOAC BANG nhan that o vi tri thu k. Bo han viec pha
                 the hoa tuy y. Mo hinh hoan hao dat dung 1.0.
  ndcg           NDCG@k voi muc do lien quan phan bac (gain = 2^label - 1).
                 Xu ly the hoa mot cach tu nhien, la chuan trong linh vuc xep
                 hang. utils.py cua ban da co san mot ban nDCG nhung la ban nhi
                 phan; ban nay dung nhan 1-5 lam muc do.
  spearman_drug  Spearman tinh RIENG tung thuoc roi lay trung binh. Khac voi
                 cot SCC trong bang (SCC tinh gop toan bo cap, nen bi chi phoi
                 boi viec thuoc nay noi chung cao hon thuoc kia).

KHUYEN NGHI
===========
Dua overlap_tie hoac ndcg lam chi so chinh, va giu overlap tho mot cot de so
sanh voi so cu. Neu giu overlap tho lam chi so chinh thi BAT BUOC phai ghi kem
tran, vi khong ai doan duoc 0.44 la tot hay xoang khi tran chi 0.47.

Chay:
    python calibrate_overlap.py
    python calibrate_overlap.py --dir runs/catrans_xxx --model catrans
"""

import argparse
import glob
import os

import numpy as np


# ---------------------------------------------------------------- chi so ----

def _k(n, pct):
    return max(1, min(int(np.ceil(n * pct / 100.0)), n))


def m_overlap_global(yt, yp, pct):
    """Cong thuc (20) cua HSTrans — TOAN CUC, tren ca fold test ke ca nhan 0."""
    k = _k(len(yt), pct)
    a = set(np.argsort(-yt, kind='stable')[:k].tolist())
    b = set(np.argsort(-yp, kind='stable')[:k].tolist())
    return len(a & b) / k


def m_overlap(yt, yp, pct):
    """Cong thuc (25) nguyen van — pha the hoa theo thu tu chi so."""
    k = _k(len(yt), pct)
    a = set(np.argsort(-yt, kind='stable')[:k].tolist())
    b = set(np.argsort(-yp, kind='stable')[:k].tolist())
    return len(a & b) / k


def m_overlap_tie(yt, yp, pct):
    """Tinh la trung neu nhan that >= nhan that o vi tri thu k. Hoan hao = 1.0."""
    k = _k(len(yt), pct)
    thr = np.sort(yt)[::-1][k - 1]
    top_p = np.argsort(-yp, kind='stable')[:k]
    return float(np.sum(yt[top_p] >= thr) / k)


def m_ndcg(yt, yp, pct):
    """NDCG@k, muc do lien quan phan bac theo nhan 1-5."""
    k = _k(len(yt), pct)
    disc = np.log2(np.arange(2, k + 2))
    order = np.argsort(-yp, kind='stable')[:k]
    dcg = np.sum((2.0 ** yt[order] - 1) / disc)
    ideal = np.sort(yt)[::-1][:k]
    idcg = np.sum((2.0 ** ideal - 1) / disc)
    return float(dcg / idcg) if idcg > 0 else 0.0


def m_spearman_drug(yt, yp, pct=None):
    from scipy.stats import spearmanr
    if len(yt) < 3 or len(np.unique(yt)) < 2:
        return np.nan
    r = spearmanr(yt, yp).correlation
    return np.nan if (r is None or np.isnan(r)) else float(r)


METRICS = [('overlap', m_overlap), ('overlap_tie', m_overlap_tie),
           ('ndcg', m_ndcg), ('spearman_drug', m_spearman_drug)]

# Chi so toan cuc — KHONG nhom theo thuoc, tinh tren ca fold test ke ca nhan 0.
# Day moi la thu so sanh duoc voi Table 1 cua bai HSTrans.
GLOBAL_METRICS = [('overlap@N (cong thuc 20)', m_overlap_global)]


def per_drug(fn, labels, preds, drug_ids, pct, min_pairs):
    s = []
    for d in np.unique(drug_ids):
        m = drug_ids == d
        if m.sum() < min_pairs:
            continue
        v = fn(labels[m], preds[m], pct)
        if not (isinstance(v, float) and np.isnan(v)):
            s.append(v)
    return float(np.mean(s)) if s else 0.0


# ------------------------------------------------------------------ data ----

def load_pooled(dirpath, model):
    labs, prds, dids = [], [], []
    for f in sorted(glob.glob(os.path.join(dirpath, f'{model}_fold*_labels.npy'))):
        k = os.path.basename(f).split('_fold')[1].split('_')[0]
        labs.append(np.load(f))
        prds.append(np.load(os.path.join(dirpath, f'{model}_fold{k}_preds.npy')))
        dids.append(np.load(os.path.join(dirpath, f'{model}_fold{k}_drug_ids.npy')))
    if not labs:
        raise SystemExit(f'Khong thay {model}_fold*_labels.npy trong {dirpath}')
    print(f'Gop {len(labs)} fold tu {dirpath}')
    return (np.concatenate(labs).astype(float),
            np.concatenate(prds).astype(float), np.concatenate(dids))


# ------------------------------------------------------------------ main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='')
    ap.add_argument('--model', default='hstrans')
    ap.add_argument('--out', default='runs')
    ap.add_argument('--min-pairs', type=int, default=10)
    ap.add_argument('--pct', type=int, default=10)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    d = args.dir or sorted(glob.glob(os.path.join(args.out, f'{args.model}_*')))[-1]
    labels, preds, drug_ids = load_pooled(d, args.model)
    keep = labels > 0
    labels, preds, drug_ids = labels[keep], preds[keep], drug_ids[keep]
    rng = np.random.RandomState(args.seed)

    sizes = np.array([(drug_ids == x).sum() for x in np.unique(drug_ids)])
    used = sizes >= args.min_pairs
    print(f'\n{"=" * 74}\nSO CAP CO NHAN MOI THUOC\n{"=" * 74}')
    print(f'  tong thuoc {len(sizes)} | dung duoc {used.sum()} | bo {(~used).sum()}')
    print(f'  trung vi {np.median(sizes):.0f} | trung binh {sizes.mean():.1f} | '
          f'nho nhat {sizes.min()} | lon nhat {sizes.max()}')
    print(f'  -> trung vi {np.median(sizes):.0f} cap nghia la k = '
          f'{_k(int(np.median(sizes)), args.pct)} cho thuoc dien hinh. '
          f'k nho thi the hoa cang chi phoi.')

    print(f'\n{"=" * 74}\nCHI SO @ {args.pct}% — do tren du lieu that\n{"=" * 74}')
    print(f'{"chi so":<16}{"ngau nhien":>12}{"MO HINH":>11}{"tran":>9}'
          f'{"chuan hoa":>12}   nhan xet')
    print('-' * 74)

    for name, fn in METRICS:
        mv = per_drug(fn, labels, preds, drug_ids, args.pct, args.min_pairs)
        rv = np.mean([per_drug(fn, labels, rng.permutation(preds), drug_ids,
                               args.pct, args.min_pairs)
                      for _ in range(args.repeats)])
        cv = np.mean([per_drug(fn, labels,
                               labels + rng.randn(len(labels)) * 1e-6,
                               drug_ids, args.pct, args.min_pairs)
                      for _ in range(args.repeats)])
        nz = (mv - rv) / (cv - rv) if cv > rv else float('nan')
        note = ('tran = 1.0, sach' if cv > 0.99 else
                f'TRAN CHI {cv:.2f} — phai ghi kem vao bai')
        print(f'{name:<16}{rv:>12.4f}{mv:>11.4f}{cv:>9.4f}{nz:>12.3f}   {note}')

    # --- chi so toan cuc: giu nguyen cap negative nhan 0 ---
    lab_all, prd_all, _ = load_pooled(d, args.model)
    print(f'\n{"=" * 74}\nCHI SO TOAN CUC @ {args.pct}% — tinh tren CA fold test, '
          f'ke ca nhan 0\n{"=" * 74}')
    print(f'{"chi so":<26}{"ngau nhien":>12}{"MO HINH":>11}{"tran":>9}'
          f'{"chuan hoa":>12}')
    print('-' * 74)
    for name, fn in GLOBAL_METRICS:
        mv = fn(lab_all, prd_all, args.pct)
        rv = np.mean([fn(lab_all, rng.permutation(prd_all), args.pct)
                      for _ in range(args.repeats)])
        cv = np.mean([fn(lab_all, lab_all + rng.randn(len(lab_all)) * 1e-6,
                         args.pct) for _ in range(args.repeats)])
        nz = (mv - rv) / (cv - rv) if cv > rv else float('nan')
        print(f'{name:<26}{rv:>12.4f}{mv:>11.4f}{cv:>9.4f}{nz:>12.3f}')
    print(f'\n  Bai HSTrans ghi Overlap@10% = 0.436 cho mo hinh cua ho.')
    print('  Dong tren la con so SO SANH DUOC voi no.')

    print(f'\n{"=" * 74}\nDOC KET QUA\n{"=" * 74}')
    print('  Cot "chuan hoa" = (mo hinh - ngau nhien) / (tran - ngau nhien).')
    print('  0 = khong hon doan bua. 1 = cham tran. Day moi la con so so sanh')
    print('  duoc giua cac chi so voi nhau.')
    print()
    print('  Neu overlap co tran duoi 1.0 con overlap_tie va ndcg co tran = 1.0,')
    print('  thi hai cai sau la chi so nen dung lam chinh trong bai. Giu overlap')
    print('  tho mot cot de doi chieu voi bang cu, kem mot cau giai thich tran.')


if __name__ == '__main__':
    main()
