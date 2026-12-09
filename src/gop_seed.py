"""
gop_seed.py — gop ket qua nhieu seed lai roi kiem dinh tren toan bo fold.

Ket luan "khong khac biet" dua tren 5 fold cua mot seed la yeu: Wilcoxon voi 5
cap khong cho duoc p nho hon 0,0625 du chenh lech co lon the nao. Gop 2 seed
cho 10 cap, thu hep khoang tin cay khoang 1,4 lan.

Script nay:
  1. Kiem moi luot chay dung CUNG giao thuc, chi khac seed.
  2. Kiem hai model trong CUNG mot seed dung CUNG bo substructure (ma bam).
  3. Gop fold, chay kiem dinh ghep cap va kiem dinh phuong sai.
  4. In bang dan thang vao bai.

Dung:
    python gop_seed.py --hstrans runs\\hstrans_A runs_s2_hstrans\\hstrans_B ^
                       --catrans runs_catrans\\catrans_A runs_s2_catrans\\catrans_B

Thu tu quan trong: cap thu i cua --hstrans phai cung seed voi cap thu i cua
--catrans. Script kiem lai va dung neu khong khop.
"""

import os
import json
import glob
import hashlib
import argparse
import numpy as np
from scipy.stats import ttest_rel, wilcoxon, levene

LOWER_BETTER = {'RMSE', 'MAE'}
METRICS = ['RMSE', 'MAE', 'SCC', 'overlap@10_paper']
NHAN = {'RMSE': 'RMSE', 'MAE': 'MAE', 'SCC': 'SCC',
        'overlap@10_paper': 'Overlap@10%'}

# Tham so lam doi ket qua. seed KHONG nam day vi ta co y doi no.
PROTO = ['folds', 'epochs', 'lr', 'wd', 'batch_size', 'loss_reduction',
         'select', 'select_metric', 'val_frac', 'patience', 'eval_dropout',
         'leaky_sub']


def doc(run_dir):
    f = os.path.join(run_dir, 'results.json')
    if not os.path.exists(f):
        raise SystemExit(f'Khong thay {f}. Luot nay chua chay xong?')
    with open(f, encoding='utf-8') as fh:
        return json.load(fh)


def bam(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]


def kiem_substructure(dir_a, dir_b, seed):
    """Hai model cua cung mot seed phai nhin thay cung bo dac trung."""
    sa = os.path.join(os.path.dirname(os.path.abspath(dir_a)), 'sub_shared')
    sb = os.path.join(os.path.dirname(os.path.abspath(dir_b)), 'sub_shared')
    if sa == sb:
        print(f'  seed {seed}: dung chung mot thu muc substructure -> KHOP')
        return True
    for d in (sa, sb):
        if not os.path.isdir(d):
            print(f'  seed {seed}: [LOI] khong thay {d}')
            return False
    na = sorted(os.path.basename(f) for f in glob.glob(os.path.join(sa, '*.npy')))
    nb = sorted(os.path.basename(f) for f in glob.glob(os.path.join(sb, '*.npy')))
    if na != nb or not na:
        print(f'  seed {seed}: [LOI] danh sach file khac nhau')
        return False
    khac = [n for n in na if bam(os.path.join(sa, n)) != bam(os.path.join(sb, n))]
    if khac:
        print(f'  seed {seed}: [LOI] {len(khac)}/{len(na)} file KHAC nhau')
        return False
    print(f'  seed {seed}: ca {len(na)} file substructure KHOP tung byte')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hstrans', nargs='+', required=True)
    ap.add_argument('--catrans', nargs='+', required=True)
    ap.add_argument('--boot', type=int, default=5000)
    args = ap.parse_args()

    if len(args.hstrans) != len(args.catrans):
        raise SystemExit('So luot HSTrans va CATrans phai bang nhau.')

    A = [doc(d) for d in args.hstrans]
    B = [doc(d) for d in args.catrans]

    print('=' * 74)
    print('1. KIEM GIAO THUC')
    print('=' * 74)
    base = A[0]['args']
    loi = False
    for name, runs, dirs in (('hstrans', A, args.hstrans),
                             ('catrans', B, args.catrans)):
        for r, d in zip(runs, dirs):
            for k in PROTO:
                va, vb = base.get(k), r['args'].get(k)
                if va is None or vb is None:
                    continue
                if va != vb:
                    print(f'  [LOI] {d}: {k} = {vb}, nhung moc chuan la {va}')
                    loi = True
    if loi:
        raise SystemExit('\nDUNG LAI: cac luot chay khac giao thuc. Khong gop duoc.')
    print('  Moi luot chay khop o moi tham so (tru seed).')

    seeds_a = [r['args']['seed'] for r in A]
    seeds_b = [r['args']['seed'] for r in B]
    if seeds_a != seeds_b:
        raise SystemExit(f'\nDUNG LAI: thu tu seed khong khop.\n'
                         f'  hstrans: {seeds_a}\n  catrans: {seeds_b}')
    if len(set(seeds_a)) != len(seeds_a):
        raise SystemExit(f'\nDUNG LAI: co seed bi lap: {seeds_a}')
    print(f'  Seed dang gop: {seeds_a}')

    print()
    print('=' * 74)
    print('2. KIEM HAI MODEL DUNG CUNG BO SUBSTRUCTURE')
    print('=' * 74)
    ok = all(kiem_substructure(da, db, s)
             for da, db, s in zip(args.hstrans, args.catrans, seeds_a))
    if not ok:
        raise SystemExit('\nDUNG LAI: bo dac trung khac nhau. Moi so sanh vo nghia.')

    # ---- gop fold ----
    pool = {m: ([], []) for m in METRICS}
    for ra, rb in zip(A, B):
        if len(ra['folds']) != len(rb['folds']):
            raise SystemExit('So fold khong khop giua hai model.')
        for m in METRICS:
            pool[m][0].extend(f[m] for f in ra['folds'])
            pool[m][1].extend(f[m] for f in rb['folds'])
    n = len(pool['RMSE'][0])

    print()
    print('=' * 74)
    print(f'3. KIEM DINH GHEP CAP TREN {n} FOLD ({len(seeds_a)} seed)')
    print('=' * 74)
    print(f'{"Chi so":<14}{"HSTrans":>18}{"CATrans":>18}{"Chenh":>10}'
          f'{"t-test":>9}{"Wilcox":>9}{"CATrans thang":>15}')
    print('-' * 93)
    ket = {}
    for m in METRICS:
        x, y = np.array(pool[m][0], float), np.array(pool[m][1], float)
        d = y - x
        tp = float(ttest_rel(y, x).pvalue)
        try:
            wp = float(wilcoxon(y, x).pvalue)
        except Exception:
            wp = float('nan')
        win = int((d < 0).sum()) if m in LOWER_BETTER else int((d > 0).sum())
        ket[m] = (x.mean(), x.std(ddof=1), y.mean(), y.std(ddof=1),
                  d.mean(), tp, wp, win)
        print(f'{NHAN[m]:<14}{x.mean():>11.4f}+/-{x.std(ddof=1):.4f}'
              f'{y.mean():>11.4f}+/-{y.std(ddof=1):.4f}'
              f'{d.mean():>+10.4f}{tp:>9.3f}{wp:>9.3f}{f"{win}/{n}":>15s}')

    print()
    print(f'  Wilcoxon voi {n} cap khong the cho p nho hon '
          f'{2 ** -(n - 1) if n > 1 else 1:.5f}.')
    print('  LUU Y: cac fold KHONG doc lap hoan toan — chung la cac cach chia')
    print('  khac nhau cua CUNG 74.142 cap. Gop seed lam hep khoang tin cay,')
    print('  nhung khong bien 10 fold thanh 10 quan sat doc lap. Bai phai noi ro.')

    # ---- khoang tin cay bootstrap cho chenh lech trung binh ----
    print()
    print('=' * 74)
    print('4. KHOANG TIN CAY 95% CUA CHENH LECH (bootstrap tren fold)')
    print('=' * 74)
    rng = np.random.default_rng(0)
    for m in METRICS:
        d = np.array(pool[m][1], float) - np.array(pool[m][0], float)
        bs = np.array([rng.choice(d, n).mean() for _ in range(args.boot)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        cua0 = 'chua so 0' if lo <= 0 <= hi else 'KHONG chua so 0'
        print(f'  {NHAN[m]:<14}{d.mean():>+9.4f}   [{lo:+.4f}, {hi:+.4f}]   {cua0}')

    # ---- phuong sai ----
    print()
    print('=' * 74)
    print('5. PHUONG SAI GIUA CAC FOLD (Levene)')
    print('=' * 74)
    for m in METRICS:
        x, y = np.array(pool[m][0], float), np.array(pool[m][1], float)
        try:
            lp = float(levene(x, y).pvalue)
        except Exception:
            lp = float('nan')
        print(f'  {NHAN[m]:<14} sd HSTrans {x.std(ddof=1):.4f} | '
              f'sd CATrans {y.std(ddof=1):.4f} | '
              f'ty so phuong sai {x.var(ddof=1) / y.var(ddof=1):6.2f}x | '
              f'Levene p={lp:.4f}')
    print()
    print(f'  Voi {n} gia tri moi nhom, Levene dang tin hon nhieu so voi 5.')
    print('  Neu p van < 0,05 va cung huong o ca hai seed, quan sat o muc 4.4')
    print('  co the nang tu GIA THUYET len PHAT HIEN. Neu khong, bo han no di')
    print('  va noi ro trong bai la da kiem va khong thay.')

    # ---- bang dan vao bai ----
    print()
    print('=' * 74)
    print('6. DAN VAO BAI')
    print('=' * 74)
    print(f'| Metric | HSTrans | CATrans | Difference | Paired t | Wilcoxon | Folds won |')
    print(f'| --- | --- | --- | --- | --- | --- | --- |')
    for m in METRICS:
        xm, xs, ym, ys, dm, tp, wp, win = ket[m]
        mui = '↓' if m in LOWER_BETTER else '↑'
        print(f'| {NHAN[m]} {mui} | {xm:.4f} ± {xs:.4f} | {ym:.4f} ± {ys:.4f} '
              f'| {dm:+.4f} | {tp:.3f} | {wp:.3f} | {win}/{n} |')
    print()
    print(f'Cau can viet kem bang: all {n} folds come from {len(seeds_a)} seeds of the')
    print('same 74,142 pairs, so the folds are not fully independent observations.')


if __name__ == '__main__':
    main()
