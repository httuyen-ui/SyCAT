# -*- coding: utf-8 -*-
"""
case_study.py — rut du lieu cho hinh case study mot thuoc.

Khong huan luyen lai. Chi doc cac file .npy da luu cua hai luot chay da co:
mot luot khong ro ri va mot luot tai hien ro ri, cung seed, cung select.

Chay o thu muc goc du an (cho co thu muc data\\):

    python case_study.py ^
        --sach  runs\\hstrans_20261111_080547 ^
        --rori  runs_leaky\\hstrans_LEAKY_20261112_094322 ^
        --thuoc ibuprofen

Ket qua: case_study_<thuoc>.csv  va  calibration_theo_muc.csv
"""
import argparse, csv, os, sys
import numpy as np

SMILES = os.path.join('data', 'drug_SMILES_750.csv')
SEMAT  = os.path.join('data', 'side_effect_label_750.mat')


def doc_ten_thuoc(path):
    names = []
    with open(path, newline='', encoding='utf-8') as fh:
        for row in csv.reader(fh):
            if row:
                names.append(row[0].strip())
    return names


def doc_ten_tac_dung_phu(path):
    try:
        import scipy.io as sio
    except ImportError:
        return None
    m = sio.loadmat(path)
    if 'side_effect' not in m:
        return None
    arr = m['side_effect'].ravel()
    out = []
    for x in arr:
        v = np.ravel(x)
        out.append(str(v[0]).strip() if v.size else '')
    return out


def gom_fold(run_dir, prefix='hstrans'):
    """Noi 5 fold lai. Moi cap chi xuat hien dung mot lan trong 5 fold."""
    cols = {}
    for key in ('labels', 'preds', 'drug_ids', 'se_ids'):
        parts = []
        for k in range(100):
            f = os.path.join(run_dir, '%s_fold%d_%s.npy' % (prefix, k, key))
            if not os.path.isfile(f):
                break
            parts.append(np.load(f))
        if not parts:
            sys.exit('Khong tim thay %s_fold0_%s.npy trong %s' % (prefix, key, run_dir))
        cols[key] = np.concatenate(parts)
    n = len(cols['labels'])
    if any(len(v) != n for v in cols.values()):
        sys.exit('Cac mang trong %s khong cung do dai.' % run_dir)
    print('  %-46s %d cap, %d fold' % (os.path.basename(run_dir), n, len(parts)))
    return cols


def khoa(c):
    """Khoa dinh danh mot cap: (drug_id, se_id)."""
    return list(zip(c['drug_ids'].astype(int).tolist(),
                    c['se_ids'].astype(int).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sach', required=True, help='thu muc luot KHONG ro ri')
    ap.add_argument('--rori', required=True, help='thu muc luot CO ro ri')
    ap.add_argument('--thuoc', default='ibuprofen')
    ap.add_argument('--prefix', default='hstrans')
    ap.add_argument('--smiles', default=SMILES)
    ap.add_argument('--semat',  default=SEMAT)
    a = ap.parse_args()

    if not os.path.isfile(a.smiles):
        sys.exit('Khong thay %s. Chay script o thu muc goc du an.' % a.smiles)
    drugs = doc_ten_thuoc(a.smiles)
    ten = a.thuoc.strip().lower()
    idx = [i for i, d in enumerate(drugs) if d.lower() == ten]
    if not idx:
        gan = [d for d in drugs if ten in d.lower()][:8]
        sys.exit('Khong co thuoc ten "%s". Gan giong: %s' % (a.thuoc, gan))
    did = idx[0]
    print('Thuoc "%s" la dong %d trong %s (chi so %d)' % (drugs[did], did + 1, a.smiles, did))

    ses = doc_ten_tac_dung_phu(a.semat)
    print('Ten tac dung phu: %s' % ('doc duoc %d' % len(ses) if ses else 'KHONG doc duoc, se de trong'))

    print('\nDoc hai luot chay:')
    A = gom_fold(a.sach, a.prefix)      # khong ro ri
    B = gom_fold(a.rori, a.prefix)      # co ro ri

    # --- kiem tra hai luot dung cung bo cap va cung nhan ---
    ka, kb = khoa(A), khoa(B)
    sa, sb = set(ka), set(kb)
    if sa != sb:
        sys.exit('DUNG LAI: hai luot khong dung cung bo cap (%d vs %d, chung %d). '
                 'Khong so sanh duoc.' % (len(sa), len(sb), len(sa & sb)))
    pa = {k: float(v) for k, v in zip(ka, A['labels'])}
    pb = {k: float(v) for k, v in zip(kb, B['labels'])}
    khac = [k for k in pa if abs(pa[k] - pb[k]) > 1e-9]
    if khac:
        sys.exit('DUNG LAI: %d cap co nhan khac nhau giua hai luot.' % len(khac))
    print('  Hai luot dung cung %d cap va cung nhan. So sanh hop le.' % len(sa))

    predA = {k: float(v) for k, v in zip(ka, A['preds'])}
    predB = {k: float(v) for k, v in zip(kb, B['preds'])}

    # ---------------- bang 1: rieng mot thuoc ----------------
    rows = []
    for (d, s) in sa:
        if d != did:
            continue
        rows.append({'se_id': s,
                     'se_name': ses[s] if ses and s < len(ses) else '',
                     'label': pa[(d, s)],
                     'pred_khong_rori': predA[(d, s)],
                     'pred_co_rori':    predB[(d, s)]})
    if not rows:
        sys.exit('Thuoc nay khong co cap nao trong tap danh gia.')
    rows.sort(key=lambda r: -r['pred_khong_rori'])
    for i, r in enumerate(rows, 1):
        r['hang_khong_rori'] = i
    tmp = sorted(rows, key=lambda r: -r['pred_co_rori'])
    for i, r in enumerate(tmp, 1):
        r['hang_co_rori'] = i

    out1 = 'case_study_%s.csv' % ten
    cols = ['se_id', 'se_name', 'label', 'pred_khong_rori', 'hang_khong_rori',
            'pred_co_rori', 'hang_co_rori']
    with open(out1, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    nco = sum(1 for r in rows if r['label'] > 0)
    print('\n%s: %d cap trong tap danh gia, %d cap co nhan that' % (drugs[did], len(rows), nco))
    if nco:
        ma = np.mean([r['hang_khong_rori'] for r in rows if r['label'] > 0])
        mb = np.mean([r['hang_co_rori']    for r in rows if r['label'] > 0])
        print('  Hang trung binh cua cap CO NHAN: khong ro ri %.1f | co ro ri %.1f' % (ma, mb))
    print('  Da ghi %s' % out1)

    # ---------------- bang 2: hieu chuan theo tung muc, toan bo du lieu ----------------
    lab = np.array([pa[k] for k in sa])
    xa  = np.array([predA[k] for k in sa])
    xb  = np.array([predB[k] for k in sa])
    out2 = 'calibration_theo_muc.csv'
    with open(out2, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['muc', 'so_cap', 'tb_khong_rori', 'sd_khong_rori',
                    'tb_co_rori', 'sd_co_rori'])
        for lv in sorted(set(lab.tolist())):
            m = lab == lv
            w.writerow([lv, int(m.sum()),
                        round(float(xa[m].mean()), 6), round(float(xa[m].std(ddof=1)), 6),
                        round(float(xb[m].mean()), 6), round(float(xb[m].std(ddof=1)), 6)])
    print('  Da ghi %s' % out2)


if __name__ == '__main__':
    main()
