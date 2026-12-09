# -*- coding: utf-8 -*-
"""Gom moi results.json duoi mot thu muc goc thanh MOT bang per-fold duy nhat.

Chay:  python gom_so_lieu.py .            -> so_lieu_tat_ca.csv
       python gom_so_lieu.py . --out x.csv

Moi hang la mot fold cua mot lan chay. Cac truong nhan dang (model, seed,
leaky_sub, cross_impl, select) deu doc tu results.json chu khong tu ten thu
muc, nen doi ten thu muc khong lam hong duong dan tai lap.

Lan chay CATrans dung duong hop nhat ke thua (--cross-impl native) duoc ghi
model = 'catrans_native' de tach khoi ban cai dat truc tiep, dung voi cach
ve_hinh.py va solieu_moi.py goi ten chung.
"""
import argparse, csv, glob, json, os

COT = ['thu_muc', 'duong_dan', 'model', 'seed', 'leaky_sub', 'cross_impl',
       'select', 'fold', 'RMSE', 'MAE', 'SCC', 'overlap@10_paper']


def quet(goc):
    hang = []
    for f in sorted(glob.glob(os.path.join(goc, '**', 'results.json'), recursive=True)):
        d = os.path.dirname(f)
        with open(f, encoding='utf-8') as fh:
            j = json.load(fh)
        a = j.get('args', {})
        mo = j.get('model', '')
        if mo == 'catrans' and a.get('cross_impl') == 'native':
            mo = 'catrans_native'
        for k, m in enumerate(j.get('folds', [])):
            hang.append({
                'thu_muc': os.path.basename(d.rstrip('/\\')),
                'duong_dan': d,
                'model': mo,
                'seed': a.get('seed'),
                'leaky_sub': int(bool(a.get('leaky_sub'))),
                'cross_impl': a.get('cross_impl', ''),
                'select': a.get('select'),
                'fold': k,
                'RMSE': m.get('RMSE'), 'MAE': m.get('MAE'),
                'SCC': m.get('SCC'), 'overlap@10_paper': m.get('overlap@10_paper'),
            })
    return hang


def day_du(rs):
    """Lan chay co du thuoc do overlap@10_paper o ca 5 fold."""
    return all(str(r.get('overlap@10_paper') or '').strip().lower()
               not in ('', 'nan', 'none') for r in rs)


def so_khop(a, b):
    """Hai lan chay cho so lieu giong nhau tren tung fold."""
    if len(a) != len(b):
        return False
    for x, y in zip(sorted(a, key=lambda r: int(r['fold'])),
                    sorted(b, key=lambda r: int(r['fold']))):
        for c in ('RMSE', 'MAE', 'SCC', 'overlap@10_paper'):
            u, v = str(x[c] or ''), str(y[c] or '')
            if u == v:
                continue
            try:
                if abs(float(u) - float(v)) > 1e-12:
                    return False
            except ValueError:
                return False
    return True


def bo_trung(hang):
    """Mot lan chay = mot bo (model, seed, leaky_sub, select).

    Quet de quy nen mot thu muc duoc sao chep di noi khac trong cay se xuat
    hien hai lan. Giu mot ban, va chi khi so lieu that su giong nhau.
    """
    # Cung mot thu muc co the bi quet nhieu lan (vi du goc A va goc B long nhau).
    mot_lan = {}
    for h in hang:
        mot_lan[(h['duong_dan'], int(h['fold']))] = h

    nhom = {}
    for h in mot_lan.values():
        nhom.setdefault((h['model'], h['seed'], h['leaky_sub'], h['select']), {}) \
             .setdefault(h['duong_dan'], []).append(h)

    def uu_tien(d):
        # Thu muc ket qua that nam duoi mot thu muc ten bat dau bang 'runs'.
        # Ban sao tam (vi du chep ra Desktop roi de lai trong cay) thi khong.
        phan = d.replace('\\', '/').split('/')
        return (0 if any(x.lower().startswith('runs') for x in phan) else 1, d)

    giu, ghi_chu = [], []
    for khoa, theo_dd in sorted(nhom.items()):
        dd = sorted(theo_dd, key=uu_tien)
        if len(dd) > 1:
            du = [d for d in dd if day_du(theo_dd[d])]
            if du and len(du) < len(dd):
                for d in dd:
                    if d not in du:
                        ghi_chu.append('bo (thieu overlap@10_paper): %s' % d)
                dd = du
        if len(dd) > 1:
            goc = dd[0]
            khac = [d for d in dd[1:] if not so_khop(theo_dd[goc], theo_dd[d])]
            if khac:
                raise SystemExit(
                    'XUNG DOT: %s xuat hien o nhieu thu muc voi so lieu KHAC nhau:\n  %s\n'
                    'Hay xoa hoac chuyen cac thu muc khong dung ra ngoai cay quet.'
                    % (' / '.join(map(str, khoa)), '\n  '.join(dd)))
            for d in dd[1:]:
                ghi_chu.append('bo (ban sao trung khop): %s' % d)
            dd = [goc]
        giu += theo_dd[dd[0]]
    return giu, ghi_chu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('goc', nargs='*', default=['.'])
    ap.add_argument('--out', default='so_lieu_tat_ca.csv')
    a = ap.parse_args()

    hang = []
    for g in a.goc:
        hang += quet(g)
    if not hang:
        raise SystemExit('Khong thay results.json nao duoi %s' % a.goc)

    hang, ghi_chu = bo_trung(hang)
    for g in ghi_chu:
        print('  ', g)

    with open(a.out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=COT)
        w.writeheader()
        w.writerows(hang)

    print('%d hang | %d lan chay -> %s' % (len(hang), len({h['thu_muc'] for h in hang}), a.out))
    kho = sorted({(h['model'], h['seed'], h['leaky_sub'], h['select'], h['thu_muc']) for h in hang})
    print('%-16s %-5s %-6s %-6s %s' % ('model', 'seed', 'leaky', 'select', 'thu muc'))
    for mo, sd, lk, se, tm in kho:
        print('%-16s %-5s %-6s %-6s %s' % (mo, sd, lk, se, tm))


if __name__ == '__main__':
    main()
