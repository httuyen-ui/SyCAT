"""
chay_seed2.py — chay ca HSTrans va CATrans voi seed 2, noi tiep nhau, tu dong
chay tiep neu bi dut giua chung.

Vi sao can seed 2: ket luan "khong khac biet" hien dua tren 5 fold cua mot seed.
Them seed 2 cho 10 gia tri ghep cap, thu hep khoang tin cay khoang 1,4 lan, va
du de kiem lai quan sat ve phuong sai o muc 4.4 — hien moi la gia thuyet.

Moi thu khac giu NGUYEN nhu luot seed 1: eval-dropout off, select last,
val-frac 0, patience 0. Chi doi --seed.

Dung:
    python chay_seed2.py

Mat dien thi chay lai dung lenh do — script tu tim thu muc dang do va chay tiep.
Muon seed khac:  python chay_seed2.py --seed 3
"""

import os
import sys
import glob
import json
import argparse
import subprocess

COMMON = ['--eval-dropout', 'off', '--select', 'last',
          '--val-frac', '0', '--patience', '0']


def tim_thu_muc_dang_do(out_dir, model):
    """Tra ve thu muc run cu neu co fold chua xong, nguoc lai None."""
    if not os.path.isdir(out_dir):
        return None
    cands = sorted(glob.glob(os.path.join(out_dir, f'{model}_*')))
    cands = [c for c in cands if os.path.isdir(c)]
    if not cands:
        return None
    d = cands[-1]
    if os.path.exists(os.path.join(d, 'results.json')):
        return None          # da xong han, khong chay tiep nua
    return d


def chay(script, model, out_dir, seed, extra):
    cmd = [sys.executable, script] + COMMON + ['--seed', str(seed),
                                               '--out', out_dir] + extra
    resume = tim_thu_muc_dang_do(out_dir, model)
    if resume:
        cmd += ['--resume', resume]
        print(f'\n[{model}] Tim thay luot dang do: {resume}')
        print(f'[{model}] Chay tiep tu do.\n')
    else:
        done = sorted(glob.glob(os.path.join(out_dir, f'{model}_*',
                                             'results.json')))
        if done:
            print(f'\n[{model}] DA CHAY XONG: {os.path.dirname(done[-1])}')
            print(f'[{model}] Bo qua. Muon chay lai thi xoa thu muc {out_dir}.\n')
            return os.path.dirname(done[-1])
        print(f'\n[{model}] Bat dau luot moi, seed {seed}.\n')

    print('  ' + ' '.join(cmd) + '\n')
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f'\n[{model}] DUNG LAI: lenh tra ve ma loi {r.returncode}.\n'
                         f'Sua loi roi chay lai chinh script nay — '
                         f'cac fold da xong se duoc giu.')
    done = sorted(glob.glob(os.path.join(out_dir, f'{model}_*', 'results.json')))
    return os.path.dirname(done[-1]) if done else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=2)
    ap.add_argument('--chi-hstrans', action='store_true')
    ap.add_argument('--chi-catrans', action='store_true')
    args = ap.parse_args()

    s = args.seed
    out_h = f'runs_s{s}_hstrans'
    out_c = f'runs_s{s}_catrans'

    print('=' * 74)
    print(f'CHAY SEED {s} CHO CA HAI MODEL')
    print('=' * 74)
    print(f'  HSTrans -> {out_h}')
    print(f'  CATrans -> {out_c}')
    print('  Moi tham so khac giu nguyen nhu luot seed 1.')
    print('  Uoc tinh khoang 11 gio moi model.')
    print('=' * 74)

    dh = dc = None
    if not args.chi_catrans:
        dh = chay('run_hstrans.py', 'hstrans', out_h, s, [])
    if not args.chi_hstrans:
        dc = chay('run_catrans.py', 'catrans', out_c, s, [])

    print('\n' + '=' * 74)
    print('XONG')
    print('=' * 74)
    if dh:
        print(f'  HSTrans: {dh}')
    if dc:
        print(f'  CATrans: {dc}')
    print('\nBuoc tiep theo — gop ca hai seed lai roi kiem dinh tren 10 fold:')
    print(f'  python gop_seed.py \\')
    print(f'      --hstrans runs\\hstrans_<seed1> {dh or out_h} \\')
    print(f'      --catrans runs_catrans\\catrans_<seed1> {dc or out_c}')


if __name__ == '__main__':
    main()
