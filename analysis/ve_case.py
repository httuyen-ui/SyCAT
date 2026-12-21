# -*- coding: utf-8 -*-
"""Hinh 6 (case study Ibuprofen) va Hinh 7 (hieu chuan theo muc)."""
import csv, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    # Liberation Serif (Linux) va Times New Roman (Windows) khop nhau ve
    # kich thuoc chu, nen hinh ra giong nhau tren ca hai may. DejaVu Serif
    # chi la luoi cuoi cung de khong vo, hinh se khac mot chut.
    'font.serif': ['Liberation Serif', 'Times New Roman', 'Nimbus Roman',
                   'DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 600, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
})
C_A, C_B, C_T = '#4472c4', '#ed7d31', '#1f2328'
CM = 1/2.54

def mo(*ten):
    """Mo ten file dau tien co that.

    case_study.py ghi ra case_study_<thuoc>.csv va calibration_theo_muc.csv.
    Truoc day hai file nay duoc doi ten tay thanh ibu.csv va cal.csv, lam dut
    duong dan tai lap. Nhan ca hai kieu ten de khong hong ban cu.
    """
    for t in ten:
        if os.path.exists(t):
            return open(t, encoding='utf-8')
    raise SystemExit('Khong thay file nao trong: %s\n'
                     'Chay truoc: python case_study.py --sach <thu_muc_sach> '
                     '--rori <thu_muc_rori> --thuoc ibuprofen' % ', '.join(ten))


R = [r for r in csv.DictReader(mo('case_study_ibuprofen.csv', 'ibu.csv')) if r.get('se_id')]
name = [r['se_name'] for r in R]
lab  = np.array([float(r['label']) for r in R])
pa   = np.array([float(r['pred_khong_rori']) for r in R])
pb   = np.array([float(r['pred_co_rori']) for r in R])

# ------------------------------------------------- Hinh 6
from scipy import stats
pos  = lab > 0
maea, maeb = np.abs(pa[pos]-lab[pos]).mean(), np.abs(pb[pos]-lab[pos]).mean()
rka  = np.argsort(np.argsort(-pa)) + 1
rkb  = np.argsort(np.argsort(-pb)) + 1
mra, mrb = rka[pos].mean(), rkb[pos].mean()
pw   = stats.wilcoxon(rka[pos], rkb[pos]).pvalue

order = np.argsort(-pa)[:20][::-1]
fig = plt.figure(figsize=(16.5*CM, 10.5*CM))
gs  = fig.add_gridspec(2, 2, width_ratios=[2.25, 1], hspace=.75, wspace=.30)
ax  = fig.add_subplot(gs[:, 0])
y, h = np.arange(len(order)), 0.36
ax.barh(y + h/2, pa[order], h, color=C_A, label='leakage-free', zorder=2)
ax.barh(y - h/2, pb[order], h, color=C_B, label='with leakage', zorder=2)
ax.scatter(lab[order], y, s=26, marker='D', facecolor='white',
           edgecolor=C_T, linewidth=1.0, zorder=4, label='true frequency')
ax.set_yticks(y); ax.set_yticklabels([name[i] for i in order], fontsize=7.6)
ax.set_xlabel('frequency on the 0\u20135 label scale')
ax.set_xlim(-0.18, 5.5); ax.set_ylim(-0.8, len(order) - 0.2)
ax.grid(axis='x', color='#e8e8e8', lw=.6, zorder=0); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=3,
          fontsize=8, handlelength=1.3, columnspacing=1.5)
ax.set_title('(a)  twenty highest-ranked side effects', loc='left', fontsize=9, pad=22)

def minibar(axx, va, vb, ylab, title, note):
    axx.bar([0, 1], [va, vb], .55, color=[C_A, C_B], zorder=3)
    for xi, v in zip([0, 1], [va, vb]):
        axx.text(xi, v * 1.03, '%.2f' % v, ha='center', fontsize=7.8)
    axx.set_xticks([0, 1]); axx.set_xticklabels(['leakage-\nfree', 'with\nleakage'], fontsize=7.8)
    axx.set_ylabel(ylab, fontsize=8.2)
    axx.set_ylim(0, max(va, vb) * 1.32); axx.set_xlim(-.65, 1.65)
    axx.tick_params(axis='y', labelsize=7.6)
    axx.set_title(title, loc='left', fontsize=9)
    axx.text(.5, max(va, vb) * 1.20, note, ha='center', fontsize=7.4, color='#666666')

minibar(fig.add_subplot(gs[0, 1]), maea, maeb,
        'mean absolute error', '(b)  error on the 35\n      annotated pairs',
        ('%.1f%%' % (100*(maeb-maea)/maea)).replace('-', '\u2212'))
minibar(fig.add_subplot(gs[1, 1]), mra, mrb,
        'mean rank (of 89)', '(c)  rank of the 35\n      annotated pairs',
        'Wilcoxon $p$ = %.2f' % pw)
fig.savefig('Fig6_case_study_ibuprofen.png'); fig.savefig('Fig6_case_study_ibuprofen.pdf')
plt.close(fig)
print('MAE %.3f -> %.3f (%+.1f%%) | hang %.1f -> %.1f (p=%.3f)' % (maea, maeb, 100*(maeb-maea)/maea, mra, mrb, pw))

# ------------------------------------------------- Hinh 7
C = [r for r in csv.DictReader(mo('calibration_theo_muc.csv', 'cal.csv')) if r.get('muc')]
lv = np.array([float(r['muc']) for r in C])
ma = np.array([float(r['tb_khong_rori']) for r in C]); sa = np.array([float(r['sd_khong_rori']) for r in C])
mb = np.array([float(r['tb_co_rori'])   for r in C]); sb = np.array([float(r['sd_co_rori'])   for r in C])
n  = np.array([int(r['so_cap']) for r in C])

fig, ax = plt.subplots(figsize=(13.5*CM, 8.0*CM))
ax.plot([-.2, 5.2], [-.2, 5.2], color='#aaaaaa', lw=.9, ls='--', zorder=1,
        label='perfect calibration')
ax.errorbar(lv - .075, ma, yerr=sa, fmt='o', ms=5, color=C_A, capsize=3,
            elinewidth=.9, capthick=.9, zorder=3, label='leakage-free')
ax.errorbar(lv + .075, mb, yerr=sb, fmt='^', ms=5, color=C_B, capsize=3,
            elinewidth=.9, capthick=.9, zorder=3, label='with leakage')
ax.set_xlabel('true frequency level'); ax.set_ylabel('predicted frequency')
ax.set_xticks(lv)
ax.set_xticklabels(['%d\nn=%s' % (int(v), format(c, ',')) for v, c in zip(lv, n)])
ax.set_xlim(-.4, 5.4); ax.set_ylim(-1.1, 5.9)
ax.legend(frameon=False, loc='upper left')
fig.savefig('Fig7_calibration.png'); fig.savefig('Fig7_calibration.pdf'); plt.close(fig)
print('xong')
