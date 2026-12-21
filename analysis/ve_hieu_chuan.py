# -*- coding: utf-8 -*-
"""Hinh 3 cua bai: hieu chuan du doan theo muc tan suat."""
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
    'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 600, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
})
C_A, C_B, C_T = '#4472c4', '#ed7d31', '#1f2328'
CM = 1/2.54



def mo(*ten):
    """Mo ten file dau tien co that."""
    for t in ten:
        if os.path.exists(t):
            return open(t, encoding='utf-8')
    raise SystemExit('Khong thay file nao trong: %s' % ', '.join(ten))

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
