# -*- coding: utf-8 -*-
"""Ve 4 hinh cho ban thao CATrans, toan bo so lieu lay tu so_lieu.csv
(da doi chieu khop Bang 2, 3, 4, 5 cua ban thao)."""
import csv, statistics as st
import matplotlib
matplotlib.use('Agg')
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
    'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 600, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
})
C_H, C_C, C_GREY = '#4472c4', '#ed7d31', '#9e9e9e'
C_N = '#7a9a3f'
CM = 1 / 2.54

# Mot nguon duy nhat, sinh tu moi results.json bang gom_so_lieu.py.
# Bo cac hang khong co overlap@10_paper: do la lan chay cu truoc khi them thuoc do,
# khong dung cho bang hay hinh nao.
R = [r for r in csv.DictReader(open('so_lieu_tat_ca.csv', encoding='utf-8'))
     if r.get('thu_muc') and r.get('overlap@10_paper')
     and r['overlap@10_paper'].lower() not in ('nan', 'none')]
M      = ['RMSE', 'MAE', 'SCC', 'overlap@10_paper']
MLAB   = ['RMSE', 'MAE', 'SCC', 'Overlap@10%']

def sel(**kw):
    return [r for r in R if all(str(r[k]) == str(v) for k, v in kw.items())]

def vals(rows, m):
    return [float(r[m]) for r in rows if r[m]]

# ---------------------------------------------------------------- Hinh 2
# Do lech so voi so da cong bo, tinh bang do lech chuan cua fold (Bang 2)
PUB = {'RMSE': 1.390, 'MAE': 0.725, 'SCC': 0.527, 'overlap@10_paper': 0.436}
last = sel(model='hstrans', select='last', leaky_sub='0', seed='1')
val  = sel(model='hstrans', select='val',  leaky_sub='0', seed='1')

dev = {}
for lab, rows in (('Final epoch', last), ('Early stopping', val)):
    dev[lab] = [abs(st.mean(vals(rows, m)) - PUB[m]) / st.stdev(vals(rows, m)) for m in M]

fig, ax = plt.subplots(figsize=(13.5 * CM, 6.2 * CM))
x, w = np.arange(len(M)), 0.36
ax.bar(x - w/2, dev['Final epoch'],    w, label='Final epoch',    color=C_H, edgecolor='white', linewidth=.4)
ax.bar(x + w/2, dev['Early stopping'], w, label='Early stopping', color=C_C, edgecolor='white', linewidth=.4)
ax.axhline(2, color='#c00000', lw=1.0, ls='--', zorder=0)
ax.text(len(M) - 0.46, 2.18, 'criterion fixed in advance (2 sd)', color='#c00000',
        fontsize=8, ha='right')
for xi, v in zip(x - w/2, dev['Final epoch']):
    ax.text(xi, v + .12, '%.2f' % v, ha='center', fontsize=7.5)
for xi, v in zip(x + w/2, dev['Early stopping']):
    ax.text(xi, v + .12, '%.2f' % v, ha='center', fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(MLAB)
ax.set_ylabel('Deviation from published value\n(fold standard deviations)')
ax.set_ylim(0, 8.3); ax.legend(frameon=False, loc='upper left')
fig.savefig('Fig2_reproducibility.png'); fig.savefig('Fig2_reproducibility.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Hinh 3
# Ba tuong phan ghep cap tren tung fold (Bang 4)
def folds(model, **kw):
    out = []
    for sd in ('1', '2'):
        out += sorted(sel(model=model, select='last', leaky_sub='0', seed=sd, **kw),
                      key=lambda r: int(r['fold']))
    return out
FH, FC, FN = folds('hstrans'), folds('catrans'), folds('catrans_native')
CONTRAST = [('direct \u2212 HSTrans',    FC, FH, C_C),
            ('inherited \u2212 HSTrans', FN, FH, C_N),
            ('inherited \u2212 direct',  FN, FC, C_GREY)]
fig, axes = plt.subplots(1, 4, figsize=(16.0 * CM, 6.2 * CM))
for ax, m, lab in zip(axes, M, MLAB):
    allv = []
    for i, (cl, A, B, col) in enumerate(CONTRAST):
        d = [float(a[m]) - float(b[m]) for a, b in zip(A, B)]
        allv += d
        jit = i + np.linspace(-0.17, 0.17, len(d))
        ax.scatter(jit, d, s=13, color=col, edgecolor='white', linewidth=.35, zorder=3,
                   label=cl if ax is axes[0] else None)
        ax.hlines(st.mean(d), i - 0.26, i + 0.26, color='#333333', lw=1.5, zorder=4)
    ax.axhline(0, color='#555555', lw=0.9, ls=':', zorder=1)
    ax.set_title(lab)
    ax.set_xticks([])
    ax.set_xlim(-0.5, 2.5)
    lim = max(abs(v) for v in allv) * 1.25
    ax.set_ylim(-lim, lim)
    ax.tick_params(axis='y', labelsize=7.5)
axes[0].set_ylabel('paired difference per fold\n(10 folds, 2 seeds)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='lower center', ncol=3, fontsize=8.2,
           handletextpad=.3, columnspacing=2.0, bbox_to_anchor=(0.5, -0.045))
fig.subplots_adjust(wspace=0.42)
fig.savefig('Fig4_paired_difference.png'); fig.savefig('Fig4_paired_difference.pdf'); plt.close(fig)
print('Hinh 2, 3 xong')

# ---------------------------------------------------------------- Hinh 4
# Ba cach doc Overlap@10% kem chance va ceiling (Bang 3)
READ = [('Pooled top-$K$',   0.4213, 0.4140, 0.1004, 0.6387),
        ('Per-drug top-$K$', 0.2431, 0.2394, 0.1178, 0.4759),
        ('Precision@10%',    0.9138, 0.9131, 0.5000, 1.0000)]
fig, ax = plt.subplots(figsize=(13.5 * CM, 7.0 * CM))
x, w = np.arange(3), 0.24
for i, (lab, h, c, ch, ce) in enumerate(READ):
    ax.add_patch(plt.Rectangle((i - 0.44, ch), 0.88, ce - ch, facecolor='#eeeeee',
                               edgecolor='none', zorder=0))
    ax.hlines(ce, i - 0.44, i + 0.44, color='#555555', lw=1.1, zorder=2,
              label='ceiling' if i == 0 else None)
    ax.hlines(ch, i - 0.44, i + 0.44, color='#555555', lw=1.1, ls=':', zorder=2,
              label='chance' if i == 0 else None)
    frac = 100 * (h - ch) / (ce - ch)
    ax.text(i, ce + .018, '%.1f%% of range' % frac, ha='center',
            va='bottom', fontsize=7.2, color='#555555', zorder=4)
ax.bar(x - w/2, [r[1] for r in READ], w, label='HSTrans', color=C_H, zorder=3)
ax.bar(x + w/2, [r[2] for r in READ], w, label='CATrans', color=C_C, zorder=3)
for i, r in enumerate(READ):
    ax.text(i - w/2, r[1] + .015, '%.4f' % r[1], ha='center', fontsize=7.4, zorder=4)
    ax.text(i + w/2, r[2] + .015, '%.4f' % r[2], ha='center', fontsize=7.4, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(['%s\nchance %.2f, ceiling %.2f' % (r[0], r[3], r[4]) for r in READ])
ax.set_ylabel('Overlap@10% on identical predictions')
ax.set_ylim(0, 1.24); ax.set_xlim(-0.62, 2.62)
ax.legend(frameon=False, loc='upper left', ncol=4, columnspacing=1.2, handlelength=1.4)
fig.savefig('Fig3_three_readings.png'); fig.savefig('Fig3_three_readings.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Hinh 5
# Tac dong cua ro ri (Bang 5)
clean = sel(model='hstrans', select='last', leaky_sub='0')
leaky = sel(model='hstrans', select='last', leaky_sub='1')
fig, axes = plt.subplots(1, 4, figsize=(16.0 * CM, 5.8 * CM))
for ax, m, lab in zip(axes, M, MLAB):
    a, b = vals(clean, m), vals(leaky, m)
    mu = [st.mean(a), st.mean(b)]
    sd = [st.stdev(a), st.stdev(b)]
    ax.bar([0, 1], mu, 0.6, yerr=sd, capsize=2.5, color=[C_H, C_C],
           error_kw={'elinewidth': .8, 'capthick': .8}, zorder=3)
    ax.axhline(PUB[m], color='#c00000', lw=1.0, ls='--', zorder=4)
    rng = max(max(mu) + max(sd), PUB[m]) - min(min(mu) - max(sd), PUB[m])
    ax.text(1.66, PUB[m] + rng * 0.025, 'published', color='#c00000', fontsize=7.5,
            va='bottom', ha='right')
    d = 100 * (mu[1] - mu[0]) / mu[0]
    ax.set_title(('%s\n%+.1f%%' % (lab, d)).replace('-', '\u2212'))
    ax.set_xticks([0, 1]); ax.set_xticklabels(['leakage-\nfree', 'with\nleakage'], fontsize=8)

    lo = min(min(mu) - max(sd), PUB[m]); hi = max(max(mu) + max(sd), PUB[m])
    pad = (hi - lo) * 0.28
    ax.set_ylim(max(0, lo - pad), hi + pad); ax.set_xlim(-0.6, 1.7)
    ax.tick_params(axis='y', labelsize=7.5)
fig.savefig('Fig5_leakage_effect.png'); fig.savefig('Fig5_leakage_effect.pdf'); plt.close(fig)
print('Hinh 4, 5 xong')
