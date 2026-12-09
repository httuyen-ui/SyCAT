# -*- coding: utf-8 -*-
"""Tat ca so lieu moi cho ban thao, tinh tu cac lan chay."""
import csv, statistics as st, json
from scipy import stats

R=[r for r in csv.DictReader(open('so_lieu_tat_ca.csv',encoding='utf-8')) if r.get('thu_muc')]
M=['RMSE','MAE','SCC','overlap@10_paper']; LAB=['RMSE','MAE','SCC','Overlap@10%']

def chon(**dk):
    """Lay cac fold cua mot lan chay, nhan dien theo noi dung results.json
    chu khong theo ten thu muc, de doi ten thu muc cung khong hong."""
    rs=[r for r in R if all(str(r[k])==str(v) for k,v in dk.items())]
    rs=sorted(rs, key=lambda r:int(r['fold']))
    if len(rs)!=5:
        raise SystemExit('Mong doi 5 fold cho %s, tim thay %d' % (dk, len(rs)))
    return {m:[float(r[m]) for r in rs] for m in M}

pool=lambda a,b:{m:a[m]+b[m] for m in M}

H = pool(chon(model='hstrans',        seed=1, leaky_sub=0, select='last'),
         chon(model='hstrans',        seed=2, leaky_sub=0, select='last'))
C = pool(chon(model='catrans',        seed=1, leaky_sub=0, select='last'),
         chon(model='catrans',        seed=2, leaky_sub=0, select='last'))
N = pool(chon(model='catrans_native', seed=1, leaky_sub=0, select='last'),
         chon(model='catrans_native', seed=2, leaky_sub=0, select='last'))
L = pool(chon(model='hstrans',        seed=1, leaky_sub=1, select='last'),
         chon(model='hstrans',        seed=2, leaky_sub=1, select='last'))

f4 = lambda v: '%.4f' % v
out = {}
print('========== BANG 4 (10 fold, 2 seed) ==========')
print('%-12s %-18s %-18s %-18s' % ('','HSTrans','CATrans clean','CATrans native'))
for m,l in zip(M,LAB):
    print('%-12s %s ± %s   %s ± %s   %s ± %s' % (l,
        f4(st.mean(H[m])), f4(st.stdev(H[m])), f4(st.mean(C[m])), f4(st.stdev(C[m])),
        f4(st.mean(N[m])), f4(st.stdev(N[m]))))
    out['t4_'+m] = dict(H=[st.mean(H[m]),st.stdev(H[m])], C=[st.mean(C[m]),st.stdev(C[m])],
                        N=[st.mean(N[m]),st.stdev(N[m])])
print()
for nm,A,B in (('clean',C,H),('native',N,H)):
    print('--- %s vs HSTrans ---' % nm)
    for m,l in zip(M,LAB):
        d=[x-y for x,y in zip(A[m],B[m])]
        w=stats.wilcoxon(A[m],B[m]).pvalue; t=stats.ttest_rel(A[m],B[m]).pvalue
        win=sum(1 for x in d if (x<0 if m in ('RMSE','MAE') else x>0))
        print('  %-12s %+.4f  t p=%.3f  W p=%.3f  thang %d/10' % (l, st.mean(d), t, w, win))
        out['%s_vs_H_%s' % (nm,m)] = dict(diff=st.mean(d), t=t, w=w, win=win)
    print()
print('--- native vs clean ---')
for m,l in zip(M,LAB):
    w=stats.wilcoxon(N[m],C[m]).pvalue; t=stats.ttest_rel(N[m],C[m]).pvalue
    d=[x-y for x,y in zip(N[m],C[m])]
    win=sum(1 for x in d if (x<0 if m in ('RMSE','MAE') else x>0))
    print('  %-12s %+.4f  t p=%.3f  W p=%.3f  thang %d/10' % (l, st.mean(d), t, w, win))
    out['N_vs_C_'+m] = dict(diff=st.mean(d), t=t, w=w, win=win)

print()
print('========== BANG 5 (ro ri, 10 fold, 2 seed) ==========')
PUB={'RMSE':1.390,'MAE':0.725,'SCC':0.527,'overlap@10_paper':0.436}
print('%-12s %-18s %-18s %-10s %s' % ('','Leakage-free','With leakage','Thay doi','Published'))
for m,l in zip(M,LAB):
    a,b = st.mean(H[m]), st.mean(L[m])
    ch = 100*(b-a)/a
    print('%-12s %s ± %s   %s ± %s   %+6.1f%%    %.3f' % (l,
        f4(a), f4(st.stdev(H[m])), f4(b), f4(st.stdev(L[m])), ch, PUB[m]))
    w=stats.wilcoxon(L[m],H[m]).pvalue
    out['t5_'+m] = dict(clean=[a,st.stdev(H[m])], leaky=[b,st.stdev(L[m])], pct=ch, w=w)
    print('%-12s   Wilcoxon ghep cap p=%.4f' % ('', w))
json.dump(out, open('so_moi.json','w'), indent=1)
print('\nDa ghi so_moi.json')
