#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
common.py — Phan dung chung cho run_hstrans.py va run_catrans.py.

TAI SAO CO FILE NAY, thay vi nhet het vao hai file rieng:
toan bo van de cua lan truoc la hai mo hinh chay duoi hai giao thuc khac nhau
roi dem so sanh voi nhau. Neu copy pipeline ra hai file, sau vai lan sua chung
se lech nhau va loi do quay lai. O day: chia fold, chon substructure, ham loss,
cach tinh metric — tat ca nam o DUNG MOT CHO. Hai file chay chi khac nhau o
dung mot thu: kien truc model.

Ban van chay tung file mot nhu da muon:
    python run_hstrans.py --clean
    python run_catrans.py

CAC MOC QUAN TRONG DOC DUOC TU Net.py (dung de giu hai model cong bang):
  vocab substructure   2586  (Embeddings(input_dim_drug=2586))
  do dai chuoi         50    cho ca thuoc va tac dung phu
  embedding            200 chieu
  encoder              8 lop, 8 head, intermediate 512, dropout 0.1
  interaction          Z = E_d @ E_s^T  (ban goc viet kieu nhan element-wise
                       roi sum theo chieu embedding — ket qua y het tich vo huong)
  conv                 Conv2d(1, 3, 3, padding=0), stride 1
                       -> 3 x 48 x 48 = 6912   <- day la nguon goc so 6912
  decoder              6912 -> 512 -> 64 -> 32 -> 1
                       thu tu la Linear -> ReLU -> BatchNorm  (KHONG phai
                       Linear -> BN -> ReLU nhu sach giao khoa), va lop 32
                       khong co BatchNorm. Giu nguyen de so sanh cong bang.
"""

import json
import os
import pickle
import random
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data as torchdata
from sklearn.model_selection import StratifiedKFold

from Net import drug2emb_encoder
from smiles2vector import load_drug_smile

SMILES_FILE = 'data/drug_SMILES_750.csv'
DRUG_SIDE_PKL = 'data/drug_side.pkl'

N_SE = 994
EMB_VOCAB = 2586      # Net.py: Embeddings(input_dim_drug=2586)
SUB_BUFFER = 2686     # identify_sub ban goc cap phat 2686 cot
MAX_LEN = 50          # Net.py: Embeddings(..., 50, ...)
L_S = 50


# ==============================================================================
# TINH TAI LAP
# ==============================================================================

def set_determinism(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


# ==============================================================================
# METRIC
# ==============================================================================

def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def _mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def _scc(y, p):
    from scipy.stats import spearmanr
    if len(y) < 2:
        return 0.0
    r = spearmanr(np.asarray(y, float), np.asarray(p, float)).correlation
    return 0.0 if (r is None or np.isnan(r)) else float(r)


def regression_metrics(labels, preds):
    """RMSE / MAE / SCC tren cac cap CO NHAN (label > 0), giong HSTrans goc."""
    labels, preds = np.asarray(labels, float), np.asarray(preds, float)
    pos = labels > 0
    if not pos.any():
        return dict(RMSE=0.0, MAE=0.0, SCC=0.0, n_pos=0)
    return dict(RMSE=_rmse(labels[pos], preds[pos]),
                MAE=_mae(labels[pos], preds[pos]),
                SCC=_scc(labels[pos], preds[pos]),
                n_pos=int(pos.sum()))


def overlap_per_drug(labels, preds, drug_ids, percent=10, min_pairs=10):
    """
    CONG THUC (25) TRONG BAI — con so de dua vao bang so sanh.

    Voi tung thuoc: chi lay cap co nhan, xep hang theo pred va theo nhan that,
    lay top ceil(|T| * p/100) moi ben, do phan giao, chia cho k. Trung binh
    tren cac thuoc. Thuoc co duoi min_pairs cap bi bo (top 10% cua 3 cap la 1
    muc — con so do khong noi len gi).

    GOI CA 5 FOLD roi moi goi ham nay: moi cap nam o dung mot fold test nen gop
    lai la dung ma tran day du, moi thuoc co ~49 tac dung phu thay vi ~10.
    """
    labels, preds = np.asarray(labels, float), np.asarray(preds, float)
    drug_ids = np.asarray(drug_ids)
    keep = labels > 0
    labels, preds, drug_ids = labels[keep], preds[keep], drug_ids[keep]

    scores, used, skipped = [], 0, 0
    for d in np.unique(drug_ids):
        m = drug_ids == d
        yt, yp = labels[m], preds[m]
        if len(yt) < min_pairs:
            skipped += 1
            continue
        k = max(1, min(int(np.ceil(len(yt) * percent / 100.0)), len(yt)))
        top_t = set(np.argsort(-yt, kind='stable')[:k].tolist())
        top_p = set(np.argsort(-yp, kind='stable')[:k].tolist())
        scores.append(len(top_t & top_p) / k)
        used += 1
    return (float(np.mean(scores)) if scores else 0.0), used, skipped


def overlap_topk_global(labels, preds, percent=10):
    """
    CONG THUC (20) CUA BAI HSTrans, theo cach doc KHOP VOI SO LIEU cua ho.

    Lay top-N% cua ca fold test (KE CA cap negative nhan 0) theo du doan, lay
    top-N% theo nhan that, do phan giao, chia cho k.

    Luu y: loi van trong bai HSTrans viet "TP la so mau duong trong top N% cua
    ket qua du doan, T la tong so mau trong tap test" — doc sat nghia thi do la
    Precision@N%, va do chinh la thu utils.py cai dat. Nhung tren tap can bang
    50/50, Precision@N% se GIAM khi N tang va luon tren 0.5 voi mo hinh chay
    duoc; bang cua ho lai TANG theo N (0.129 / 0.463 / 0.436 / 0.579) va deu
    duoi 0.5. Chinh ho cung viet "as the value of N increases, the tolerance
    range for Overlap@N% also expands" — chi dung voi cach doc top-k so top-k.
    Kiem lai bang tran ly thuyet thi HSTrans nam o 51-81% tran o ca bon muc N,
    con theo cach doc sat nghia thi ho se o DUOI muc doan bua.

    => day la SUY LUAN, khong phai trich dan. Neu lien he duoc tac gia thi nen
       hoi cho chac.
    """
    labels, preds = np.asarray(labels, float), np.asarray(preds, float)
    k = max(1, int(np.ceil(len(labels) * percent / 100.0)))
    top_p = set(np.argsort(-preds, kind='stable')[:k].tolist())
    top_t = set(np.argsort(-labels, kind='stable')[:k].tolist())
    return float(len(top_p & top_t) / k)


def precision_at_top_percent(labels, preds, percent=10):
    """
    Giong HET utils.overlap_at_top_percent cua ban.

    Day KHONG phai cong thuc (25). No xep hang toan bo tap test 50/50 mot luot
    roi dem bao nhieu trong top-k la positive — tuc la Precision@N%. Tren tap
    can bang 50/50 thi chi can phan biet positive voi negative, qua de, nen moi
    gia tri deu ~0.9. Day la ly do ban chay lai ra 0.903 trong khi bang trong
    bai ghi 0.436.

    Giu lai CHI DE doi chieu voi so cu va voi HSTrans Table 1.
    """
    labels, preds = np.asarray(labels, float), np.asarray(preds, float)
    k = max(1, int(np.ceil(len(labels) * percent / 100.0)))
    top = np.argsort(-preds, kind='stable')[:k]
    return float(np.sum(labels[top] > 0) / k)


# ==============================================================================
# DU LIEU
# ==============================================================================

def build_balanced_samples(drug_side, seed):
    """Tat ca cap co nhan + so luong bang the cap khong nhan (label 0)."""
    rng = random.Random(seed)
    M, N = drug_side.shape
    flat = np.zeros((M * N, 3), dtype=int)
    t = 0
    for i in range(M):
        for j in range(N):
            flat[t] = (i, j, drug_side[i, j])
            t += 1
    srt = flat[flat[:, 2].argsort()]
    n_pos = int(np.count_nonzero(srt[:, 2]))
    positives = srt[flat.shape[0] - n_pos:]
    negatives = srt[:flat.shape[0] - n_pos]
    sampled = negatives[rng.sample(range(negatives.shape[0]), n_pos)]
    return np.concatenate((positives, sampled), axis=0), n_pos


def identify_sub(records, fold_id, out_dir, log):
    """
    Chon substructure huu hieu cho tung tac dung phu.

    GIU NGUYEN cong thuc ban goc (he so phi dang z-score tren bang dong xuat
    hien co trong so nhan). Ba thu da sua so voi main-goc.py:
      - chi nhan tap TRAIN cua fold hien tai        -> het leakage
      - dung bien rieng sub_idx / cnt               -> het bug ghi de bien k
      - ghi file theo fold                          -> het hardcode _35
    Them mot chan: bo chi so >= 2586 vi Embeddings chi co 2586 dong. Thuc te
    cot 2586..2685 luon rong nen freq = nan va da bi loc, nhung chan ro rang
    van hon de no phu thuoc vao mot su trung hop.
    """
    se_ids = [r[0] for r in records]
    smiles = [r[1] for r in records]
    labels = [r[2] for r in records]
    os.makedirs(out_dir, exist_ok=True)

    cache, sub_of = {}, {}
    for i, sm in enumerate(smiles):
        if sm not in cache:
            v, _ = drug2emb_encoder(sm)
            cache[sm] = np.asarray(v).tolist()
        sub_of[i] = cache[sm]

    SE_sub = np.zeros((N_SE, SUB_BUFFER))
    for j in range(len(smiles)):
        s, lab = int(se_ids[j]), float(labels[j])
        for sub_idx in sub_of[j]:
            if sub_idx == 0:            # 0 la token padding
                continue
            SE_sub[s][int(sub_idx)] += lab

    n = SE_sub.sum()
    SE_p = SE_sub.sum(axis=1) / n
    Sub_p = SE_sub.sum(axis=0) / n
    SE_sub_p = SE_sub / n

    with np.errstate(divide='ignore', invalid='ignore'):
        denom = np.sqrt(np.outer(SE_p, Sub_p) / n * np.outer(1 - SE_p, 1 - Sub_p))
        freq = (SE_sub_p - np.outer(SE_p, Sub_p)) / denom
    freq[~np.isfinite(freq)] = np.nan
    freq[:, EMB_VOCAB:] = np.nan        # chan: Embeddings chi co 2586 dong

    thr = np.percentile(freq[~np.isnan(freq)], 95)

    SE_index = np.zeros((N_SE, L_S), dtype=int)
    n_short = n_empty = 0
    for i in range(N_SE):
        row = freq[i]
        order = np.argsort(row)[::-1]
        order = order[~np.isnan(row[order])]
        chosen = order[row[order] > thr][:L_S]
        SE_index[i, :len(chosen)] = chosen
        if len(chosen) < L_S:
            n_short += 1
        if len(chosen) == 0:
            n_empty += 1

    assert SE_index.max() < EMB_VOCAB, 'co chi so substructure vuot vocab 2586'
    SE_mask = (SE_index > 0).astype(np.float32)
    np.save(os.path.join(out_dir, f'SE_sub_index_50_{fold_id}.npy'), SE_index)
    np.save(os.path.join(out_dir, f'SE_sub_mask_50_{fold_id}.npy'), SE_mask)
    log(f'  [identify_sub] fold {fold_id}: nguong p95 = {thr:.4f} | '
        f'{n_short}/{N_SE} tac dung phu co duoi {L_S} substructure (phan con lai padding 0)')
    if n_empty:
        # Quan trong voi --cross-impl clean: hang bi che het 50 vi tri se lam
        # softmax ra NaN. CleanCrossAttention co chan, nhung van nen biet con so.
        log(f'  [identify_sub] fold {fold_id}: CANH BAO — {n_empty} tac dung phu '
            f'KHONG co substructure nao vuot nguong (ca hang la padding)')
    return SE_index, SE_mask


class PairDataset(torchdata.Dataset):
    """Tra ve them Drug_id va SE_id — thu con thieu de tinh Overlap theo thuoc."""

    def __init__(self, df, SE_index, SE_mask):
        self.df = df.reset_index(drop=True)
        self.SE_index, self.SE_mask = SE_index, SE_mask
        self._cache = {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        sm = row['Drug_smile']
        if sm not in self._cache:
            self._cache[sm] = drug2emb_encoder(sm)
        d_v, d_mask = self._cache[sm]
        s = int(row['SE_id'])
        return (np.asarray(d_v), self.SE_index[s],
                np.asarray(d_mask), self.SE_mask[s],
                float(row['Label']), int(row['Drug_id']), s)


def load_everything(seed, log):
    with open(DRUG_SIDE_PKL, 'rb') as f:
        drug_side = pickle.load(f)
    _, drug_smile = load_drug_smile(SMILES_FILE)
    samples, n_pos = build_balanced_samples(drug_side, seed)
    rows = [(int(s[1]), drug_smile[s[0]], int(s[2]), int(s[0])) for s in samples]
    df = pd.DataFrame(rows, columns=['SE_id', 'Drug_smile', 'Label', 'Drug_id'])
    log(f'\nDu lieu: {drug_side.shape[0]} thuoc x {drug_side.shape[1]} tac dung phu')
    log(f'  cap co nhan           : {n_pos:,}')
    log(f'  cap negative lay mau  : {n_pos:,}')
    log(f'  tong tap can bang     : {len(df):,}')
    return df


# ==============================================================================
# HUAN LUYEN
# ==============================================================================

def _run_epoch(model, loader, device, optimizer=None, loss_reduction='sum'):
    train = optimizer is not None
    model.train() if train else model.eval()
    losses, ys, ps, dids, sids = [], [], [], [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for d, s, dm, sm, y, did, sid in loader:
            y = y.float().to(device)
            if train:
                optimizer.zero_grad()
            pred = model(d, s, dm, sm)
            if isinstance(pred, (tuple, list)):
                pred = pred[0]
            pred = pred.flatten().to(device)
            se = (pred - y) ** 2
            # Ban goc HSTrans dung torch.SUM. Voi batch 128 thi sum cho gradient
            # lon gap 128 lan mean — doi sang mean ma giu lr=1e-4 thi coi nhu ha
            # learning rate 128 lan va model khong hoc kip. Mac dinh giu 'sum'.
            loss = se.sum() if loss_reduction == 'sum' else se.mean()
            if train:
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
            if not train:
                ys.append(y.detach().cpu().numpy())
                ps.append(pred.detach().cpu().numpy())
                dids.append(np.asarray(did))
                sids.append(np.asarray(sid))
    if train:
        return float(np.mean(losses)), None
    return float(np.mean(losses)), dict(
        labels=np.concatenate(ys), preds=np.concatenate(ps),
        drug_ids=np.concatenate(dids), se_ids=np.concatenate(sids))


def _rng_state():
    st = dict(py=random.getstate(), np=np.random.get_state(),
              torch=torch.get_rng_state())
    if torch.cuda.is_available():
        st['cuda'] = torch.cuda.get_rng_state_all()
    return st


def _rng_restore(st):
    random.setstate(st['py'])
    np.random.set_state(st['np'])
    torch.set_rng_state(st['torch'].cpu() if hasattr(st['torch'], 'cpu') else st['torch'])
    if 'cuda' in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([t.cpu() for t in st['cuda']])
        except Exception:
            pass


def _ckpt_path(out_dir, model_name, fold):
    return os.path.join(out_dir, f'{model_name}_fold{fold}_ckpt.pt')


def _ckpt_save(path, payload):
    """Ghi qua file tam roi doi ten: mat dien giua chung khong lam hong file cu."""
    tmp = path + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_fold(model_name, build_model, args, fold, df_tr, df_va, df_te,
             SE_index, SE_mask, device, out_dir, log):
    set_determinism(args.seed * 1000 + fold)     # fold k luon giong nhau

    def mk(df, shuf):
        return torchdata.DataLoader(
            PairDataset(df, SE_index, SE_mask), batch_size=args.batch_size,
            shuffle=shuf, num_workers=args.num_workers, drop_last=shuf)

    tr, va, te = mk(df_tr, True), mk(df_va, False), mk(df_te, False)

    model = build_model().to(device)
    if hasattr(model, 'device'):
        model.device = device        # Net.py hardcode self.device = 'cpu'
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f'  [{model_name}] fold {fold}: {n_par:,} tham so')

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    best, best_state, best_ep, bad = float('inf'), None, -1, 0
    use_val = args.select == 'val' and len(df_va) > 0

    # Chay tiep tu giua fold neu lan truoc dut o day. Chi khi co --resume, de mot
    # luot moi khong bao gio nhat phai checkpoint cu cua luot khac.
    start_ep, ck_path = 1, _ckpt_path(out_dir, model_name, fold)
    if args.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        best, best_ep, bad = ck['best'], ck['best_ep'], ck['bad']
        best_state = ck['best_state']
        _rng_restore(ck['rng'])
        start_ep = ck['epoch'] + 1
        log(f'  [{model_name}] fold {fold}: CHAY TIEP tu epoch {start_ep} '
            f'(checkpoint epoch {ck["epoch"]})')
        if start_ep > args.epochs:
            log(f'  [{model_name}] fold {fold}: checkpoint da o epoch cuoi, '
                f'bo qua huan luyen')

    for ep in range(start_ep, args.epochs + 1):
        tr_loss, _ = _run_epoch(model, tr, device, opt, args.loss_reduction)
        if use_val:
            _, vr = _run_epoch(model, va, device, None, args.loss_reduction)
            vm = regression_metrics(vr['labels'], vr['preds'])
            # MSE tren TOAN BO tap val (ke ca cap negative nhan 0) = dung ham
            # muc tieu dang toi uu. Khac han RMSE chi tren nhan duong.
            vm['loss'] = float(np.mean((vr['preds'] - vr['labels']) ** 2))
            crit = {'loss': vm['loss'], 'rmse_pos': vm['RMSE'],
                    'scc': -vm['SCC']}[args.select_metric]
            star = ''
            if crit < best - 1e-5:
                best, best_ep, bad = crit, ep, 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                star = '  *'
            else:
                bad += 1
            if ep % args.log_every == 0 or ep == args.epochs or star:
                log(f'    ep {ep:3d}/{args.epochs} loss {tr_loss:10.2f} | '
                    f'val MSE {vm["loss"]:.4f} | val RMSE+ {vm["RMSE"]:.4f} '
                    f'MAE+ {vm["MAE"]:.4f} SCC {vm["SCC"]:.4f}{star}')
            if args.patience and bad >= args.patience:
                log(f'    dung som o epoch {ep} (tot nhat: epoch {best_ep})')
                _ckpt_save(ck_path, dict(epoch=args.epochs, model=model.state_dict(),
                                         opt=opt.state_dict(), best=best,
                                         best_state=best_state, best_ep=best_ep,
                                         bad=bad, rng=_rng_state()))
                break
        elif ep % args.log_every == 0 or ep == args.epochs:
            log(f'    ep {ep:3d}/{args.epochs} loss {tr_loss:10.2f}')

        if args.ckpt_every and ep % args.ckpt_every == 0 and ep < args.epochs:
            _ckpt_save(ck_path, dict(epoch=ep, model=model.state_dict(),
                                     opt=opt.state_dict(), best=best,
                                     best_state=best_state, best_ep=best_ep,
                                     bad=bad, rng=_rng_state()))

    if best_state is not None:
        model.load_state_dict(best_state)
        log(f'  [{model_name}] fold {fold}: dung epoch {best_ep} '
            f'({args.select_metric} = {abs(best):.4f})')
    else:
        log(f'  [{model_name}] fold {fold}: dung epoch cuoi')

    _, res = _run_epoch(model, te, device, None, args.loss_reduction)
    for k, v in res.items():
        np.save(os.path.join(out_dir, f'{model_name}_fold{fold}_{k}.npy'), v)

    if os.path.exists(ck_path):      # fold xong roi thi khong can checkpoint nua
        os.remove(ck_path)

    m = regression_metrics(res['labels'], res['preds'])
    m['overlap@10_paper'] = overlap_topk_global(res['labels'], res['preds'], 10)
    m['precision@10_global'] = precision_at_top_percent(res['labels'], res['preds'], 10)
    m['best_epoch'] = best_ep if best_ep > 0 else args.epochs
    m['n_params'] = n_par
    log(f'  [{model_name}] fold {fold} TEST: RMSE {m["RMSE"]:.4f} | MAE {m["MAE"]:.4f} | '
        f'SCC {m["SCC"]:.4f} | Overlap@10%(bai) {m["overlap@10_paper"]:.4f}')
    return m, res


# ==============================================================================
# KHUNG CHAY CHUNG — hai file runner deu goi ham nay
# ==============================================================================

def add_common_args(ap):
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=0.01,
                    help='MAC DINH 0.01 — bang voi main-goc.py cua tac gia. '
                         'Lan truoc ban de 0.0, tuc bo regularization cua ban goc.')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--loss-reduction', choices=['sum', 'mean'], default='sum')
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--select', choices=['val', 'last'], default='val',
                    help="'last' = hanh vi cu (lay epoch cuoi). Log cu cho thay "
                         "RMSE dao dong 1.40-1.51 tu epoch 50 den 100, nen lay "
                         "epoch cuoi la lay mot diem ngau nhien tren dao dong do.")
    ap.add_argument('--select-metric', choices=['loss', 'rmse_pos', 'scc'],
                    default='loss',
                    help="Tieu chi chon epoch tren tap validation. 'loss' = MSE "
                         "tren TOAN BO tap val ke ca negative, tuc dung ham muc "
                         "tieu dang toi uu (KHUYEN DUNG). 'rmse_pos' = RMSE chi "
                         "tren nhan duong — tieu chi nay thuong dung rat som vi "
                         "mot bo du doan co cum quanh trung binh da an diem. "
                         "'scc' = chon theo tuong quan hang.")
    ap.add_argument('--patience', type=int, default=25, help='0 = tat dung som')
    ap.add_argument('--out', type=str, default='runs')
    ap.add_argument('--leaky-sub', action='store_true',
                    help='TAI HIEN RO RI cua main-goc.py: identify_sub chay MOT LAN '
                         'tren TOAN BO du lieu truoc vong fold, thay vi tung fold '
                         'tren tap train. Dung de DO muc lac quan do ro ri gay ra. '
                         'KHONG duoc dung cho so lieu chinh cua bai.')
    ap.add_argument('--clean', action='store_true',
                    help='XOA thu muc ket qua truoc khi chay — tranh tron hai luot')
    ap.add_argument('--ckpt-every', type=int, default=10,
                    help='Cu N epoch thi ghi checkpoint trong fold, de mat dien '
                         'giua chung van chay tiep duoc tu do. 0 = tat. '
                         'Checkpoint luu ca trang thai so ngau nhien nen chay tiep '
                         'cho ket qua GIONG HET luot lien mach.')
    ap.add_argument('--resume', type=str, default='',
                    help='CHAY TIEP mot luot da dut giua chung. Dua duong dan thu muc '
                         'ket qua cu, vd: runs/hstrans_20261111_080547. Fold nao da co '
                         'du file .npy va fold<k>.json thi bo qua, khong huan luyen lai. '
                         'Moi fold tu seed rieng (seed*1000+fold) nen ket qua GIONG HET '
                         'luot chay lien mach.')
    ap.add_argument('--cuda', type=str, default='cuda:0')
    ap.add_argument('--log-every', type=int, default=10)
    return ap


def _save_fold_meta(out_dir, model_name, fold, m):
    """Ghi chi so cua fold ngay khi fold do xong, de con chay tiep duoc neu dut."""
    with open(os.path.join(out_dir, f'{model_name}_fold{fold}.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(m, fh, indent=2, default=lambda o: o.item()
                  if hasattr(o, 'item') else str(o))


def _fold_cache(out_dir, model_name, fold):
    """Doc lai mot fold da chay xong. Tra None neu chua du file."""
    meta = os.path.join(out_dir, f'{model_name}_fold{fold}.json')
    keys = ('labels', 'preds', 'drug_ids', 'se_ids')
    paths = {k: os.path.join(out_dir, f'{model_name}_fold{fold}_{k}.npy') for k in keys}
    if not os.path.exists(meta) or not all(os.path.exists(v) for v in paths.values()):
        return None
    with open(meta, encoding='utf-8') as fh:
        m = json.load(fh)
    res = {k: np.load(v) for k, v in paths.items()}
    return m, res


def _protocol_key(args):
    """Nhung tham so lam doi ket qua. Resume ma khac mot trong so nay = tron hai luot."""
    return dict(folds=args.folds, seed=args.seed, epochs=args.epochs, lr=args.lr,
                wd=args.wd, batch_size=args.batch_size,
                loss_reduction=args.loss_reduction, val_frac=args.val_frac,
                select=args.select, select_metric=args.select_metric,
                patience=args.patience, leaky_sub=args.leaky_sub)


def execute(model_name, build_model, args, extra_header=()):
    """Chay het cac fold cho mot model, ghi ket qua, in bang tong hop."""

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.resume:
        out_dir = args.resume
        if not os.path.isdir(out_dir):
            raise SystemExit(f'\n[DUNG LAI] Khong thay thu muc {out_dir} de chay tiep.')
        if args.clean:
            raise SystemExit('\n[DUNG LAI] --resume va --clean khong di cung nhau.')
    else:
        out_dir = os.path.join(args.out,
                               f'{model_name}{"_LEAKY" if args.leaky_sub else ""}_{stamp}')
        if args.clean and os.path.isdir(args.out):
            shutil.rmtree(args.out)
    os.makedirs(out_dir, exist_ok=True)

    # Khoa giao thuc: chay tiep ma doi tham so = tron hai luot khac nhau vao mot
    # ket qua, va khong he bao gi. Chan tu dau.
    proto_f = os.path.join(out_dir, 'protocol.json')
    want_proto = _protocol_key(args)
    if os.path.exists(proto_f):
        with open(proto_f, encoding='utf-8') as fh:
            got_proto = json.load(fh)
        if got_proto != want_proto:
            raise SystemExit(
                f'\n[DUNG LAI] {out_dir} duoc chay voi\n  {got_proto}\n'
                f'nhung lan nay dung\n  {want_proto}\n'
                f'Khong duoc tron hai giao thuc. Bo --resume de chay luot moi.')
    else:
        with open(proto_f, 'w', encoding='utf-8') as fh:
            json.dump(want_proto, fh, indent=2)
    sub_dir = os.path.join(args.out,
                           'sub_LEAKY' if args.leaky_sub else 'sub_shared')
    log_path = os.path.join(out_dir, 'log.txt')

    def log(msg=''):
        print(msg, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(str(msg) + '\n')

    device = torch.device(args.cuda if torch.cuda.is_available() else 'cpu')
    log('=' * 78)
    log(f'{model_name.upper()} | {stamp}')
    for line in extra_header:
        log(line)
    log(f'folds={args.folds} seed={args.seed} epochs={args.epochs} lr={args.lr} '
        f'wd={args.wd} batch={args.batch_size} loss={args.loss_reduction}')
    log(f'select={args.select} select_metric={args.select_metric} '
        f'val_frac={args.val_frac} patience={args.patience}')
    log(f'device={device} | ket qua -> {out_dir}')
    log('=' * 78)

    set_determinism(args.seed)
    df_all = load_everything(args.seed, log)

    kf = StratifiedKFold(args.folds, random_state=args.seed, shuffle=True)
    splits = list(kf.split(np.zeros(len(df_all)), df_all['Label'].values))

    leaky_sub = None
    if args.leaky_sub:
        log('\n' + '!' * 74)
        log('!! CHE DO TAI HIEN RO RI — identify_sub chay tren TOAN BO du lieu,')
        log('!! dung nhu main-goc.py dong 412. Nhan cua cap test THAM GIA vao')
        log('!! viec chon substructure. So lieu ra KHONG duoc dua vao bai nhu')
        log('!! ket qua chinh — chi dung de do muc lac quan.')
        log('!' * 74)
        idx_f = os.path.join(sub_dir, 'SE_sub_index_50_all.npy')
        if os.path.exists(idx_f):
            leaky_sub = (np.load(idx_f).astype(int),
                         np.load(os.path.join(sub_dir, 'SE_sub_mask_50_all.npy')))
            log(f'  [identify_sub] dung lai file trong {sub_dir}')
        else:
            recs = list(zip(df_all['SE_id'], df_all['Drug_smile'], df_all['Label']))
            leaky_sub = identify_sub(recs, 'all', sub_dir, log)

    fold_metrics = []
    pooled = dict(labels=[], preds=[], drug_ids=[], se_ids=[])

    for fold, (tr_idx, te_idx) in enumerate(splits):
        log(f'\n--- {model_name} | fold {fold} ---')
        df_tr_full, df_te = df_all.iloc[tr_idx], df_all.iloc[te_idx]

        if args.select == 'val' and args.val_frac > 0:
            rng = np.random.RandomState(args.seed * 100 + fold)
            perm = rng.permutation(len(df_tr_full))
            n_val = int(len(df_tr_full) * args.val_frac)
            df_va, df_tr = df_tr_full.iloc[perm[:n_val]], df_tr_full.iloc[perm[n_val:]]
        else:
            df_va, df_tr = df_tr_full.iloc[:0], df_tr_full

        log(f'  train {len(df_tr):,} | val {len(df_va):,} | test {len(df_te):,}')

        cached = _fold_cache(out_dir, model_name, fold) if args.resume else None
        if cached is not None:
            m, res = cached
            log(f'  [{model_name}] fold {fold}: DA CHAY XONG tu truoc, dung lai ket qua '
                f'(RMSE {m["RMSE"]:.4f} | MAE {m["MAE"]:.4f} | SCC {m["SCC"]:.4f})')
            fold_metrics.append(m)
            for key in pooled:
                pooled[key].append(res[key])
            continue

        # Substructure chon mot lan cho moi fold va DUNG CHUNG cho ca hai model
        # (thu muc sub_shared), nen khong model nao duoc loi the.
        if leaky_sub is not None:
            SE_index, SE_mask = leaky_sub
            log(f'  [identify_sub] fold {fold}: dung bo TOAN CUC (che do ro ri)')
            m, res = run_fold(model_name, build_model, args, fold, df_tr, df_va,
                              df_te, SE_index, SE_mask, device, out_dir, log)
            _save_fold_meta(out_dir, model_name, fold, m)
            fold_metrics.append(m)
            for key in pooled:
                pooled[key].append(res[key])
            continue

        idx_f = os.path.join(sub_dir, f'SE_sub_index_50_{fold}.npy')
        if os.path.exists(idx_f):
            # File cache chi dung voi DUNG bo (seed, folds, val_frac) da sinh ra
            # no. Dung lai file sinh tu seed khac = dac trung khong khop voi cach
            # chia fold hien tai, va loi do khong he bao gi. Chan tu dau.
            meta_f = os.path.join(sub_dir, 'cache_key.json')
            want = dict(seed=args.seed, folds=args.folds,
                        val_frac=(args.val_frac if args.select == 'val' else 0.0))
            if os.path.exists(meta_f):
                with open(meta_f, encoding='utf-8') as fh:
                    got = json.load(fh)
                if got != want:
                    raise SystemExit(
                        f'\n[DUNG LAI] File substructure trong {sub_dir} duoc sinh voi\n'
                        f'  {got}\nnhung lan chay nay dung\n  {want}\n'
                        f'Chia fold khac nhau thi dac trung khong con dung. '
                        f'Xoa thu muc {sub_dir} roi chay lai,\n'
                        f'va nho chay lai CA HAI model cho dong bo.')
            else:
                log(f'  [identify_sub] LUU Y: {sub_dir} khong co cache_key.json '
                    f'(sinh truoc ban nay). Chay kiem_tra_leakage.py --dung-lai de xac minh.')
            SE_index = np.load(idx_f).astype(int)
            SE_mask = np.load(os.path.join(sub_dir, f'SE_sub_mask_50_{fold}.npy'))
            log(f'  [identify_sub] fold {fold}: dung lai file da co trong {sub_dir}')
        else:
            recs = list(zip(df_tr['SE_id'], df_tr['Drug_smile'], df_tr['Label']))
            SE_index, SE_mask = identify_sub(recs, fold, sub_dir, log)
            with open(os.path.join(sub_dir, 'cache_key.json'), 'w',
                      encoding='utf-8') as fh:
                json.dump(dict(seed=args.seed, folds=args.folds,
                               val_frac=(args.val_frac if args.select == 'val' else 0.0)),
                          fh)

        m, res = run_fold(model_name, build_model, args, fold, df_tr, df_va,
                          df_te, SE_index, SE_mask, device, out_dir, log)
        _save_fold_meta(out_dir, model_name, fold, m)
        fold_metrics.append(m)
        for k in pooled:
            pooled[k].append(res[k])

    pooled = {k: np.concatenate(v) for k, v in pooled.items()}

    summary = {}
    for k in ('RMSE', 'MAE', 'SCC', 'overlap@10_paper', 'precision@10_global'):
        v = [f[k] for f in fold_metrics]
        summary[k] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                          folds=[round(x, 4) for x in v])
    for pct in (1, 5, 10, 20):
        o, used, skipped = overlap_per_drug(pooled['labels'], pooled['preds'],
                                            pooled['drug_ids'], percent=pct)
        summary[f'overlap_per_drug@{pct}'] = dict(value=o, drugs_used=used,
                                                  drugs_skipped=skipped)

    log(f'\n{"=" * 78}\nTONG HOP {model_name.upper()} — {args.folds} fold\n{"=" * 78}')
    for k in ('RMSE', 'MAE', 'SCC'):
        log(f'  {k:24s} {summary[k]["mean"]:.4f} +/- {summary[k]["std"]:.4f}   '
            f'tung fold: {summary[k]["folds"]}')
    log(f'  {"Overlap@10% (cong thuc 20)":26s} '
        f'{summary["overlap@10_paper"]["mean"]:.4f} +/- '
        f'{summary["overlap@10_paper"]["std"]:.4f}'
        f'   <- SO SANH DUOC voi Table 1 cua HSTrans (ho ghi 0.436)')
    o10 = summary['overlap_per_drug@10']
    log(f'  {"Overlap@10% per-drug":26s} {o10["value"]:.4f}'
        f'              <- cach bai CATrans dang MO TA (khac bai HSTrans)')
    log(f'  {"Prec@10% global (utils.py)":26s} '
        f'{summary["precision@10_global"]["mean"]:.4f} +/- '
        f'{summary["precision@10_global"]["std"]:.4f}'
        f'   <- doc sat loi van cong thuc 20; tren tap 50/50 thi vo nghia')
    log(f'  so thuoc dung cho per-drug: {o10["drugs_used"]} '
        f'(bo {o10["drugs_skipped"]} thuoc co duoi 10 cap)')

    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(model=model_name, timestamp=stamp, args=vars(args),
                       folds=fold_metrics, summary=summary),
                  f, indent=2, ensure_ascii=False)

    log(f'\nDa ghi {out_dir}/results.json')
    log(f'        {out_dir}/{model_name}_fold<k>_{{labels,preds,drug_ids,se_ids}}.npy')
    log('\nChay xong CA HAI model roi thi:  python compare.py')
    return summary
