#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_catrans.py — CATrans.

NGUYEN TAC
==========
CATrans = HSTrans + cross-attention hai chieu + residual fusion. Khong them gi
khac. Moi thanh phan con lai lay NGUYEN XI tu Net.py:

  Embeddings(2586, 200, 50, 0.1)                      giong het Trans
  Encoder_MultipleLayers(8, 200, 512, 8, 0.1, 0.1)    giong het Trans
  interaction Z = E_d @ E_s^T                         giong het Trans
  F.dropout(p=0.3) tren Z                             giong het Trans
  icnn = Conv2d(1, 3, 3, padding=0) -> 3x48x48 = 6912 giong het Trans
  decoder 6912 -> 512 -> 64 -> 32 -> 1                giong het Trans, ke ca
      thu tu Linear -> ReLU -> BatchNorm (khong phai Linear -> BN -> ReLU) va
      lop 32 khong co BatchNorm

Lam vay thi moi chenh lech giua hai bang CHI co the den tu cross-attention —
dung dieu bai bao dang khang dinh.

================================================================================
HAI CACH LAM CROSS-ATTENTION, VA TAI SAO CHUNG KHAC NHAU
================================================================================
Encoder.py cua ban DA CO SAN cross-attention: SelfAttention.forward(..., fusion)
voi fusion=True nhan vao [x_d, x_e] va tinh ca hai chieu bang query/key/value
va query2/key2/value2. Net.py cung da chua san cho noi:

    self.CrossAttention = False
    if self.CrossAttention:
        x_d, x_e = self.crossAttentionencoder([x_d, x_e], DrugMask, True)

tuc la CATrans ban dau duoc thiet ke de bat co nay len. Nhung duong fusion do
LECH voi cong thuc (11)-(13) trong bai o HAI CHO:

  (a) RESIDUAL BAT CHEO.
      Trong SelfAttention, context_layer = probs1 @ V_d la ngu canh cua TAC DUNG
      PHU, context_layer1 = probs @ V_s la ngu canh cua THUOC. Chung duoc xep
      index 0 va 1 theo thu tu do. Nhung trong Attention.forward, input_tensor
      lai la cat(x_d, x_e) — index 0 la THUOC. SelfOutput cong hai thu cung
      index lai voi nhau, nen ket qua la:
          index 0 = LayerNorm(dense(ngu canh TAC DUNG PHU) + x_d)
          index 1 = LayerNorm(dense(ngu canh THUOC)        + x_e)
      Vi ca hai chuoi deu dai 50 nen khong bao loi, chi am tham sai.
      Bai viet E_d_fused = E_d + E_d' — cong vao CHINH NO, khong bat cheo.

  (b) MASK DUNG SAI.
      attention_scores (key la vi tri TAC DUNG PHU) va attention_scores1 (key la
      vi tri THUOC) deu cong CUNG MOT attention_mask, ma Net.py truyen vao
      DrugMask. Nghia la padding cua nhanh tac dung phu khong he duoc che.

--cross-impl clean   (MAC DINH)
    Dung nn.MultiheadAttention, residual KHONG bat cheo, moi chieu dung dung
    mask cua minh. Khop voi cong thuc (11)-(13) trong bai.

--cross-impl native
    Dung dung Encoder_MultipleLayers(fusion=True) cua Encoder.py, y nhu dong
    da chua san trong Net.py. Tai hien duoc CATrans "ban goc", ke ca hai diem
    lech o tren.

NEN CHAY CA HAI. Neu clean tot hon native thi do chinh la mot ket qua dang viet
vao bai. Neu native tot hon thi phai sua lai cong thuc (11)-(13) cho khop code,
chu khong duoc de bai mo ta mot dang ma code chay mot dang.

================================================================================
NEU BAN DA CO CODE CATrans THAT
================================================================================
    python run_catrans.py --model-from Net_catrans --model-class CATrans
Chi khi do con so moi so sanh duoc voi bai cu cua ban.

Chay:
    python run_catrans.py --eval-dropout off
    python run_catrans.py --eval-dropout off --cross-impl native
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

import common
from Encoder import Encoder_MultipleLayers, Embeddings, LayerNorm

# Hang so doc tu Net.py — giu y het de hai model cong bang
VOCAB = 2586
EMB_SIZE = 200
MAX_LEN = 50
N_LAYER = 8
INTERMEDIATE = 512
N_HEADS = 8
ATTN_DROPOUT = 0.1
HIDDEN_DROPOUT = 0.1
EMB_DROPOUT = 0.1
INTERACTION_DROPOUT = 0.3


class CleanCrossAttention(nn.Module):
    """
    Cong thuc (11)-(13) trong bai, dung nguyen van:

        E_d' = CrossAttn(Q=E_d, K=E_s, V=E_s)
        E_s' = CrossAttn(Q=E_s, K=E_d, V=E_d)
        E_d_fused = LayerNorm(E_d + E_d')
        E_s_fused = LayerNorm(E_s + E_s')

    Hai huong dung hai bo trong so RIENG: quan he thuoc -> tac dung phu khong
    doi xung voi chieu nguoc lai. Dat --share-cross-weights de thu ban chia se.
    """

    def __init__(self, d_model=EMB_SIZE, n_heads=N_HEADS,
                 dropout=ATTN_DROPOUT, share_weights=False):
        super().__init__()
        self.d2s = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                         batch_first=True)
        self.s2d = self.d2s if share_weights else nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_d = LayerNorm(d_model)     # LayerNorm cua Encoder.py
        self.norm_s = LayerNorm(d_model)

    @staticmethod
    def _safe(pad):
        """
        Hang nao bi che het 50 vi tri se lam softmax ra NaN. Chuyen xay ra khi
        mot tac dung phu khong co substructure nao vuot nguong p95 — identify_sub
        co bao so luong do. Mo vi tri 0 cho nhung hang nhu vay.
        (Net.py khong gap loi nay vi dung mask cong -10000, softmax ra phan bo
        deu chu khong NaN.)
        """
        allpad = pad.all(dim=1)
        if allpad.any():
            pad = pad.clone()
            pad[allpad, 0] = False
        return pad

    def forward(self, x_d, x_e, pad_d, pad_e):
        pd_, pe_ = self._safe(pad_d), self._safe(pad_e)
        d_att, _ = self.d2s(x_d, x_e, x_e, key_padding_mask=pe_, need_weights=False)
        e_att, _ = self.s2d(x_e, x_d, x_d, key_padding_mask=pd_, need_weights=False)
        return self.norm_d(x_d + d_att), self.norm_s(x_e + e_att)


class CATrans(nn.Module):
    def __init__(self, cross_impl='clean', cross_layers=1,
                 share_cross_weights=False, eval_dropout=True):
        super().__init__()
        self.device = 'cpu'
        self.dropout = INTERACTION_DROPOUT
        self.eval_dropout = eval_dropout
        self.cross_impl = cross_impl

        self.embDrug = Embeddings(VOCAB, EMB_SIZE, MAX_LEN, EMB_DROPOUT)
        self.embSide = Embeddings(VOCAB, EMB_SIZE, MAX_LEN, EMB_DROPOUT)

        self.encoderDrug = Encoder_MultipleLayers(
            N_LAYER, EMB_SIZE, INTERMEDIATE, N_HEADS, ATTN_DROPOUT, HIDDEN_DROPOUT)
        self.encoderSide = Encoder_MultipleLayers(
            N_LAYER, EMB_SIZE, INTERMEDIATE, N_HEADS, ATTN_DROPOUT, HIDDEN_DROPOUT)

        # <<< toan bo khac biet so voi Trans nam o day >>>
        if cross_impl == 'native':
            # dung dong da chua san trong Net.py
            self.crossAttentionencoder = Encoder_MultipleLayers(
                cross_layers, EMB_SIZE, INTERMEDIATE, N_HEADS,
                ATTN_DROPOUT, HIDDEN_DROPOUT)
        else:
            self.cross = CleanCrossAttention(
                EMB_SIZE, N_HEADS, ATTN_DROPOUT, share_cross_weights)

        self.icnn = nn.Conv2d(1, 3, 3, padding=0)      # 50x50 -> 3x48x48 = 6912
        self.decoder = nn.Sequential(                  # y het Net.py
            nn.Linear(6912, 512), nn.ReLU(True),
            nn.BatchNorm1d(512),
            nn.Linear(512, 64), nn.ReLU(True),
            nn.BatchNorm1d(64),
            nn.Linear(64, 32), nn.ReLU(True),
            nn.Linear(32, 1),
        )

    def forward(self, Drug, SE, DrugMask, SEMsak):
        batch = Drug.size(0)

        Drug = Drug.long().to(self.device)
        SE = SE.long().to(self.device)
        dmask = DrugMask.long().to(self.device)
        smask = SEMsak.long().to(self.device)

        # mask cong (B,1,1,50) — dung cach Net.py lam
        add_d = ((1.0 - dmask.unsqueeze(1).unsqueeze(2)) * -10000.0).float()
        add_s = ((1.0 - smask.unsqueeze(1).unsqueeze(2)) * -10000.0).float()

        x_d = self.encoderDrug(self.embDrug(Drug).float(), add_d, False)
        x_e = self.encoderSide(self.embSide(SE).float(), add_s, False)

        if self.cross_impl == 'native':
            # Net.py: self.crossAttentionencoder([x_d, x_e], DrugMask, True)
            out = self.crossAttentionencoder([x_d.float(), x_e.float()], add_d, True)
            x_d, x_e = out[0], out[1]
        else:
            x_d, x_e = self.cross(x_d, x_e, dmask == 0, smask == 0)

        x_d = x_d.masked_fill((dmask == 0).unsqueeze(-1), 0.0)
        x_e = x_e.masked_fill((smask == 0).unsqueeze(-1), 0.0)

        # Net.py nhan element-wise roi sum theo chieu embedding — y het tich vo
        # huong, nen o day dung bmm cho gon va nhanh hon
        i_v = torch.bmm(x_d, x_e.transpose(1, 2)).unsqueeze(1)   # (B,1,50,50)
        i_v = F.dropout(i_v, p=self.dropout,
                        training=(True if self.eval_dropout else self.training))

        f = self.icnn(i_v).view(int(batch), -1)
        return self.decoder(f)


def main():
    ap = argparse.ArgumentParser(description='CATrans')
    common.add_common_args(ap)
    ap.add_argument('--cross-impl', choices=['clean', 'native'], default='clean',
                    help="'clean' = dung cong thuc (11)-(13) trong bai. "
                         "'native' = dung duong fusion co san trong Encoder.py, "
                         "ke ca residual bat cheo va mask dung sai. Xem docstring.")
    ap.add_argument('--cross-layers', type=int, default=1,
                    help='so lop cross-attention, chi dung cho --cross-impl native')
    ap.add_argument('--share-cross-weights', action='store_true')
    ap.add_argument('--eval-dropout', choices=['on', 'off'], default='on',
                    help='PHAI dat GIONG gia tri da dung cho run_hstrans.py')
    ap.add_argument('--model-from', type=str, default='',
                    help='module chua model CATrans that cua ban, vd Net_catrans')
    ap.add_argument('--model-class', type=str, default='CATrans')
    args = ap.parse_args()

    if args.model_from:
        import importlib
        cls = getattr(importlib.import_module(args.model_from), args.model_class)
        build = cls
        src = f'{args.model_from}.{args.model_class} (code cua ban)'
    else:
        def build():
            return CATrans(cross_impl=args.cross_impl,
                           cross_layers=args.cross_layers,
                           share_cross_weights=args.share_cross_weights,
                           eval_dropout=(args.eval_dropout == 'on'))
        src = f'dung theo bai, cross_impl={args.cross_impl}'

    warn = ('   (!! residual bat cheo + mask dung sai — xem docstring)'
            if args.cross_impl == 'native' and not args.model_from else '')
    header = [
        f'Kien truc: {src}{warn}',
        'Ngoai cross-attention, moi thanh phan lay nguyen tu Net.py: Embeddings, '
        'Encoder_MultipleLayers, Conv2d(1,3,3), decoder 6912->512->64->32->1',
        f'eval_dropout={args.eval_dropout}  share_cross_weights={args.share_cross_weights}',
    ]
    common.execute('catrans', build, args, header)


if __name__ == '__main__':
    main()
