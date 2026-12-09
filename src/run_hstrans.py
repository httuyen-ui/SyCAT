#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_hstrans.py — HSTrans chay lai TRUNG THUC.

"Trung thuc" o day nghia la: KIEN TRUC khong dong mot dong nao. Model lay thang
class Trans trong Net.py cua ban. Thu duy nhat duoc sua la GIAO THUC chay quanh
no, va moi cho sua deu la cho ma ban goc sai hoac khong tai lap duoc:

  1. identify_sub chay TRONG vong fold, chi tren tap train
     (main-goc.py goi identify_sub(data, 0) mot lan tren TOAN BO du lieu o dong
     412, truoc vong fold -> dac trung cua mot cap test phu thuoc vao chinh nhan
     cua no. Day la leakage that.)

  2. File substructure ghi theo fold
     (main-goc.py bi ghi de bien k trong vong lap nen ten file thanh
     SE_sub_index_50_35.npy mot cach tinh co, roi Data_Encoder hardcode dung
     cai _35 do.)

  3. Seed day du + tat cudnn.benchmark
     (hai luot chay truoc cua ban cung seed ma fold 0 ra 1.4418 va 1.4711.)

  4. wd = 0.01, dung bang main-goc.py
     (lan truoc ban de 0.0 — tuc bo regularization cua ban goc. Log cho thay
     loss tut tu 314 xuong 20 ma RMSE test dung yen tu epoch 20: overfit.)

  5. Chon epoch theo validation cat tu tap train, khong dung test
     (muon ve hanh vi cu: --select last --val-frac 0)

  6. Metric viet lai trong common.py, khong dung utils.py
     (ham overlap_at_top_percent trong utils.py that ra la Precision@N% tren ca
     tap 50/50 — khong phai cong thuc (25) trong bai. Day la ly do ban chay lai
     ra 0.903 trong khi bang trong bai ghi 0.436. common.py tinh CA HAI va in
     canh nhau.)

MOT LOI TRONG Net.py BAN NEN BIET
---------------------------------
Dong 118:   i_v = F.dropout(i_v, p=self.dropout)
F.dropout mac dinh training=True, nen dropout 0.3 VAN HOAT DONG luc eval, du da
goi model.eval(). Nghia la moi lan danh gia cung mot model tren cung du lieu se
ra so khac nhau — day gan nhu chac chan la nguyen nhan chinh khien hai luot chay
cua ban lech nhau, chu khong phai cudnn.

Mac dinh file nay GIU NGUYEN loi do (--eval-dropout on) dung tinh than "trung
thuc". Nhung khi chay so lieu de dua vao bai, hay chay:

    python run_hstrans.py --eval-dropout off
    python run_catrans.py --eval-dropout off

Hai file dung chung mot co nay nen bat hay tat thi ca hai deu nhu nhau, van cong
bang. Minh khuyen tat: ket qua test khong nen phu thuoc vao mot lan tung xu xac.

Chay:
    python run_hstrans.py --clean              # luot dau, xoa sach thu muc runs/
    python run_hstrans.py --eval-dropout off   # luot lay so cho bai
"""

import argparse
import torch.nn.functional as F

import common
from Net import Trans


def patch_eval_dropout(model):
    """
    Bit lai F.dropout trong Trans.forward de no ton trong model.training.
    Khong sua Net.py — chi thay ham F.dropout ma instance nay nhin thay.
    """
    import types
    import torch

    orig_forward = model.forward

    def forward(self, Drug, SE, DrugMask, SEMsak):
        real = F.dropout
        try:
            F.dropout = (lambda x, p=0.5, training=None, inplace=False:
                         real(x, p, self.training, inplace))
            return orig_forward(Drug, SE, DrugMask, SEMsak)
        finally:
            F.dropout = real

    model.forward = types.MethodType(forward, model)
    return model


def main():
    ap = argparse.ArgumentParser(description='HSTrans chay lai trung thuc')
    common.add_common_args(ap)
    ap.add_argument('--eval-dropout', choices=['on', 'off'], default='on',
                    help="'on' = giu nguyen loi cua Net.py (dropout van chay luc "
                         "eval). 'off' = sua. Lay so cho bai thi dung 'off', va "
                         "nho chay run_catrans.py voi cung gia tri.")
    args = ap.parse_args()

    def build():
        m = Trans()
        if args.eval_dropout == 'off':
            patch_eval_dropout(m)
        return m

    header = [
        'Kien truc: Net.py -> class Trans, KHONG sua mot dong nao',
        f'eval_dropout={args.eval_dropout}'
        + ('   (!! dropout 0.3 van chay luc eval — ket qua se nhieu)'
           if args.eval_dropout == 'on' else '   (da sua, eval tat dropout)'),
    ]
    common.execute('hstrans', build, args, header)


if __name__ == '__main__':
    main()
