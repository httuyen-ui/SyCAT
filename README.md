# SyCAT

Code, results and dataset splits for SyCAT (Symmetric Cross-Attention
Transformer) and the leakage-free evaluation protocol it is evaluated under.
HSTrans appears only as the baseline.

Nothing from the upstream HSTrans repository is redistributed here: it carries no
licence file, so `scripts/setup_upstream.sh` fetches its code and the benchmark
data at commit `9a1ff76`.

## 1. Code

```
src/run_sycat.py        SyCAT. --cross-impl clean is the paper's version
src/run_hstrans.py        baseline, run under the same protocol
src/common.py             data, folds, substructure selection, training, metrics
src/chay_seed2.py         both models at the second seed
src/gop_seed.py           pools seeds, checks the protocols match, paired tests
src/calibrate_overlap.py  the three readings of Overlap@N%
src/export_splits.py      writes the train / validation / test split of every fold
analysis/                 regenerates every table and figure
```

```bash
pip install -r requirements.txt
bash scripts/setup_upstream.sh
cd src
python run_sycat.py --seed 1 --folds 5 --eval-dropout off --out runs/sycat_s1
python run_hstrans.py --seed 1 --folds 5 --eval-dropout off --out runs/hstrans_s1
python chay_seed2.py && python gop_seed.py
```

Do not run the two models concurrently against a shared substructure cache, and
never combine `--resume` with `--clean`.

## 2. Results

`predictions/` holds twelve runs: five SyCAT, five baseline, and two of the
baseline with the padding-masking step of Section 2.4 added. Each carries the
per-pair predictions of every fold, the per-fold metrics and the recorded
protocol.
`logs/` holds the training logs, `PREDICTION.md` the hypothesis and thresholds
written before the leakage run completed, and `analysis/so_lieu_tat_ca.csv` the
per-fold table every reported number comes from.

| Paper | File the script writes | Script |
|---|---|---|
| Figure 2 | `Fig5_leakage_effect` | `ve_hinh.py` |
| Figure 3 | `Fig7_calibration` | `ve_hieu_chuan.py` |
| Figure 4 | `Fig3_three_readings` | `ve_hinh.py` |
| Figure 5 | `Fig4_paired_difference` | `ve_hinh.py` |

```bash
cd analysis && python gom_so_lieu.py .. && python solieu_moi.py
python ve_hinh.py && python ve_hieu_chuan.py
```

## 3. Dataset splits

`dataset/seed<N>/fold<k>_{train,val,test}.csv`, rows of `Drug_id, SE_id, Label`.
Each seed covers 74,142 pairs, the 37,071 annotated pairs plus an equal number
sampled and labelled 0, in five label-stratified folds over pairs. The
early-stopping runs hold out 10% of each training portion as validation.

`export_splits.py` calls the same functions the training runs call, so the split
released here cannot drift from the split that was run.

```bash
python src/export_splits.py --seed 1
python src/export_splits.py --seed 2
python src/export_splits.py --seed 1 --verify predictions/hstrans_20261111_080547
```

The last line checks the exported test folds against the saved predictions and
prints `PASS` only if all five match.
