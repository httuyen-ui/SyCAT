# CATrans

Code for the paper *"CATrans: symmetric cross-attention and leakage-free evaluation of substructure-aware Transformers for drug side-effect frequency prediction"*.

The paper does two things: it re-evaluates the released HSTrans implementation under a
protocol in which the features of a test pair are built without reference to its label,
and it tests whether making the drug–side-effect coupling symmetric (CATrans) improves
any reported metric.

## What is and is not in this repository

`src/` holds **our** code. The upstream HSTrans implementation and the benchmark data are
**not redistributed here** — the upstream repository carries no licence file. Run
`scripts/setup_upstream.sh` to fetch them at the pinned commit; it copies `Net.py`,
`Encoder.py`, `smiles2vector.py` and four data files into `src/`.

Upstream: Xu K., Wang M., Zou X., Liu J., Wei A., Chen J., Tang C.
*HSTrans: homogeneous substructures transformer for predicting frequencies of
drug-side effects.* Neural Networks, 2025, 181: 106779.
<https://github.com/Dtdtxuky/HSTrans>, commit `9a1ff76`.

The benchmark itself is Galeano et al. (Nature Communications, 2020, 11: 4575):
750 drugs x 994 side effects, 37,071 annotated pairs, balanced to 74,142.

## Layout

```
src/
  common.py             data loading, folds, substructure selection, training loop,
                        metrics; shared by both models so that the two never run
                        under different protocols
  run_hstrans.py        baseline. Architecture untouched: imports class Trans from
                        the upstream Net.py. Only the protocol around it changes.
  run_catrans.py        CATrans. Adds one multi-head attention module per direction
                        on top of the same encoders.
  chay_seed2.py         runs both models at a second seed, back to back
  gop_seed.py           pools seeds, checks that the protocols matched, runs the
                        paired tests over all folds
  calibrate_overlap.py  the three readings of Overlap@N%, with chance and ceiling

scripts/setup_upstream.sh   fetches upstream code and data at the pinned commit
analysis/
  gom_so_lieu.py        walks every results.json and writes one per-fold table
  solieu_moi.py         every statistic reported in the paper, from that table
  ve_hinh.py            Figures 2 to 5
  case_study.py         extracts the single-drug case study from saved predictions
  ve_case.py            Figures 6 and 7
predictions/            one folder per run: per-pair predictions, per-fold metrics
                        and the recorded protocol. Ten runs, 24 MB.
```

## Regenerating the tables and figures

Every number and every figure comes from the saved predictions, with no value
typed in by hand:

```bash
cd analysis
python gom_so_lieu.py ..            # results.json of each run -> so_lieu_tat_ca.csv
python solieu_moi.py                # -> so_moi.json, every statistic in the paper
python ve_hinh.py                   # -> Figures 2 to 5
python ve_case.py                   # -> Figures 6 and 7
```

`case_study_ibuprofen.csv` and `calibration_theo_muc.csv` are included so that the
last step runs without the full prediction archive. To rebuild them from the
predictions instead:

```bash
python case_study.py --sach runs/hstrans_<stamp> --rori runs_leaky/hstrans_LEAKY_<stamp> --thuoc ibuprofen
```

Figure 1 is an architecture diagram drawn by hand and is not generated from data.

## Reproducing the reported numbers

```bash
bash scripts/setup_upstream.sh
cd src

# baseline and CATrans, seed 1
python run_hstrans.py --seed 1 --folds 5 --eval-dropout off --out runs/hstrans_s1
python run_catrans.py --seed 1 --folds 5 --eval-dropout off --out runs/catrans_s1

# seed 2
python chay_seed2.py

# pool the seeds and run the tests
python gop_seed.py

# the three readings of the ranking metric
python calibrate_overlap.py
```

Both models must be run under the same protocol or the comparison is void.
`gop_seed.py` checks this: it compares the recorded protocol of every run folder and
verifies the SHA-256 of the per-fold substructure files, and it refuses to pool runs
that disagree.

Do not run the two models concurrently against a shared substructure cache, and never
combine `--resume` with `--clean` (`--clean` deletes the output directory).

## The two cross-attention implementations

`run_catrans.py` offers `--cross-impl clean` (default) and `--cross-impl native`.
They are not equivalent, and the difference is documented in the module docstring.

`clean` uses `nn.MultiheadAttention` and implements equations (6) and (7) of the paper
directly: the drug branch receives `CrossAttn(E_d, E_s)` and the side-effect branch
receives `CrossAttn(E_s, E_d)`, each direction masked by the padding of the sequence it
attends to.

`native` reuses the `fusion=True` path already present in the upstream `Encoder.py`. In
that path the two context tensors are concatenated in the opposite order to the residual
inputs, so each branch receives the other branch's cross-attention output, and both
directions are masked with the drug mask. Both sequences have length 50, so this raises
no error.

**Every number reported in the paper was produced with `--cross-impl clean`.** The run
records carry `cross_impl=clean`.

## Environment

Every reported run was performed on one NVIDIA GeForce RTX 3060 (12 GB, compute
capability 8.6) under Windows 10, with Python 3.11.15 and PyTorch 2.5.1 built against
CUDA 12.1 and cuDNN 9.1.0. `requirements.txt` pins the same versions of the remaining
libraries: NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3, scikit-learn 1.6.1, RDKit 2026.03.3,
networkx 3.6.1, subword-nmt 0.3.8 and Matplotlib 3.11.0.

```bash
pip install -r requirements.txt
```

A CPU-only machine can run the analysis scripts on the archived predictions, but not the
training runs in reasonable time.

## Data and predictions

`predictions/` holds one folder per run, named as the run was named when it was
produced. Each contains the per-pair predictions for every fold
(`*_fold{k}_{labels,preds,drug_ids,se_ids}.npy`), the per-fold metrics
(`*_fold{k}.json`), and the recorded protocol of the run (`results.json`,
`protocol.json`). The two CATrans runs that use the inherited fusion path also carry
the per-fold substructure index and mask files (`SE_sub_index_50_{k}.npy`,
`SE_sub_mask_50_{k}.npy`); both models consume the same files, and the pipeline
refuses to pool runs whose SHA-256 digests disagree.

Ten runs are released: HSTrans and CATrans under the leakage-free protocol at two
seeds, the inherited-fusion CATrans at two seeds, HSTrans under the released
selection procedure at two seeds, and the two early-stopping runs of Section 3.2.

`PREDICTION.md` in this repository records the hypothesis and the decision thresholds for
the leakage experiment. It was written before the leakage run completed and is published
here unchanged. This repository was created after that run, so the commit dates do not
establish when the file was written, and the paper does not claim that they do.

## Citation

Ho T.-T., et al. *CATrans: symmetric cross-attention and leakage-free evaluation of
substructure-aware Transformers for drug side-effect frequency prediction.* Under review.
Volume and page number will be added on acceptance.
