#!/usr/bin/env bash
# Fetch the upstream HSTrans implementation and benchmark data.
#
# We do not redistribute the upstream code or data in this repository: the
# upstream repository carries no licence file, so we pin the commit instead and
# copy the files we depend on into src/ at setup time.
#
# Upstream: Xu et al., HSTrans (Neural Networks 181:106779, 2025)
#           https://github.com/Dtdtxuky/HSTrans
set -euo pipefail

COMMIT=9a1ff76253c2017481b3bfbd97bf8bae8bddb6da   # branch master, verified 2026-11-21
TMP=$(mktemp -d)

git clone https://github.com/Dtdtxuky/HSTrans "$TMP/HSTrans"
git -C "$TMP/HSTrans" checkout -q "$COMMIT"

SRCDIR="$TMP/HSTrans/HSTrans"
cp "$SRCDIR/Net.py" "$SRCDIR/Encoder.py" "$SRCDIR/smiles2vector.py" src/

mkdir -p src/data
cp "$SRCDIR/data/drug_SMILES_750.csv" \
   "$SRCDIR/data/drug_side.pkl" \
   "$SRCDIR/data/subword_units_map_chembl_freq_1500.csv" \
   "$SRCDIR/data/drug_codes_chembl_freq_1500.txt" \
   src/data/

rm -rf "$TMP"
echo "Upstream files placed in src/ and src/data/ at commit $COMMIT"
