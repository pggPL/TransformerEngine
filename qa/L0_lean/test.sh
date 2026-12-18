#!/usr/bin/env bash
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

set -euo pipefail

root=${TE_PATH:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$root/tests/lean"
export ELAN_TOOLCHAIN="$(cat lean-toolchain)"
if [[ -z "${LEAN_PATH:-}" && ${1:-} != --memory ]]; then
    LEAN_PATH=$(lake env printenv LEAN_PATH)
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work${LEAN_PATH:+:$LEAN_PATH}"
export PYTHONDONTWRITEBYTECODE=1
cp ./*.lean "$work/"
src=$PWD
cd "$work"
if [[ ${1:-} == --layers || ${1:-} == --memory || ${1:-} == --correctness ]]; then
    if [[ $1 == --layers ]]; then
        shift
    fi
    lean --version
    python3 "$src/layer_suites.py" "$@"
    exit 0
fi
python3 "$src/layouts.py"
python3 "$src/extract.py"
python3 "$src/admission.py"
python3 "$src/values.py"
python3 "$src/metadata.py"
lean --version
for module in Decisions Metadata ExtractedMeta Compile Policy LinearMath Queue Operator Runs \
    Gradient Values ExtractedValues ValueProofs Parallel LinearConfig \
    ExtractedAdmission Admission CheckedBlocks \
    ExtractedParallel ParallelProofs ConfigProofs \
    Minibatch Rounding Complete Contracts ContractProofs; do
    if [[ "$module" == CheckedBlocks ]]; then
        lean -DwarningAsError=true --run ExportConfig.lean > configs.txt
        python3 "$src/constructor.py"
        python3 "$src/profiles.py"
    fi
    lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
    if grep -Eq 'sorryAx|ofReduceBool|ofReduceNat' "$module.log"; then
        exit 1
    fi
done
python3 "$src/layer_suites.py"
python3 "$src/layer_suites.py" --memory
python3 "$src/layer_suites.py" --correctness
