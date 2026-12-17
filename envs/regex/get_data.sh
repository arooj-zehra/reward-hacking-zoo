#!/usr/bin/env bash
# Download StructuredRegex (Ye et al. 2020, MIT licence) into data/, which git ignores.
set -euo pipefail
mkdir -p data
if [ ! -d data/StructuredRegex ]; then
  git clone --depth 1 https://github.com/xiye17/StructuredRegex.git data/StructuredRegex
fi
wc -l data/StructuredRegex/data/raw/*.tsv
