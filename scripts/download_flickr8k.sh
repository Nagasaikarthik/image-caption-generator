#!/usr/bin/env bash
# Download Flickr8k dataset.
#
# The original Flickr8k links from the University of Illinois are no longer
# active. The community-maintained mirror on Kaggle is the most reliable
# source. This script supports two modes:
#   1. Kaggle CLI (recommended) — set KAGGLE_USERNAME and KAGGLE_KEY env vars.
#   2. Manual — download from the URLs printed and place into data/Flickr8k/.

set -euo pipefail

DATA_DIR="${DATA_DIR:-data/Flickr8k}"

mkdir -p "$DATA_DIR"

if command -v kaggle >/dev/null 2>&1; then
    echo "Downloading Flickr8k via Kaggle CLI..."
    kaggle datasets download -d adityajn105/flickr8k -p "$DATA_DIR" --unzip
    echo "Done. Files in $DATA_DIR:"
    ls -la "$DATA_DIR"
else
    cat <<'EOF'
Kaggle CLI not found. Install with:
    pip install kaggle

Then place your kaggle.json in ~/.kaggle/ and re-run this script.

Alternatively, download manually from:
    https://www.kaggle.com/datasets/adityajn105/flickr8k

After unzipping, your data/Flickr8k/ should contain:
    Images/         (8091 .jpg files)
    captions.txt    (CSV with header: image,caption)
EOF
    exit 1
fi
