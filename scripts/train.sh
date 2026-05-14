#!/usr/bin/env bash
# Train an image captioning model.
#
# Usage:
#   ./scripts/train.sh                        # uses cnn_lstm by default
#   ./scripts/train.sh cnn_transformer        # train transformer instead
#   ./scripts/train.sh cnn_lstm configs/my.yaml

set -euo pipefail

MODEL="${1:-cnn_lstm}"
CONFIG="${2:-configs/config.yaml}"

echo "Training architecture=$MODEL with config=$CONFIG"
exec python -m src.training.train --config "$CONFIG" --model "$MODEL"
