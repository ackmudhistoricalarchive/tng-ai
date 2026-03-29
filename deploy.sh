#!/bin/bash
set -euo pipefail
TARGET="deploy@10.1.0.248"
SSH="ssh -o StrictHostKeyChecking=no"
rsync -a --delete --no-group --omit-dir-times --exclude='.venv' --exclude='__pycache__' --exclude='.git' --exclude='.env' \
    -e "$SSH" ./ "$TARGET":/opt/tng-ai/
$SSH "$TARGET" "/opt/tng-ai/.venv/bin/pip install -r /opt/tng-ai/requirements.txt -q"
$SSH "$TARGET" "sudo systemctl restart tng-ai"
echo "Deployed to tng-ai"
