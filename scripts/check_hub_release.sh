#!/bin/sh
# Fresh-environment entry point for check_hub_release.py (see its docstring).
set -e
echo "installing PyTorch and transformers (a few minutes)..."
pip install -q --root-user-action=ignore --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
pip install -q --root-user-action=ignore --disable-pip-version-check transformers
python /repo/scripts/check_hub_release.py "$@"
