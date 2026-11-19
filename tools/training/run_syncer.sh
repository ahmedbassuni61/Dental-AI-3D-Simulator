#!/bin/bash
# ==============================================================================
# DinoDental Real-Time Telemetry Background Runner
# Launches sync_wandb.py with environment resolution and secret loading.
# ==============================================================================

set -eo pipefail

# 1. Source user secrets if available
if [ -f "$HOME/.secrets.env" ]; then
    # shellcheck source=/dev/null
    source "$HOME/.secrets.env"
fi

# 2. Defaults for CoreWeave Forge W&B telemetry
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
export WANDB_PROJECT="${WANDB_PROJECT:-DinoDental}"

# 3. Resolve Python interpreter
PYTHON_BIN="python3"
if [ -f "$HOME/envs/dinodental/bin/python" ]; then
    PYTHON_BIN="$HOME/envs/dinodental/bin/python"
elif [ -n "$CONDA_PREFIX" ] && [ -f "$CONDA_PREFIX/bin/python" ]; then
    PYTHON_BIN="$CONDA_PREFIX/bin/python"
elif command -v python &> /dev/null; then
    PYTHON_BIN="$(command -v python)"
fi

# 4. Resolve repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$PYTHONPATH"

echo "=============================================================================="
echo " Starting DinoDental W&B Live Syncer"
echo " Python:     $PYTHON_BIN"
echo " Repo Root:  $REPO_ROOT"
echo " Host:       $WANDB_BASE_URL"
echo " Project:    $WANDB_PROJECT"
echo "=============================================================================="

exec "$PYTHON_BIN" -u "$SCRIPT_DIR/sync_wandb.py" "$@"
