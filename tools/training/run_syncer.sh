#!/bin/bash
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export WANDB_BASE_URL="https://api.forge.coreweave.com"
export WANDB_PROJECT="DinoDental"
export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
exec "$HOME/envs/dinodental/bin/python" -u "$HOME/DinoDental/tools/training/sync_wandb.py" "$@"
