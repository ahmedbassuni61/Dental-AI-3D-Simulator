#!/bin/bash
set -e

if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi

export PATH="/nfs/slurm/alexgp008/envs/dinodental/bin:$PATH"

echo "[*] Current W&B user / status:"
wandb status || true

RUN_DIR="/nfs/slurm/alexgp008/DinoDental/wandb/run-20261120_203432-mwloy6c3"
if [ -d "$RUN_DIR" ]; then
    echo "[*] Syncing W&B run from $RUN_DIR..."
    wandb sync "$RUN_DIR"
    echo "[+] Run $RUN_DIR synced successfully!"
else
    echo "[!] Run dir not found: $RUN_DIR"
fi

echo "[*] Syncing any remaining unsynced runs in wandb directory..."
wandb sync --sync-all /nfs/slurm/alexgp008/DinoDental/wandb || true
echo "[+] All W&B synchronization complete!"
