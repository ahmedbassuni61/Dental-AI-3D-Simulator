#!/usr/bin/env python3
"""
Bridge Kaggle Secrets into local environment and isolated conda/micromamba environments.
Exports HF_TOKEN, WANDB_API_KEY, and GITHUB_KEY to /kaggle/working/secrets.env
and logs in to huggingface_hub and wandb.
"""

import os
from pathlib import Path


def bridge():
    secrets = {}
    try:
        from kaggle_secrets import UserSecretsClient
        usc = UserSecretsClient()
        for key in ["Hugging_face", "HUGGINGFACE_HUB_TOKEN", "HF_TOKEN", "WANDB_API_KEY", "wandb_api", "Github_key"]:
            try:
                v = usc.get_secret(key)
                if v:
                    secrets[key] = v
            except Exception:
                pass
    except Exception as e:
        print(f"[!] kaggle_secrets notice: {e}")

    # Fallback to os.environ
    for env_k in ["HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "WANDB_API_KEY", "Github_key"]:
        if env_k not in secrets and os.environ.get(env_k):
            secrets[env_k] = os.environ[env_k]

    hf_token = secrets.get("Hugging_face") or secrets.get("HUGGINGFACE_HUB_TOKEN") or secrets.get("HF_TOKEN")
    wandb_key = secrets.get("WANDB_API_KEY") or secrets.get("wandb_api")
    github_key = secrets.get("Github_key")

    # 1. Write /kaggle/working/secrets.env
    env_file = Path("/kaggle/working/secrets.env")
    lines = []
    if hf_token:
        lines.append(f'export HF_TOKEN="{hf_token}"')
        lines.append(f'export HUGGINGFACE_HUB_TOKEN="{hf_token}"')
        lines.append(f'export HUGGING_FACE="{hf_token}"')
    if wandb_key:
        lines.append(f'export WANDB_API_KEY="{wandb_key}"')
    if github_key:
        lines.append(f'export Github_key="{github_key}"')

    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✅ Credentials written to {env_file}")

    # Also set in current process environment
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
    if wandb_key:
        os.environ["WANDB_API_KEY"] = wandb_key

    # 2. Authenticate inside isolated python environments
    env_pythons = [
        "/opt/conda/envs/dinodental/bin/python",
        "/opt/conda/bin/python",
    ]
    for env_py in env_pythons:
        if os.path.exists(env_py):
            if hf_token:
                try:
                    os.system(f"{env_py} -c \"from huggingface_hub import login; login('{hf_token}', add_to_git_credential=True)\"")
                    print(f"✅ Hugging Face authenticated for {env_py}")
                except Exception as e:
                    print(f"[!] HF login notice for {env_py}: {e}")
            if wandb_key:
                try:
                    os.system(f"{env_py} -c \"import wandb; wandb.login(key='{wandb_key}')\"")
                    print(f"✅ Weights & Biases authenticated for {env_py}")
                except Exception as e:
                    print(f"[!] W&B login notice for {env_py}: {e}")


if __name__ == "__main__":
    bridge()
