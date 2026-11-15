#!/usr/bin/env python3
"""
Upload trained checkpoints and logs to Hugging Face Hub:
Repo: https://huggingface.co/ahmedbassuni61/DinoDental

Reads Hugging Face API token from:
1. Kaggle Secrets: user_secrets.get_secret("Hugging_face")
2. Environment variables: HF_TOKEN, HUGGING_FACE, Hugging_face
3. CLI argument: --token <token>
"""

import argparse
import os
import sys
from pathlib import Path


def get_hf_token(secret_name="Hugging_face", token_arg=None):
    if token_arg:
        return token_arg

    # 1. Try Kaggle Secrets
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        token = user_secrets.get_secret(secret_name)
        if token:
            print(f"[HF] Retrieved token from Kaggle Secret '{secret_name}'.")
            return token
    except Exception:
        pass

    # 2. Try Environment Variables
    for env_var in [secret_name, "HF_TOKEN", "HUGGING_FACE", "HUGGING_FACE_HUB_TOKEN"]:
        val = os.environ.get(env_var)
        if val:
            print(f"[HF] Retrieved token from environment variable '{env_var}'.")
            return val

    return None


def upload_to_hf(
    file_or_dir,
    repo_id="ahmedbassuni61/DinoDental",
    token=None,
    path_in_repo=None,
    secret_name="Hugging_face",
):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[Error] huggingface_hub is not installed. Run: pip install huggingface_hub")
        return False

    auth_token = get_hf_token(secret_name=secret_name, token_arg=token)
    if not auth_token:
        print(f"[Error] Could not find Hugging Face token.")
        print(f"Please ensure Kaggle Secret '{secret_name}' is set in Notebook Settings -> Secrets,")
        print("or pass --token <your_hf_token>.")
        return False

    api = HfApi(token=auth_token)

    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    except Exception as e:
        print(f"[Warning] Could not verify/create repo: {e}")

    target_path = Path(file_or_dir)
    if not target_path.exists():
        print(f"[Error] Path does not exist: {file_or_dir}")
        return False

    if target_path.is_file():
        dest = path_in_repo or target_path.name
        print(f"[HF] Uploading {target_path} -> {repo_id}/{dest} ...")
        api.upload_file(
            path_or_fileobj=str(target_path),
            path_in_repo=dest,
            repo_id=repo_id,
            repo_type="model",
        )
        print(f"[HF] Upload complete! Available at: https://huggingface.co/{repo_id}/blob/main/{dest}")
        return True

    elif target_path.is_dir():
        print(f"[HF] Uploading folder {target_path} to {repo_id} ...")
        dest_folder = path_in_repo or target_path.name
        # Find all checkpoints and configs
        uploaded = 0
        for f in target_path.glob("**/*"):
            if f.is_file() and (f.suffix in ['.pth', '.py', '.json', '.log'] or f.name.startswith('best_')):
                rel_path = f.relative_to(target_path)
                remote_dest = f"{dest_folder}/{rel_path}".replace("\\", "/")
                print(f"[HF] Uploading {f.name} -> {repo_id}/{remote_dest} ...")
                api.upload_file(
                    path_or_fileobj=str(f),
                    path_in_repo=remote_dest,
                    repo_id=repo_id,
                    repo_type="model",
                )
                uploaded += 1
        print(f"[HF] Uploaded {uploaded} files from {target_path} to https://huggingface.co/{repo_id}")
        return True


def main():
    parser = argparse.ArgumentParser(description="Upload checkpoint to Hugging Face Hub")
    parser.add_argument("path", nargs="?", default="/kaggle/working/work_dirs/alphadent_det_vits_lora",
                        help="File or directory to upload")
    parser.add_argument("--repo-id", default="ahmedbassuni61/DinoDental",
                        help="Hugging Face repo ID (default: ahmedbassuni61/DinoDental)")
    parser.add_argument("--token", default=None, help="Hugging Face API token")
    parser.add_argument("--secret-name", default="Hugging_face", help="Kaggle secret name (default: Hugging_face)")
    parser.add_argument("--path-in-repo", default=None, help="Destination path in repository")
    args = parser.parse_args()

    upload_to_hf(
        file_or_dir=args.path,
        repo_id=args.repo_id,
        token=args.token,
        path_in_repo=args.path_in_repo,
        secret_name=args.secret_name,
    )


if __name__ == "__main__":
    main()
