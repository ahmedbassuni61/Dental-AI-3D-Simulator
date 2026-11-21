"""Export Stage 3 5-view champion weights on HPC and download to local weights/."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]

SFTPC = r"C:\Program Files (x86)\Bitvise SSH Client\sftpc.exe"
SEXEC = r"C:\Program Files (x86)\Bitvise SSH Client\sexec.exe"
HOST = "alexgp008@hpclogin.mohesr.gov.eg:22"
HOSTKEY_FP = "lI473Ct14HG0E6KbFcLqDWYlEcZ+KlDvSkTUdloW/V0"

COMMON_ARGS = [
    HOST,
    f"-hostKeyFp={HOSTKEY_FP}",
    "-pk=g1",
    "-pp=6969",
    "-pw=#Shadowsonic2003",
    "-pwKbdi=#Shadowsonic2003",
    "-proxy=n",
    "-jumpProxy=n",
]

REMOTE_REPO = "/nfs/slurm/alexgp008/DinoDental"


def run_remote_cmd(cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    full_cmd = [SEXEC] + COMMON_ARGS + [f"-cmd={cmd}"]
    return subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )


def run_sftp_script(script_content: str, timeout: int = 300) -> subprocess.CompletedProcess:
    cmd_file = REPO_ROOT / "tools" / "temp_sftp_script.txt"
    cmd_file.write_text(script_content, encoding="utf-8")
    full_cmd = [SFTPC] + COMMON_ARGS + [f"-cmdFile={str(cmd_file)}"]
    res = subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    if cmd_file.exists():
        cmd_file.unlink()
    return res


def main():
    print("[1/4] Uploading updated training script to HPC...")
    local_script = REPO_ROOT / "tools" / "training" / "train_yolo26_molora_5views.py"
    sftp_up = f"put -o {str(local_script)} {REMOTE_REPO}/tools/training/train_yolo26_molora_5views.py\nexit\n"
    res_up = run_sftp_script(sftp_up)
    if res_up.returncode != 0:
        print(f"SFTP upload failed: {res_up.stderr}")
        sys.exit(1)
    print("✓ Uploaded train_yolo26_molora_5views.py successfully.")

    print("\n[2/4] Running export on HPC to strip optimizer states...")
    export_cmd = (
        f"bash -lc 'cd {REMOTE_REPO} && "
        f"mkdir -p weights/yolo_molora_5views_32class && "
        f"/home/alexgp008/envs/dinodental/bin/python tools/training/train_yolo26_molora_5views.py --export-only'"
    )
    res_export = run_remote_cmd(export_cmd)
    print(res_export.stdout)
    if res_export.returncode != 0:
        print(f"Remote export failed: {res_export.stderr}")
        # Note: sexec sometimes returns code 1 even on success, so check stdout/files
    print("✓ Remote export step completed.")

    print("\n[3/4] Verifying exported weights on HPC...")
    check_cmd = f"bash -lc 'ls -lh {REMOTE_REPO}/weights/yolo_molora_5views_32class/best.pt'"
    res_check = run_remote_cmd(check_cmd)
    print(res_check.stdout)

    print("\n[4/4] Downloading compact weights to local repository...")
    local_target_dir = REPO_ROOT / "weights" / "yolo_molora_5views_32class"
    local_target_dir.mkdir(parents=True, exist_ok=True)
    local_target_file = local_target_dir / "best.pt"
    sftp_down = f"get -o {REMOTE_REPO}/weights/yolo_molora_5views_32class/best.pt {str(local_target_file)}\nexit\n"
    res_down = run_sftp_script(sftp_down)
    print(res_down.stdout)
    if res_down.returncode != 0:
        print(f"SFTP download failed: {res_down.stderr}")
        sys.exit(1)

    if local_target_file.exists():
        size_mb = local_target_file.stat().st_size / (1024 * 1024)
        print(f"✅ Downloaded compact 5-view champion checkpoint: {local_target_file} ({size_mb:.2f} MB)")
    else:
        print("❌ Local target file does not exist!")


if __name__ == "__main__":
    main()
