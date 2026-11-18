"""Synchronize YOLO26-Master MoE files to MOHESR HPC and submit Slurm jobs."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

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


def run_remote_cmd(cmd: str, timeout: int = 60) -> subprocess.CompletedProcess:
    full_cmd = [SEXEC] + COMMON_ARGS + [f"-cmd={cmd}"]
    return subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )


def sync_files():
    print("=" * 65)
    print("🚀 1. Preparing remote directories on MOHESR HPC...")
    print("=" * 65)

    mkdir_cmd = f"mkdir -p {REMOTE_REPO}/src/dinodental/models/moe {REMOTE_REPO}/configs/yolo_views {REMOTE_REPO}/tools/training {REMOTE_REPO}/scripts/hpc {REMOTE_REPO}/logs {REMOTE_REPO}/runs/train_moe {REMOTE_REPO}/weights/yolo_views"
    res_mkdir = run_remote_cmd(mkdir_cmd)
    if res_mkdir.returncode != 0:
        print(f"Warning on mkdir: {res_mkdir.stderr}")
    else:
        print("✓ Remote directories created/verified.")

    print("\n" + "=" * 65)
    print("📦 2. Uploading MoE code, configs, and Slurm scripts via SFTP...")
    print("=" * 65)

    files_to_sync = [
        (REPO_ROOT / "src/dinodental/models/moe/__init__.py", f"{REMOTE_REPO}/src/dinodental/models/moe/__init__.py"),
        (REPO_ROOT / "src/dinodental/models/moe/routers.py", f"{REMOTE_REPO}/src/dinodental/models/moe/routers.py"),
        (REPO_ROOT / "src/dinodental/models/moe/experts.py", f"{REMOTE_REPO}/src/dinodental/models/moe/experts.py"),
        (REPO_ROOT / "src/dinodental/models/moe/modules.py", f"{REMOTE_REPO}/src/dinodental/models/moe/modules.py"),
        (REPO_ROOT / "src/dinodental/models/moe/loss.py", f"{REMOTE_REPO}/src/dinodental/models/moe/loss.py"),
        (REPO_ROOT / "src/dinodental/models/moe/molora.py", f"{REMOTE_REPO}/src/dinodental/models/moe/molora.py"),
        (REPO_ROOT / "configs/yolo_views/yolo26m_master_moe.yaml", f"{REMOTE_REPO}/configs/yolo_views/yolo26m_master_moe.yaml"),
        (REPO_ROOT / "tools/training/convert_yolo26_to_master.py", f"{REMOTE_REPO}/tools/training/convert_yolo26_to_master.py"),
        (REPO_ROOT / "tools/training/train_yolo26_master.py", f"{REMOTE_REPO}/tools/training/train_yolo26_master.py"),
        (REPO_ROOT / "scripts/hpc/train_yolo26_master_optA.slurm", f"{REMOTE_REPO}/scripts/hpc/train_yolo26_master_optA.slurm"),
        (REPO_ROOT / "scripts/hpc/train_yolo26_master_optB.slurm", f"{REMOTE_REPO}/scripts/hpc/train_yolo26_master_optB.slurm"),
    ]

    sftp_script_lines = []
    for local_f, remote_f in files_to_sync:
        if local_f.exists():
            sftp_script_lines.append(f"put -o {str(local_f).replace('/', chr(92))} {remote_f}")
        else:
            print(f"Warning: Local file not found: {local_f}")

    sftp_script_lines.append("exit\n")

    cmd_file = REPO_ROOT / "tools/sftp_up_moe.txt"
    cmd_file.write_text("\n".join(sftp_script_lines), encoding="utf-8")

    sftp_full_cmd = [SFTPC] + COMMON_ARGS + [f"-cmdFile={str(cmd_file)}"]
    res_sftp = subprocess.run(
        sftp_full_cmd,
        capture_output=True,
        text=True,
        timeout=180,
        encoding="utf-8",
        errors="replace",
    )

    print(res_sftp.stdout)
    if res_sftp.returncode != 0:
        print(f"SFTP Error:\n{res_sftp.stderr}")
        sys.exit(res_sftp.returncode)

    print("✓ All MoE files synchronized successfully!")

    print("\n" + "=" * 65)
    print("🔧 3. Setting permissions on HPC...")
    print("=" * 65)
    chmod_cmd = f"chmod +x {REMOTE_REPO}/scripts/hpc/*.slurm {REMOTE_REPO}/tools/training/*.py"
    run_remote_cmd(chmod_cmd)
    print("✓ Permissions set.")


def submit_slurm():
    print("\n" + "=" * 65)
    print("🚀 4. Submitting Option A and Option B to Slurm...")
    print("=" * 65)

    cmd = f"cd {REMOTE_REPO} && sbatch scripts/hpc/train_yolo26_master_optA.slurm && sbatch scripts/hpc/train_yolo26_master_optB.slurm && squeue -u alexgp008"
    res = run_remote_cmd(cmd, timeout=30)
    print("Remote execution output:")
    print(res.stdout)
    if res.stderr:
        print("Remote stderr:")
        print(res.stderr)


if __name__ == "__main__":
    sync_files()
    submit_slurm()
