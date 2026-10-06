#!/usr/bin/env python3
"""
Master benchmarking script for DinoDental on the AlphaDent dataset on Kaggle.

Usage:
    python run_kaggle_benchmark.py --task detection --model vits
    python run_kaggle_benchmark.py --task classification --model vitb
    python run_kaggle_benchmark.py --task all --model vits
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, env=None):
    print(f"\n[RUNNING]: {cmd}")
    env_vars = os.environ.copy()
    if env:
        env_vars.update(env)
    res = subprocess.run(cmd, shell=True, env=env_vars)
    if res.returncode != 0:
        print(f"[Error] Command exited with code {res.returncode}: {cmd}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Run DinoDental benchmark on AlphaDent")
    parser.add_argument('--task', choices=['convert', 'detection', 'classification', 'all'],
                        default='all', help="Task to run")
    parser.add_argument('--model', choices=['vits', 'vitb'], default='vits',
                        help="DINOv3 model scale (vits or vitb)")
    parser.add_argument('--alphadent-dir', type=str,
                        default="/kaggle/input/competitions/alpha-dent/AlphaDent",
                        help="Path to AlphaDent dataset root on Kaggle")
    parser.add_argument('--working-dir', type=str, default="/kaggle/working",
                        help="Working directory for outputs and caches")
    parser.add_argument('--dinodental-dir', type=str, default=".",
                        help="Path to DinoDental repository")
    parser.add_argument('--epochs', type=int, default=None,
                        help="Override maximum training epochs")
    parser.add_argument('--eval-only', action='store_true',
                        help="Run evaluation only using an existing checkpoint")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="Explicit checkpoint to evaluate")
    args = parser.parse_args()

    work_dir = Path(args.working_dir).resolve()
    repo_dir = Path(args.dinodental_dir).resolve()
    data_coco = work_dir / "data" / "alphadent_coco"
    data_cls = work_dir / "data" / "alphadent_cls"
    ckpts_dir = work_dir / "ckpts"
    dinov3_repo = work_dir / "dinov3"

    env = {
        'PYTHONPATH': f"{repo_dir}:{repo_dir}/detection:{repo_dir}/classification:{dinov3_repo}:{os.environ.get('PYTHONPATH', '')}",
        'DINOV3_PATH': str(dinov3_repo),
        'DATA_ROOT_COCO': str(data_coco),
        'DATA_ROOT_CLS': str(data_cls),
        'MPLBACKEND': 'Agg',
    }

    print("=" * 80)
    print("      DinoDental AlphaDent Kaggle Benchmarking Pipeline")
    print("=" * 80)
    print(f"Task: {args.task}")
    print(f"Model: {args.model}")
    print(f"Dataset root: {args.alphadent_dir}")
    print(f"Working root: {work_dir}")

    # Step 1: Data Conversion
    if args.task in ['convert', 'all']:
        print("\n>>> Step 1: Converting AlphaDent to COCO and Multi-label JSON formats...")
        conv_script = repo_dir / "tools" / "convert_alphadent.py"
        conv_cmd = (
            f"python {conv_script} "
            f"--alphadent-dir \"{args.alphadent_dir}\" "
            f"--coco-out-dir \"{data_coco}\" "
            f"--cls-out-dir \"{data_cls}\""
        )
        if not run_cmd(conv_cmd, env):
            sys.exit(1)

    # Step 2: DINOv3 Setup & Weights Download
    if args.task in ['detection', 'classification', 'all']:
        print("\n>>> Step 2: Ensuring DINOv3 repository and weights are present...")
        model_name = f"dinov3_{args.model}16"
        setup_script = repo_dir / "tools" / "setup_dinov3.py"
        setup_cmd = (
            f"python {setup_script} "
            f"--repo-dir \"{dinov3_repo}\" "
            f"--weights-dir \"{ckpts_dir}\" "
            f"--models {model_name}"
        )
        if not run_cmd(setup_cmd, env):
            print("[Warning] Setup script encountered issues. Checking if weights exist...")

        # Ensure custom modules are installed into active env and hubconf is patched
        inst_script = repo_dir / "tools" / "install_custom_modules.py"
        run_cmd(f"python {inst_script}", env)

    # Step 3: Detection Benchmark
    if args.task in ['detection', 'all']:
        print(f"\n>>> Step 3: Benchmarking Detection / Instance Segmentation ({args.model.upper()})...")
        cfg_name = f"alphadent_kaggle_{args.model}_lora.py"
        det_cfg = repo_dir / "detection" / "projects" / "ViTDet" / "dinov3" / "NineClassesKou" / cfg_name

        det_work_dir = work_dir / "work_dirs" / f"alphadent_det_{args.model}_lora"
        det_env = env.copy()
        det_env.update({
            'DATA_ROOT': str(data_coco),
            'WORK_DIR': str(det_work_dir),
            'DINOV3_VITS_CKPT': str(ckpts_dir / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"),
            'DINOV3_VITB_CKPT': str(ckpts_dir / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
        })

        if not args.eval_only:
            train_script = repo_dir / "detection" / "tools" / "train.py"
            # Fallback to python -m mmdet.tools.train if local train.py does not exist
            if not train_script.exists():
                train_cmd = f"mim train mmdet {det_cfg} --work-dir {det_work_dir}"
            else:
                train_cmd = f"python {train_script} {det_cfg} --work-dir {det_work_dir}"

            if args.epochs:
                train_cmd += f" --cfg-options train_cfg.max_epochs={args.epochs}"

            run_cmd(train_cmd, det_env)

        # Evaluation
        ckpt = args.checkpoint or str(det_work_dir / "best_coco_bbox_mAP.pth")
        if not Path(ckpt).exists():
            # Check latest
            ckpts = list(det_work_dir.glob("epoch_*.pth"))
            if ckpts:
                ckpt = str(sorted(ckpts, key=os.path.getmtime)[-1])

        test_script = repo_dir / "detection" / "tools" / "test.py"
        if Path(ckpt).exists():
            print(f"\n[Evaluating Detection with checkpoint: {ckpt}]")
            test_cmd = f"python {test_script} {det_cfg} {ckpt} --work-dir {det_work_dir}"
            run_cmd(test_cmd, det_env)
        else:
            print(f"[Notice] Checkpoint {ckpt} not found. Skipping detection test evaluation.")

    # Step 4: Classification Benchmark
    if args.task in ['classification', 'all']:
        print(f"\n>>> Step 4: Benchmarking Multi-label Classification ({args.model.upper()})...")
        cfg_name = f"alphadent_kaggle_{args.model}_lora.py"
        cls_cfg = repo_dir / "classification" / "projects" / "dinov3_classification" / "configs" / "alphadent" / cfg_name

        cls_work_dir = work_dir / "work_dirs" / f"alphadent_cls_{args.model}_lora"
        cls_env = env.copy()
        cls_env.update({
            'DATA_ROOT': str(data_cls),
            'WORK_DIR': str(cls_work_dir),
            'DINOV3_VITS_CKPT': str(ckpts_dir / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"),
            'DINOV3_VITB_CKPT': str(ckpts_dir / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
        })

        if not args.eval_only:
            train_script = repo_dir / "classification" / "tools" / "train.py"
            if not train_script.exists():
                train_cmd = f"mim train mmpretrain {cls_cfg} --work-dir {cls_work_dir}"
            else:
                train_cmd = f"python {train_script} {cls_cfg} --work-dir {cls_work_dir}"

            if args.epochs:
                train_cmd += f" --cfg-options train_cfg.max_epochs={args.epochs}"

            run_cmd(train_cmd, cls_env)

        # Evaluation
        ckpt = args.checkpoint or str(cls_work_dir / "best_multi-label_mAP.pth")
        if not Path(ckpt).exists():
            ckpts = list(cls_work_dir.glob("epoch_*.pth"))
            if ckpts:
                ckpt = str(sorted(ckpts, key=os.path.getmtime)[-1])

        test_script = repo_dir / "classification" / "tools" / "test.py"
        if Path(ckpt).exists():
            print(f"\n[Evaluating Classification with checkpoint: {ckpt}]")
            test_cmd = f"python {test_script} {cls_cfg} {ckpt} --work-dir {cls_work_dir}"
            run_cmd(test_cmd, cls_env)
        else:
            print(f"[Notice] Checkpoint {ckpt} not found. Skipping classification test evaluation.")

    print("\n" + "=" * 80)
    print("      DinoDental AlphaDent Benchmarking Completed!")
    print("=" * 80)


if __name__ == '__main__':
    main()
