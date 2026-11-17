#!/bin/bash
# ==============================================================================
# DinoDental: Install 3D Surface & PyTorch3D Dependencies on HPC
# Targets: MOHESR-HPC (NVIDIA A100 MIG 20GB), Python 3.11, PyTorch 2.1.2 (cu121)
# ==============================================================================
set -e

ENV_DIR="$HOME/envs/dinodental"
ENV_PIP="$ENV_DIR/bin/pip"
ENV_PYTHON="$ENV_DIR/bin/python"

if [ ! -x "$ENV_PYTHON" ]; then
    echo "ERROR: Virtual environment not found at $ENV_DIR"
    exit 1
fi

echo "===================================================================="
echo "🚀 1. Installing Auxiliary 3D Geometry Libraries"
echo "===================================================================="
$ENV_PIP install --no-cache-dir \
    fvcore \
    iopath \
    trimesh \
    open3d \
    PyMaxflow \
    scipy \
    timm \
    hydra-core \
    omegaconf \
    h5py

echo "===================================================================="
echo "📦 2. Installing Precompiled PyTorch3D Wheel (PyTorch 2.1.2 + CUDA 12.1)"
echo "===================================================================="
# Direct binary wheel avoiding C++/nvcc compiler dependencies on cluster
WHEEL_URL="https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.8%2B5043d15/pytorch3d-0.7.8%2B5043d15pt2.1.2cu121-cp311-cp311-linux_x86_64.whl"

$ENV_PIP install --no-cache-dir "$WHEEL_URL"

echo "===================================================================="
echo "🧹 3. Purging Cache to preserve home directory quota"
echo "===================================================================="
$ENV_PIP cache purge

echo "===================================================================="
echo "✅ 4. Verifying PyTorch3D and CUDA Hardware Acceleration"
echo "===================================================================="
$ENV_PYTHON -c "
import torch
import pytorch3d
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
import trimesh
import maxflow

print('=' * 60)
print('✓ 3D Environment Successfully Initialized on HPC:')
print(f'  • PyTorch:     {torch.__version__} (CUDA: {torch.version.cuda})')
print(f'  • CUDA Avail:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  • GPU Device:  {torch.cuda.get_device_name(0)}')
print(f'  • PyTorch3D:   {pytorch3d.__version__}')
print(f'  • Trimesh:     {trimesh.__version__}')
print(f'  • PyMaxflow:   {maxflow.__version__ if hasattr(maxflow, \"__version__\") else \"installed\"}')
print('=' * 60)
"
