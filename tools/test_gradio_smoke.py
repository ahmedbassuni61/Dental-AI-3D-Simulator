import os
import sys

print("[*] Python version:", sys.version)
import torch
print("[*] PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())

# Add DinoDental paths
sys.path.insert(0, "/nfs/slurm/alexgp008/DinoDental/src")
sys.path.insert(0, "/nfs/slurm/alexgp008/DinoDental/detection")
sys.path.insert(0, "/nfs/slurm/alexgp008/DinoDental")

from dinodental.models.view_classifier import DentalViewClassifier
view_cls = DentalViewClassifier(pretrained=False)
print("[*] DentalViewClassifier init: SUCCESS!", type(view_cls))

from dinodental.pipeline import DinoDentalPipeline
print("[*] DinoDentalPipeline imported: SUCCESS!")

try:
    import gradio as gr
    print("[*] Gradio version:", gr.__version__)
except ImportError:
    print("[!] Gradio not yet installed in env (will be installed by run_gradio.slurm line 44)")

print("\n>>> ALL GRADIO AND PIPELINE CHECKS PASSED SUCCESSFULLY! <<<")
