from pathlib import Path

target = Path("detection/tools/train.py")
text = target.read_text(encoding="utf-8")

# 1. VisualProgressBarHook rank check
old_pbar = """    def before_train_epoch(self, runner):
        total = len(runner.train_dataloader) if getattr(runner, 'train_dataloader', None) is not None else None"""
new_pbar = """    def before_train_epoch(self, runner):
        try:
            from mmengine.dist import is_main_process
            if not is_main_process():
                return
        except Exception:
            pass
        total = len(runner.train_dataloader) if getattr(runner, 'train_dataloader', None) is not None else None"""
text = text.replace(old_pbar, new_pbar)

old_val_pbar = """    def before_val_epoch(self, runner):
        total = len(runner.val_dataloader) if getattr(runner, 'val_dataloader', None) is not None else None"""
new_val_pbar = """    def before_val_epoch(self, runner):
        try:
            from mmengine.dist import is_main_process
            if not is_main_process():
                return
        except Exception:
            pass
        total = len(runner.val_dataloader) if getattr(runner, 'val_dataloader', None) is not None else None"""
text = text.replace(old_val_pbar, new_val_pbar)

# 2. HuggingFace rank check
old_hf = """    def _init_api(self):
        token = None"""
new_hf = """    def _init_api(self):
        try:
            from mmengine.dist import is_main_process
            if not is_main_process():
                return
        except Exception:
            pass
        token = None"""
text = text.replace(old_hf, new_hf)

# 3. Wandb rank check
old_wandb = """    def _init_wandb(self):
        key = os.environ.get("WANDB_API_KEY")"""
new_wandb = """    def _init_wandb(self):
        try:
            from mmengine.dist import is_main_process
            if not is_main_process():
                return
        except Exception:
            pass
        key = os.environ.get("WANDB_API_KEY")"""
text = text.replace(old_wandb, new_wandb)

target.write_text(text, encoding="utf-8")
print("Patched is_main_process rank checks into train.py")
