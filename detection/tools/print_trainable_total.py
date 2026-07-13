import argparse

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.utils import import_modules_from_strings

from mmdet.registry import MODELS


def human(n: int) -> str:
    return f"{n:,}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="path to config .py")
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)

    # import custom modules (projects/*) if any
    if "custom_imports" in cfg:
        import_modules_from_strings(**cfg["custom_imports"])

    # init default scope
    init_default_scope(cfg.get("default_scope", "mmdet"))

    # build model
    model = MODELS.build(cfg.model)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Total params     : {human(total)}")
    print(f"Trainable params : {human(trainable)}  ({trainable / total * 100:.2f}%)")
    print("=" * 80)


if __name__ == "__main__":
    main()
