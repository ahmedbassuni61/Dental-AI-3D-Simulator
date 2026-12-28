import torch
import torch.nn as nn

from dinodental.surface3d.teethland import PointTensor


def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Implements Dropout for model paths, used with residual connections."""

    def __init__(self, prob: float):
        super().__init__()
        self.drop_prob = float(prob)

    def forward(self, x: PointTensor) -> PointTensor:
        return x.new_tensor(features=_drop_path(x.F, self.drop_prob, self.training))
