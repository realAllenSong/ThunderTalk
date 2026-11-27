"""``audiotools.ml.BaseModel``: an ``nn.Module`` with the class lists DAC appends to.

Loading is done by the worker itself (``torch.load(weights_only=True)``), so
the upstream ``BaseModel.load``, which unpickles code, is deliberately absent."""
import torch.nn as nn


class BaseModel(nn.Module):
    INTERN: list = []
    EXTERN: list = []


class Accelerator:
    """Referenced at module level by upstream training utilities; never used for inference."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("audiotools.ml.Accelerator is not available in ThunderTalk's foley worker")
