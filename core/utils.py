import gc
import random

import numpy as np
import pandas as pd
import torch
from torch import nn


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def init_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()
    torch.mps.empty_cache()


def divide_data(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    X = data.drop(columns=[target])
    y = data[target]
    return X, y


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())