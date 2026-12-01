"""Check that PyTorch, torchvision, and LibAUC are installed and show the
LibAUC API we plan to use (AUCMLoss, PESG, DualSampler)."""
import inspect

import torch
import torchvision

print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("CUDA build:", torch.version.cuda, "| GPU visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

import libauc
print("libauc", getattr(libauc, "__version__", "unknown"))

from libauc.losses import AUCMLoss
from libauc.optimizers import PESG
from libauc.sampler import DualSampler

for obj in (AUCMLoss, PESG, DualSampler):
    print(f"\n{obj.__name__}{inspect.signature(obj.__init__)}")

print("\nAll imports OK")
