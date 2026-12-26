"""Choose where the network runs: on the GPU, or on the CPU when there is no usable GPU.

DEVICE=auto (default) uses the GPU if this PyTorch build supports it, DEVICE=cpu always uses the
CPU, DEVICE=gpu stops if there is no supported GPU.
"""
import os
import sys

import torch

# compute capability 5.x (Maxwell) to 8.x (RTX 30 and 40): the kernels in torch 1.8.1+cu111
SUPPORTED = (5, 6, 7, 8)


def use_cpu():
    """Let the unchanged files run without a GPU: .cuda() leaves the data where they are."""
    load = torch.load
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self
    torch.load = lambda path, map_location=None: load(path, map_location="cpu")


def select():
    wanted = os.environ.get("DEVICE", "auto")
    if wanted not in ("auto", "cpu", "gpu"):
        sys.exit("[demo] DEVICE must be auto, cpu or gpu")
    if wanted == "cpu":
        reason = "DEVICE=cpu"
    elif not torch.cuda.is_available():
        reason = "no GPU found"
    else:
        major, minor = torch.cuda.get_device_capability(0)
        name = torch.cuda.get_device_name(0)
        if major in SUPPORTED:
            print("[demo] the network runs on the GPU: {}, torch {}".format(name, torch.__version__))
            return "gpu"
        reason = "{} (compute capability {}.{}) is not supported by torch {}".format(
            name, major, minor, torch.__version__)
    if wanted == "gpu":
        sys.exit("[demo] stopped: " + reason)
    print("[demo] the network runs on the CPU: " + reason)
    use_cpu()
    return "cpu"
