"""Pick the compute device once, in one place.

PyTorch's ROCm build (AMD) answers through the same ``torch.cuda`` API as NVIDIA, so
the rest of the code only ever needs a ``torch.device``; `Hardware.backend` tells the
two apart where it matters, e.g. for encoders that are compiled with nvcc.
"""
import os
import warnings
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Hardware:
    device: torch.device
    backend: str  # 'cuda' (NVIDIA), 'rocm' (AMD) or 'cpu'
    name: str
    memory_gb: float  # 0 for CPU

    def __str__(self):
        memory = f", {self.memory_gb:.0f} GB" if self.memory_gb else ""
        return f"{self.name} [{self.backend}{memory}] as {self.device}"


CPU = Hardware(torch.device("cpu"), "cpu", "CPU", 0.0)


def gpu_backend():
    return "rocm" if getattr(torch.version, "hip", None) else "cuda"


def _usable(device):
    """A GPU can be listed yet unsupported by the installed build, so run a real op."""
    try:
        x = torch.ones(8, 8, device=device, requires_grad=True)
        (x @ x).sin().sum().backward()
        return bool(torch.isfinite(x.grad).all())
    except RuntimeError as error:
        warnings.warn(f"{device} is present but not usable, skipping it: {error}")
        return False


def detect_gpus():
    """Working GPUs, largest memory first."""
    if not torch.cuda.is_available():
        return []
    gpus = []
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        if _usable(device):
            properties = torch.cuda.get_device_properties(index)
            gpus.append(Hardware(device, gpu_backend(), properties.name, properties.total_memory / 2 ** 30))
    return sorted(gpus, key=lambda gpu: -gpu.memory_gb)


def select_hardware(prefer="auto"):
    """'auto' takes the best working GPU, else the CPU. 'cpu' or a GPU index forces one."""
    prefer = str(prefer).lower()
    if prefer == "cpu":
        return CPU
    gpus = detect_gpus()
    if prefer in ("auto", "ignore"):
        return gpus[0] if gpus else CPU
    for gpu in gpus:
        if prefer in (str(gpu.device.index), str(gpu.device)):
            return gpu
    found = ", ".join(str(gpu) for gpu in gpus) or "none"
    raise ValueError(f"GPU '{prefer}' is not available. Working GPUs: {found}. Use 'auto' or 'cpu'.")


def configure(hardware, seed=42):
    """Seed every generator and size the CPU thread pool for the chosen device."""
    torch.manual_seed(seed)  # also seeds all GPUs
    if hardware.backend == "cpu":
        # Hyper-threads do not help dense linear algebra; assume two per core.
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    else:
        torch.cuda.set_device(hardware.device)
        torch.set_num_threads(1)


def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}
