from __future__ import annotations

import torch

PADDING_MODES = ("zero", "replicate", "reflect")

# Names accepted for `padding`, mapped to the tile load modes.
_ALIASES = {
    "zero": "zero",
    "constant": "zero",
    "zeros": "zero",
    "replicate": "replicate",
    "edge": "replicate",
    "reflect": "reflect",
    "reflect101": "reflect",
}

IMPLS = ("halo", "triton")


def padding_mode(padding: str) -> str:
    try:
        return _ALIASES[padding]
    except KeyError:
        raise ValueError(f"unknown padding {padding!r}; use one of {PADDING_MODES}") from None


def check_impl(impl: str) -> str:
    if impl not in IMPLS:
        raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
    return impl


def as_planes(img: torch.Tensor):
    """View an image of shape [H, W], [C, H, W] or [N, C, H, W] as [P, H, W].

    Returns the planar view and a function that reshapes a [P, H, W] result back.
    The last dimension must be contiguous.
    """
    if img.dim() < 2 or img.dim() > 4:
        raise ValueError(f"expected an image of rank 2 to 4, got shape {tuple(img.shape)}")
    if not img.is_cuda:
        raise ValueError("triton_halo kernels run on CUDA tensors")
    shape = img.shape
    planes = img.reshape(-1, shape[-2], shape[-1])
    if planes.stride(-1) != 1:
        planes = planes.contiguous()
    return planes, (lambda out: out.reshape(*shape[:-2], *out.shape[-2:]))


def align_up(x: int, a: int) -> int:
    return -(-x // a) * a


def vector_elems(dtype: torch.dtype) -> int:
    """Elements per 16-byte vector."""
    return 16 // torch.empty((), dtype=dtype).element_size()


def halo_columns(radius: int, dtype: torch.dtype) -> int:
    """Columns loaded on each side of a tile so its origin stays 16-byte aligned."""
    return align_up(radius, vector_elems(dtype)) if radius else 0


def launch_fitting(kernel, grid, *args, num_stages: int, **kwargs):
    """Launch ``kernel``, lowering ``num_stages`` until its shared memory fits the device.

    Pipelining depth that suits a datacenter GPU's 228 KB of shared memory can overflow a consumer part's ~100 KB. Both
    implementations go through this, so neither gets a config the hardware cannot run.
    """
    from triton.runtime.errors import OutOfResources

    for stages in range(num_stages, 0, -1):
        try:
            return kernel[grid](*args, num_stages=stages, **kwargs)
        except OutOfResources:
            if stages == 1:
                raise
