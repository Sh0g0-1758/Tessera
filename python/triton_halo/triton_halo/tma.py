"""Host-side TMA descriptors for halo tiles.

A halo tile is usually not a power of two (``[BH + 2R, BW + 2R]``), so the
descriptor is encoded directly with ``cuTensorMapEncodeTiled`` instead of going
through ``triton.tools.tensor_descriptor``. The 128-byte ``CUtensorMap`` is
copied into a small device buffer whose pointer is passed to the kernel.
"""

from __future__ import annotations

import ctypes
import functools
from typing import Sequence

import torch

__all__ = ["tile_descriptor", "tma_box_inner", "supports_tma"]

_DTYPES = {
    torch.uint8: 0,
    torch.uint16: 1,
    torch.uint32: 2,
    torch.int32: 3,
    torch.uint64: 4,
    torch.int64: 5,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bfloat16: 9,
}


@functools.lru_cache(maxsize=None)
def _libcuda():
    lib = ctypes.CDLL("libcuda.so.1")
    fn = lib.cuTensorMapEncodeTiled
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_void_p,  # CUtensorMap *
        ctypes.c_int,  # dtype
        ctypes.c_uint32,  # rank
        ctypes.c_void_p,  # global address
        ctypes.POINTER(ctypes.c_uint64),  # global dims
        ctypes.POINTER(ctypes.c_uint64),  # global strides (bytes, rank - 1)
        ctypes.POINTER(ctypes.c_uint32),  # box dims
        ctypes.POINTER(ctypes.c_uint32),  # element strides
        ctypes.c_int,  # interleave
        ctypes.c_int,  # swizzle
        ctypes.c_int,  # L2 promotion
        ctypes.c_int,  # OOB fill
    ]
    return lib


def supports_tma(device=None) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 9


def tma_box_inner(width: int, dtype: torch.dtype) -> int:
    """Smallest innermost box extent >= ``width`` whose row is a multiple of 16 bytes."""
    per16 = 16 // torch.empty((), dtype=dtype).element_size()
    return -(-width // per16) * per16


def tile_descriptor(tensor: torch.Tensor, box: Sequence[int], dims: int | None = None) -> torch.Tensor:
    """Encode a TMA descriptor that copies ``box`` elements of ``tensor`` per load.

    The descriptor covers the trailing ``dims`` dimensions of ``tensor`` (all of
    them by default); leading dimensions must be addressed through the base
    pointer. Elements outside the tensor read as zero.

    Returns a 128-byte ``uint8`` CUDA tensor to pass to the kernel as the
    ``desc`` argument of ``tl.halo.load_tma``.
    """
    if tensor.dtype not in _DTYPES:
        raise TypeError(f"TMA does not support {tensor.dtype}")
    rank = tensor.dim() if dims is None else dims
    if not 1 <= rank <= 5 or len(box) != rank:
        raise ValueError(f"box must have {rank} dimensions (1 to 5), got {list(box)}")
    shape = tensor.shape[-rank:]
    strides = tensor.stride()[-rank:]
    esize = tensor.element_size()
    if strides[-1] != 1:
        raise ValueError("the innermost dimension must be contiguous")
    if tensor.data_ptr() % 16:
        raise ValueError("TMA needs a 16-byte aligned base address")
    if any((s * esize) % 16 for s in strides[:-1]):
        raise ValueError("TMA needs strides that are multiples of 16 bytes")
    if any(b > 256 or b <= 0 for b in box):
        raise ValueError(f"TMA box dimensions must be in [1, 256], got {list(box)}")
    if (box[-1] * esize) % 16:
        raise ValueError("the innermost box row must be a multiple of 16 bytes; use tma_box_inner()")

    # The driver API lists dimensions from the innermost outwards.
    gdims = (ctypes.c_uint64 * rank)(*reversed([int(s) for s in shape]))
    gstrides = (ctypes.c_uint64 * max(1, rank - 1))(*reversed([int(s) * esize for s in strides[:-1]]))
    bdims = (ctypes.c_uint32 * rank)(*reversed([int(b) for b in box]))
    estrides = (ctypes.c_uint32 * rank)(*([1] * rank))
    # CUtensorMap must be 64-byte aligned, which a ctypes array is not: encode into an aligned slice of a larger buffer.
    raw = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(raw) + 63) & ~63
    err = _libcuda().cuTensorMapEncodeTiled(addr, _DTYPES[tensor.dtype], rank, ctypes.c_void_p(tensor.data_ptr()),
                                            gdims, gstrides, bdims, estrides, 0,  # no interleave
                                            0,  # no swizzle: halo tiles are read at arbitrary offsets
                                            2,  # L2 promotion 128B
                                            0,  # zero fill out of bounds
                                            )
    if err != 0:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed with CUresult {err}")
    return torch.frombuffer(bytearray(ctypes.string_at(addr, 128)), dtype=torch.uint8).to(tensor.device)
