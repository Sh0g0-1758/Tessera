"""
Programmer-visible shared-memory tiles for stencil, convolution and image
processing kernels.

A *tile* is a block of shared memory with an arbitrary logical shape (it does
not have to be a power of two) and optional row padding. It is filled from a
strided global tensor *together with its halo*, with hardware-assisted
boundary handling, and then read back as many overlapping register windows at
arbitrary offsets::

    t = tl.halo.load(img, origin=[y0 - 1, x0 - 1], shape=[BH + 2, BW + 2],
                     bounds=[H, W], strides=[stride_h, 1], padding="replicate")
    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(3):
        for dx in tl.static_range(3):
            acc += w[dy][dx] * t.window([dy, dx], [BH, BW])

Windows are plain tensors, so they compose with everything else in Triton,
including ``tl.dot``: a ``[TH, TW, C]`` window of an NHWC tile can be returned
directly as the ``[TH * TW, C]`` operand of an implicit-GEMM convolution.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from triton._C.libtriton import ir

from . import core as tl
from .core import builtin, _unwrap_if_constexpr

__all__ = ["tile", "tile_type", "alloc", "load", "load_tma", "barrier", "wait"]

_PADDING_MODES = ("zero", "replicate", "reflect")


def _as_int_list(values, what: str) -> List[int]:
    values = _unwrap_if_constexpr(values)
    if isinstance(values, tl.tuple):
        values = list(values)
    out = []
    for v in values:
        v = _unwrap_if_constexpr(v)
        if not isinstance(v, int):
            raise TypeError(f"{what} must be compile-time integers, got {v!r}")
        out.append(v)
    return out


def _row_major_pitches(shape: Sequence[int], pad: int) -> List[int]:
    pitches = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        extent = shape[d + 1] + (pad if d == len(shape) - 2 else 0)
        pitches[d] = pitches[d + 1] * extent
    return pitches


def _footprint(shape: Sequence[int], pitches: Sequence[int]) -> int:
    return sum((s - 1) * p for s, p in zip(shape, pitches)) + 1


def _num_ctas(semantic) -> int:
    options = getattr(semantic.builder, "options", None)
    return getattr(options, "num_ctas", 1) or 1


def _to_i32(semantic, value) -> tl.tensor:
    value = _unwrap_if_constexpr(value)
    t = semantic.to_tensor(value)
    if t.type.is_block():
        raise TypeError("tile coordinates must be scalars")
    if not t.dtype.is_int():
        raise TypeError(f"tile coordinates must be integers, got {t.dtype}")
    if t.dtype != tl.int32:
        t = semantic.cast(t, tl.int32)
    return t


def _coords(semantic, values, rank: int, what: str) -> List[ir.value]:
    values = _unwrap_if_constexpr(values)
    if isinstance(values, tl.tuple):
        values = list(values)
    if len(values) != rank:
        raise ValueError(f"expected {rank} {what}, got {len(values)}")
    return [_to_i32(semantic, v).handle for v in values]


class tile_type(tl.base_type):
    """Type of a shared-memory tile: element type, logical shape and pitches."""

    def __init__(self, element_ty: tl.dtype, shape: Sequence[int], pitches: Sequence[int], num_buffers: int = 1):
        self.element_ty = element_ty
        self.shape = tuple(shape)
        self.pitches = tuple(pitches)
        self.num_buffers = num_buffers
        self.buffer_elems = _footprint(self.shape, self.pitches)
        # Keep every buffer 128-byte aligned, as TMA destinations require.
        align = max(1, 128 // max(1, element_ty.primitive_bitwidth // 8))
        self.buffer_stride = -(-self.buffer_elems // align) * align

    @property
    def num_elements(self) -> int:
        # Shifted windows read aligned vectors that may run up to 16 bytes past
        # the last row (kTileSlackBytes in the compiler).
        slack = 64 // max(1, self.element_ty.primitive_bitwidth // 8)
        return self.buffer_stride * (self.num_buffers - 1) + self.buffer_elems + slack

    def to_ir(self, builder):
        num_ctas = getattr(getattr(builder, "options", None), "num_ctas", 1) or 1
        return ir.halo.get_tile_type(builder, self.element_ty.to_ir(builder), self.num_elements, num_ctas)

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple["tile", int]:
        return tile(handles[cursor], self), cursor + 1

    def _flatten_ir_types(self, builder, out: List[ir.type]) -> None:
        out.append(self.to_ir(builder))

    def __eq__(self, other) -> bool:
        return (type(other) is type(self) and self.element_ty == other.element_ty and self.shape == other.shape
                and self.pitches == other.pitches and self.num_buffers == other.num_buffers)

    def __str__(self) -> str:
        dims = "x".join(str(s) for s in self.shape)
        buffers = f", buffers={self.num_buffers}" if self.num_buffers > 1 else ""
        return f"tile<{dims}x{self.element_ty}, pitches={list(self.pitches)}{buffers}>"

    def mangle(self) -> str:
        dims = "_".join(str(s) for s in self.shape)
        pitches = "_".join(str(p) for p in self.pitches)
        return f"HT{self.element_ty.mangle()}S{dims}P{pitches}B{self.num_buffers}"


class tile(tl.base_value):
    """A shared-memory tile. Create one with :func:`alloc` or :func:`load`."""

    def __init__(self, handle, type: tile_type, buffer: tl.tensor | None = None):
        super().__init__()
        self.handle = handle
        self.type = type
        # Element offset of the selected buffer of a multi-buffered tile.
        self._buffer = buffer

    def _flatten_ir(self, handles: List[ir.value]) -> None:
        handles.append(self.handle)

    def _set_name(self, builder, name: str) -> None:
        self.handle.set_loc(builder.create_name_loc(name, self.handle.get_loc()))

    @property
    def dtype(self):
        return self.type.element_ty

    @property
    def shape(self):
        return tuple(tl.constexpr(s) for s in self.type.shape)

    @property
    def pitches(self):
        return tuple(tl.constexpr(p) for p in self.type.pitches)

    @property
    def rank(self):
        return len(self.type.shape)

    def __str__(self) -> str:
        return str(self.type)

    def _offset_handle(self):
        return None if self._buffer is None else self._buffer.handle

    @builtin
    def index(self, i, _semantic=None) -> "tile":
        """Select buffer ``i`` of a multi-buffered tile (``alloc(..., num_buffers=n)``)."""
        i = _to_i32(_semantic, i)
        stride = _semantic.to_tensor(self.type.buffer_stride)
        offset = _semantic.mul(i, _semantic.cast(stride, tl.int32), True)
        return tile(self.handle, self.type, offset)

    @builtin
    def window(self, offsets, shape, strides=None, other=None, reshape=None, _semantic=None) -> tl.tensor:
        """Read a window of the tile into registers.

        ``result[w] = tile[offsets + w * strides]`` for every index ``w`` of
        ``shape``. ``offsets`` may be dynamic and need not be aligned.

        :param shape: power-of-two window shape, one entry per tile dimension.
        :param strides: element step per window index (default 1); use it for
            strided or dilated convolutions.
        :param other: value for window elements outside the tile. Without it the
            window must lie inside the tile.
        :param reshape: return the window reshaped to this shape (row-major),
            e.g. ``[TH * TW, C]`` for an im2col matrix operand.
        """
        rank = self.rank
        window = _as_int_list(shape, "window shape")
        if len(window) != rank:
            raise ValueError(f"window must have {rank} dimensions, got {len(window)}")
        for w in window:
            if w <= 0 or w & (w - 1):
                raise ValueError(f"window dimensions must be powers of two, got {window}")
        steps = [1] * rank if strides is None else _as_int_list(strides, "window strides")
        if len(steps) != rank:
            raise ValueError(f"expected {rank} window strides, got {len(steps)}")
        out_shape = window if reshape is None else _as_int_list(reshape, "reshape")
        if math.prod(out_shape) != math.prod(window):
            raise ValueError(f"cannot reshape a {window} window to {out_shape}")
        other = _unwrap_if_constexpr(other)
        if other is not None and not isinstance(other, (int, float)):
            raise TypeError("window padding value must be a Python number")
        offs = _coords(_semantic, offsets, rank, "window offsets")
        ret_ty = tl.block_type(self.dtype, out_shape)
        handle = ir.halo.create_window(_semantic.builder, ret_ty.to_ir(_semantic.builder), self.handle, offs,
                                       self._offset_handle(), list(self.type.shape), list(self.type.pitches), window,
                                       steps, None if other is None else float(other))
        return tl.tensor(handle, ret_ty)

    @builtin
    def store(self, value, offsets=None, mask_bounds=False, _semantic=None) -> None:
        """Write a register tensor into the tile at ``offsets`` (default origin).

        With ``mask_bounds=True`` elements that fall outside the tile are dropped,
        so a power-of-two block can fill a tile of any shape piece by piece.
        """
        value = _semantic.to_tensor(value)
        if not value.type.is_block() or len(value.shape) != self.rank:
            raise ValueError(f"expected a {self.rank}-d tensor to store into {self.type}")
        if value.dtype != self.dtype:
            value = _semantic.cast(value, self.dtype)
        if offsets is None:
            offsets = [0] * self.rank
        offs = _coords(_semantic, offsets, self.rank, "store offsets")
        ir.halo.create_store(_semantic.builder, value.handle, self.handle, offs, self._offset_handle(),
                             list(self.type.shape), list(self.type.pitches), bool(_unwrap_if_constexpr(mask_bounds)))

    @builtin
    def load(self, ptr, origin, bounds, strides, padding="zero", wait=True, _semantic=None) -> None:
        """Fill the tile from global memory; see :func:`load`.

        With ``wait=False`` the copy is only issued: call :func:`wait` before reading the tile. A loop can then fill
        one buffer while it computes on another.
        """
        _fill(_semantic, self, ptr, origin, bounds, strides, padding, wait)

    @builtin
    def load_tma(self, desc, coords, bar=None, phase=None, _semantic=None) -> None:
        """Fill the tile with one TMA copy; see :func:`load_tma`.

        Pass an initialized :func:`barrier` and the phase parity to wait for
        (``i & 1`` for the ``i``-th use) to reuse one barrier inside a loop.
        """
        if (bar is None) != (phase is None):
            raise ValueError("pass both bar and phase, or neither")
        if bar is None:
            bar = _private_barrier(_semantic)
        _fill_tma(_semantic, self, desc, coords, bar, phase)


def _fill(semantic, t: tile, ptr, origin, bounds, strides, padding, wait=True):
    padding = _unwrap_if_constexpr(padding)
    if padding not in _PADDING_MODES:
        raise ValueError(f"padding must be one of {_PADDING_MODES}, got {padding!r}")
    ptr = semantic.to_tensor(ptr)
    if ptr.type.is_block() or not ptr.dtype.is_ptr():
        raise TypeError("tile loads take a scalar base pointer")
    if ptr.dtype.element_ty != t.dtype:
        raise TypeError(f"pointer to {ptr.dtype.element_ty} cannot fill a {t.dtype} tile")
    rank = t.rank
    ir.halo.create_load(semantic.builder, ptr.handle, t.handle, _coords(semantic, origin, rank, "origin coordinates"),
                        _coords(semantic, bounds, rank, "bounds"), _coords(semantic, strides, rank, "strides"),
                        t._offset_handle(), list(t.type.shape), list(t.type.pitches), padding,
                        not _unwrap_if_constexpr(wait))


def _fill_tma(semantic, t: tile, desc, coords, bar, phase=None):
    if t.type.pitches != tuple(_row_major_pitches(t.type.shape, 0)):
        raise ValueError("TMA writes the box densely: allocate the tile without padding")
    desc = semantic.to_tensor(desc)
    if desc.type.is_block() or not desc.dtype.is_ptr():
        raise TypeError("TMA loads take a pointer to a CUtensorMap")
    inner = _unwrap_if_constexpr(coords[-1]) if len(coords) else None
    if isinstance(inner, int) and (inner * t.dtype.primitive_bitwidth // 8) % 16:
        raise ValueError(
            f"the innermost TMA coordinate must be a multiple of 16 bytes, got {inner} elements of {t.dtype}")
    phase = None if phase is None else _to_i32(semantic, phase).handle
    ir.halo.create_tma_load(semantic.builder, desc.handle, t.handle, bar.handle,
                            _coords(semantic, coords, t.rank, "TMA coordinates"), t._offset_handle(), phase,
                            list(t.type.shape), list(t.type.pitches))


def _private_barrier(semantic):
    builder = semantic.builder
    return _barrier(ir.halo.create_alloc(builder, ir.halo.get_barrier_type(builder, _num_ctas(semantic)), 8))


@builtin
def alloc(shape, dtype, pad=0, num_buffers=1, _semantic=None) -> tile:
    """Allocate an uninitialized tile.

    :param shape: logical shape; any positive sizes.
    :param dtype: element type.
    :param pad: extra elements after each innermost row, to spread rows over
        shared-memory banks.
    :param num_buffers: number of independent buffers; select one with
        :meth:`tile.index`.
    """
    shape = _as_int_list(shape, "tile shape")
    pad = _unwrap_if_constexpr(pad)
    num_buffers = _unwrap_if_constexpr(num_buffers)
    dtype = _unwrap_if_constexpr(dtype)
    if any(s <= 0 for s in shape):
        raise ValueError(f"tile dimensions must be positive, got {shape}")
    ty = tile_type(dtype, shape, _row_major_pitches(shape, pad), num_buffers)
    handle = ir.halo.create_alloc(_semantic.builder, ty.to_ir(_semantic.builder), 128)
    return tile(handle, ty)


@builtin
def load(ptr, origin, shape, bounds, strides, padding="zero", pad=0, _semantic=None) -> tile:
    """Allocate a tile and fill it from a strided global tensor.

    Copies ``ptr[origin + i]`` for every ``i`` in ``shape``. Coordinates may be
    negative or run past ``bounds``; such elements are filled according to
    ``padding``: ``"zero"``, ``"replicate"`` (clamp to edge) or ``"reflect"``
    (mirror without repeating the edge, like ``cv2.BORDER_REFLECT_101``).

    The copy runs on every thread of the program, uses ``cp.async`` with the
    widest vector that alignment analysis can prove, and is complete when the
    call returns.
    """
    t = alloc(shape, ptr.dtype.element_ty if hasattr(ptr, "dtype") else None, pad=pad, _semantic=_semantic)
    _fill(_semantic, t, ptr, origin, bounds, strides, padding)
    return t


@builtin
def wait(_semantic=None) -> None:
    """Wait for every tile load issued with ``wait=False``, and make the tiles visible to all threads of the program.

    Also a barrier: once it returns, every thread has finished reading the tiles it read before the call, so they can
    be refilled.
    """
    ir.halo.create_async_wait(_semantic.builder)
    _semantic.builder.create_barrier()


@builtin
def barrier(_semantic=None) -> tl.base_value:
    """Allocate and initialize an mbarrier to reuse across :meth:`tile.load_tma` calls."""
    bar = _private_barrier(_semantic)
    ir.halo.create_init_barrier(_semantic.builder, bar.handle, 1)
    return bar


class _barrier_type(tl.base_type):

    def __eq__(self, other):
        return type(other) is type(self)

    def mangle(self) -> str:
        return "HB"

    def _unflatten_ir(self, handles, cursor):
        return _barrier(handles[cursor]), cursor + 1

    def _flatten_ir_types(self, builder, out) -> None:
        out.append(ir.halo.get_barrier_type(builder, 1))


class _barrier(tl.base_value):

    def __init__(self, handle):
        self.handle = handle
        self.type = _barrier_type()

    def _flatten_ir(self, handles) -> None:
        handles.append(self.handle)


@builtin
def load_tma(desc, coords, shape, dtype, _semantic=None) -> tile:
    """Allocate a tile and fill it with a single TMA copy.

    ``desc`` points to a ``CUtensorMap`` in global memory whose box equals
    ``shape`` (see ``triton_halo.tma.tile_descriptor``). Coordinates may be
    negative or past the end of the tensor; those elements read as zero.

    The innermost coordinate must be a multiple of 16 bytes: the TMA engine
    faults on anything else. For a halo of radius ``r`` along the innermost
    dimension, load ``align_up(r, 16 // element_size)`` columns on each side
    and read windows from that offset.
    """
    t = alloc(shape, dtype, _semantic=_semantic)
    _fill_tma(_semantic, t, desc, coords, _private_barrier(_semantic))
    return t
