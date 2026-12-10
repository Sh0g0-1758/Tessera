"""triton_halo: image-processing and convolution kernels built on Triton's
programmer-visible shared-memory tiles (``tl.halo``).

Every operator takes ``impl="halo"`` (default) or ``impl="triton"``; the
latter is the same algorithm in stock Triton and exists as a baseline.
"""

from .bilateral import bilateral_filter
from .conv import conv1d, conv2d, depthwise_conv2d, paper_conv1d, paper_conv2d, prepare_conv2d_weight
from .filters import box_blur, filter2d, gaussian_blur, gaussian_kernel1d, laplacian, sep_filter2d, sobel
from .morphology import dilate, erode, median_blur, morph_gradient
from .sequence import causal_conv1d, gated_tcn_block, rolling_max, rolling_min

__all__ = [
    "bilateral_filter",
    "causal_conv1d",
    "box_blur",
    "conv1d",
    "conv2d",
    "depthwise_conv2d",
    "dilate",
    "erode",
    "filter2d",
    "gaussian_blur",
    "gaussian_kernel1d",
    "gated_tcn_block",
    "laplacian",
    "median_blur",
    "morph_gradient",
    "paper_conv1d",
    "paper_conv2d",
    "prepare_conv2d_weight",
    "rolling_max",
    "rolling_min",
    "sep_filter2d",
    "sobel",
]
