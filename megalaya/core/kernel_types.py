"""Coarse kernel types from CUDA kernel names, shared by the flame graphs and the nsys timelines."""

import re

# first match wins: attention before gemm (fmha kernels are cutlass too), norm/softmax before reduce
KERNEL_TYPES = [
    ("layer", r"^layer$"),  # julia-cuda's persistent layer kernel: a whole encoder layer
    ("megakernel", r"^model(_head)?$"),  # julia-cuda's megakernel: the whole forward (and head)
    ("attention", r"fmha|flash|attention|sdpa"),
    ("gemm", r"gemm|gemv|cutlass|cublas|xmma|matmul|_mm_|bmm"),
    ("norm", r"norm"),
    ("softmax", r"softmax"),
    ("reduce", r"reduce|reduction|argmax"),
    ("copy", r"memcpy|memset|copy|gather|scatter|indexSelect"),
    ("sort", r"sort|topk"),
    ("triton", r"triton"),
    ("elementwise", r"elementwise|vectorized"),
]


def kernel_type(name):
    return next((t for t, pat in KERNEL_TYPES if re.search(pat, name, re.I)), "other")
