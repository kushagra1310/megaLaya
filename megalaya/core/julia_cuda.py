"""julia-cuda (kernels/julia-cuda) from Python: its C interface, libjulia_cuda-sm_<tier>.so, via ctypes.

The library holds its own copy of the weights (f16) on GPU 0, in the same CUDA context as
PyTorch (the device's primary context) and on the legacy default stream, so CUDA events that
PyTorch records around a call time its kernels. A call returns once the logits are back on the
host.

Where the library comes from (first found): $JULIA_CUDA_LIB, else
kernels/julia-cuda/dist/libjulia_cuda-sm_<tier>.so for this GPU's tier, which
`scripts/julia_cuda.py fetch` downloads from julia-cuda's CI or `scripts/julia_cuda.py build`
builds.

GLiDE-0.4B runs on a build with the `glide` feature (`make dist MODEL=glide`):
libglide_cuda-sm_<tier>.so, or $GLIDE_CUDA_LIB. Its requests are token ids with one marker, the
readout row (the token before [SEP]), and each marker gives 255 logits (`glide_engine`).
"""

import ctypes
import os
from functools import cache
from pathlib import Path

import numpy as np

DIST = Path(__file__).resolve().parents[2] / "kernels" / "julia-cuda" / "dist"
MAX_LENGTH = 1024  # the longest sequence any step runs (the typed-decisions protocol)


def tier(capability):
    """julia-cuda's PTX tier for a compute capability: the newest it can run."""
    major, minor = capability
    if major >= 12:
        return "sm_120"
    if (major, minor) >= (8, 9):
        return "sm_89"
    if major >= 8:
        return "sm_80"
    if (major, minor) >= (7, 5):
        return "sm_75"
    raise RuntimeError(f"julia-cuda needs sm_75 or newer, this GPU is sm_{major}{minor}")


def library_path(model="julia"):
    env, name = {"julia": ("JULIA_CUDA_LIB", "libjulia_cuda"), "glide": ("GLIDE_CUDA_LIB", "libglide_cuda")}[model]
    if os.environ.get(env):
        return Path(os.environ[env])
    import torch

    return DIST / f"{name}-{tier(torch.cuda.get_device_capability(0))}.so"


class Engine:
    """The model loaded by julia-cuda (julia_cuda::Engine)."""

    def __init__(self, checkpoint, max_length=MAX_LENGTH, lib=None):
        path = Path(lib or library_path())
        if not path.exists():
            raise NotImplementedError(
                f"no julia-cuda library at {path}: run scripts/julia_cuda.py fetch (CI artifact) "
                "or scripts/julia_cuda.py build (nix)"
            )
        self.lib = lib = ctypes.CDLL(str(path))
        c = ctypes
        lib.julia_cuda_tier.restype = c.c_char_p
        lib.julia_cuda_load.argtypes = [c.c_char_p, c.c_size_t, c.c_char_p, c.c_size_t]
        lib.julia_cuda_load.restype = c.c_void_p
        lib.julia_cuda_free.argtypes = [c.c_void_p]
        lib.julia_cuda_device.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t]
        ptr = np.ctypeslib.ndpointer
        lib.julia_cuda_run.argtypes = [
            c.c_void_p, c.c_size_t,
            ptr(np.uint32, flags="C"), ptr(np.uintp, flags="C"),
            ptr(np.uint32, flags="C"), ptr(np.uintp, flags="C"), ptr(np.uint32, flags="C"),
            c.c_int, ptr(np.float32, flags="C,W"), ptr(np.float32, flags="C,W"),
            c.c_char_p, c.c_size_t,
        ]
        lib.julia_cuda_run.restype = c.c_int
        self.err = ctypes.create_string_buffer(4096)
        self.handle = lib.julia_cuda_load(str(checkpoint).encode(), max_length, self.err, len(self.err))
        if not self.handle:
            raise RuntimeError(f"julia-cuda: {self.err.value.decode()}")
        self.max_length = max_length
        # The options last set with `configure` (shared by every backend on this engine).
        self.options = dict(preload=False, head_full=False, batch_concat=False)
        self.path = path
        self.tier = lib.julia_cuda_tier().decode()
        # Encoder paths julia_cuda_run takes; older libraries lack the function and take 2
        # (running any nonzero path as the layer kernel), so a mega request is refused there.
        if hasattr(lib, "julia_cuda_paths"):
            lib.julia_cuda_paths.restype = c.c_int
            self.paths = lib.julia_cuda_paths()
        else:
            self.paths = 2
        # Logits per marker: 1 (Julia-1), 255 (GLiDE-0.4B); libraries without the function are Julia's.
        if hasattr(lib, "julia_cuda_logits_per_marker"):
            lib.julia_cuda_logits_per_marker.restype = c.c_size_t
            self.logits_per_marker = lib.julia_cuda_logits_per_marker()
        else:
            self.logits_per_marker = 1
        name = ctypes.create_string_buffer(256)
        lib.julia_cuda_device(self.handle, name, len(name))
        self.device = name.value.decode()

    def configure(self, preload=False, head_full=False, batch_concat=False):
        """Engine options (julia_cuda_configure; flags 1 mega_preload, 2 head_full, 4 batch_concat).

        Needs a library that has the function; without it, asking for any option raises (asking
        for none is a no-op).
        """
        flags = int(preload) | int(head_full) << 1 | int(batch_concat) << 2
        options = dict(preload=preload, head_full=head_full, batch_concat=batch_concat)
        if not hasattr(self.lib, "julia_cuda_configure"):
            if flags:
                raise RuntimeError(
                    "julia-cuda: this library has no julia_cuda_configure, so no preload / head_full "
                    "/ batch_concat (needs a library from opt/capi-more or later)")
            self.options = options
            return
        f = self.lib.julia_cuda_configure
        f.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        f.restype = ctypes.c_int
        if f(self.handle, flags, self.err, len(self.err)):
            raise RuntimeError(f"julia-cuda: {self.err.value.decode()}")
        self.options = options

    def set_batch_rows(self, rows):
        """Lets batch_concat's batches grow to `rows` rows (julia_cuda_set_batch_rows: at least
        max_length, at most 16384; reallocates the engine's buffers). Libraries without the
        function keep batches at max_length rows; asking for more there raises."""
        if not hasattr(self.lib, "julia_cuda_set_batch_rows"):
            if rows > self.max_length:
                raise RuntimeError(
                    "julia-cuda: this library has no julia_cuda_set_batch_rows, so batches stop at "
                    f"{self.max_length} rows (needs a library from opt/batch-rows or later)")
            return
        f = self.lib.julia_cuda_set_batch_rows
        f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        f.restype = ctypes.c_int
        if f(self.handle, rows, self.err, len(self.err)):
            raise RuntimeError(f"julia-cuda: {self.err.value.decode()}")

    def tune(self, force=False, plans=None):
        """This GPU's tuned tables (julia_cuda_tune): the per-step GEMMs' tile × split-K and, with
        `plans`, the layer kernel's and megakernel's plans. Read from the cache ($JULIA_CUDA_TUNE_DIR,
        else ~/.cache/julia-cuda), else measured (seconds to a minute on a big GPU, several minutes
        on a laptop one) and cached. `force` always measures; `plans` defaults to
        JULIA_CUDA_TUNE_PLANS (on unless "0"). Returns False for libraries without the function
        (they keep their built-in rules)."""
        if plans is None:
            plans = os.environ.get("JULIA_CUDA_TUNE_PLANS", "1") != "0"
        if not hasattr(self.lib, "julia_cuda_tune"):
            return False
        f = self.lib.julia_cuda_tune
        f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        f.restype = ctypes.c_int
        if f(self.handle, int(force) | int(plans) << 1, self.err, len(self.err)):
            raise RuntimeError(f"julia-cuda: {self.err.value.decode()}")
        return True

    def run(self, ids, lens, markers, n_markers, qtypes, path):
        """Logits (concatenated, `logits_per_marker` per marker) and per-sequence GPU ms, for host arrays.

        `path`: 0 per-step kernels, 1 layer kernel, 2 megakernel, 3 megakernel with the head
        in-kernel (mega-head; needs a library from opt/capi-more) (2 needs opt/capi-mega or later; with an older one this raises instead of running the layer
        kernel).
        """
        if path >= self.paths:
            raise RuntimeError(
                f"julia-cuda: this library takes paths 0..{self.paths - 1}, not {path} "
                "(the megakernel needs a library from opt/capi-mega or later)")
        b = len(lens)
        logits = np.empty(int(n_markers.sum()) * self.logits_per_marker, dtype=np.float32)
        gpu_ms = np.empty(b, dtype=np.float32)
        if self.lib.julia_cuda_run(self.handle, b, ids, lens, markers, n_markers, qtypes,
                                   int(path), logits, gpu_ms, self.err, len(self.err)):
            raise RuntimeError(f"julia-cuda: {self.err.value.decode()}")
        return logits, gpu_ms

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.julia_cuda_free(self.handle)
            self.handle = None


@cache
def engine():
    """One Engine per process, on the pinned Julia-1 checkpoint (shared by both backends)."""
    from megalaya.core import julia

    e = Engine(julia.checkpoint())
    if tuning():
        e.tune()
    return e


@cache
def glide_engine(max_length=MAX_LENGTH):
    """GLiDE-0.4B on julia-cuda (a `glide` build), on the pinned checkpoint."""
    from megalaya.core import glide

    e = Engine(glide.checkpoint(), max_length=max_length, lib=library_path("glide"))
    if e.logits_per_marker == 1:
        raise RuntimeError(f"{e.path} is a Julia-1 build, not GLiDE's")
    if tuning():
        e.tune()
    return e


def tuning():
    """Whether engines load (or measure) their GEMM table: JULIA_CUDA_TUNE=0 keeps the built-in
    rule, for A/B comparisons. Libraries built before the tuner ignore it."""
    return os.environ.get("JULIA_CUDA_TUNE", "1") != "0"


def glide_logits(engine, seqs, path=0):
    """[len(seqs), 255] logits and per-sequence GPU ms for GLiDE token-id lists ([CLS] ... "(" [SEP])."""
    lens = np.array([len(s) for s in seqs], dtype=np.uintp)
    ids = np.ascontiguousarray(np.concatenate([np.asarray(s, dtype=np.uint32) for s in seqs]))
    markers = np.array([len(s) - 2 for s in seqs], dtype=np.uint32)
    n_markers = np.ones(len(seqs), dtype=np.uintp)
    qtypes = np.zeros(len(seqs), dtype=np.uint32)
    logits, ms = engine.run(ids, lens, markers, n_markers, qtypes, path)
    return logits.reshape(len(seqs), engine.logits_per_marker), ms
