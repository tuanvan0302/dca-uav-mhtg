"""Process-level settings that make runs reproducible."""
import os


def set_single_thread():
    """Pin numerical libraries to one thread.

    Multi-threaded BLAS / torch kernels may change the order of floating-point
    reductions between runs, and threads compete for the CPU when several
    experiment processes run in parallel. Call this before heavy imports when
    possible; the torch call also works afterwards."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
