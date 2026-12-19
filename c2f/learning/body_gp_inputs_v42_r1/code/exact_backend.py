"""Exact CPU MKL Cholesky with an explicit linear-system residual check."""
import time
import numpy as np


def factor_solve(matrix, rhs, progress=None):
    import torch
    torch.set_num_threads(2)
    started = time.perf_counter()
    if not torch.backends.mkl.is_available():
        raise RuntimeError('The validated CPU MKL backend is unavailable')
    if matrix.dtype != np.float64 or rhs.dtype != np.float64:
        raise ValueError('Exact recovery solver requires float64')
    tensor = torch.from_numpy(matrix)
    lower, info = torch.linalg.cholesky_ex(tensor, check_errors=False)
    if int(info.item()):
        raise np.linalg.LinAlgError('MKL Cholesky failed at leading minor ' + str(info.item()))
    if progress:
        progress('MKL_triangular_solve', total_rows=len(matrix))
    coefficient = torch.cholesky_solve(torch.from_numpy(np.ascontiguousarray(rhs)), lower).numpy().copy()
    del lower, tensor
    residual2 = 0.
    for start in range(0, len(matrix), 512):
        end = min(start + 512, len(matrix))
        error = matrix[start:end] @ coefficient - rhs[start:end]
        residual2 += float(np.sum(error ** 2))
    residual = float(np.sqrt(residual2) / max(np.linalg.norm(rhs), 1e-30))
    if not np.isfinite(coefficient).all() or residual > 1e-5:
        raise ArithmeticError('Exact solve residual failed: ' + str(residual))
    audit = dict(backend='PyTorch CPU MKL', torch_version=torch.__version__,
                 threads=2, float64=True, extra_jitter=0., approximation=False,
                 relative_linear_system_residual=residual,
                 factor_and_solve_s=time.perf_counter()-started)
    return coefficient, audit
