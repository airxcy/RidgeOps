"""Device-resident multi-response least squares and rolling ridge regression."""

import math
from numbers import Integral, Real

import torch


def _check_inputs(X, Y, alpha, fit_intercept):
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("X and Y must be torch tensors")
    if X.layout != torch.strided or Y.layout != torch.strided:
        raise ValueError("X and Y must be dense")
    if X.device != Y.device or X.dtype != Y.dtype:
        raise ValueError("X and Y must have the same device and dtype")
    if X.device.type not in ("cpu", "cuda", "npu"):
        raise ValueError("supported devices are cpu, cuda and npu")
    if X.dtype not in (torch.float32, torch.float64):
        raise TypeError("use float32 or float64")
    if X.device.type == "npu" and X.dtype != torch.float32:
        raise TypeError("the CANN path supports float32")
    if X.ndim != 2 or Y.ndim not in (1, 2) or X.shape[0] != Y.shape[0]:
        raise ValueError("expected X[T,P] and Y[T,K] (or Y[T]) with matching rows")
    if X.numel() == 0 or Y.numel() == 0:
        raise ValueError("observation, feature and target dimensions must be nonempty")
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite nonnegative real number")
    if not isinstance(fit_intercept, bool):
        raise TypeError("fit_intercept must be a bool")
    if not (X.isfinite().all() & Y.isfinite().all()).item():
        raise ValueError("X and Y must contain only finite observations")
    return Y.reshape(Y.shape[0], -1)


def _cann_spd_solve(matrix, rhs, cutoff):
    # Symmetric elimination on all windows at once. This uses ordinary real
    # tensor arithmetic so a host LAPACK installation is unnecessary on NPU.
    normalized_rows = []
    valid = torch.ones_like(matrix[:, 0, 0], dtype=torch.bool)
    for _ in range(matrix.shape[-1]):
        pivot = matrix[:, 0, 0]
        valid = valid & (pivot > cutoff) & pivot.isfinite()
        row = matrix[:, 0, 1:] / pivot[:, None]
        response = rhs[:, 0] / pivot[:, None]
        normalized_rows.append((row, response))
        if matrix.shape[-1] > 1:
            column = matrix[:, 1:, :1]
            rhs = rhs[:, 1:] - column * response[:, None, :]
            matrix = matrix[:, 1:, 1:] - column * row[:, None, :]
    if not valid.all().item():
        raise ValueError("singular or ill-conditioned normal matrix; increase alpha")
    solution = normalized_rows[-1][1].unsqueeze(1)
    for row, response in reversed(normalized_rows[:-1]):
        solved = response.unsqueeze(1) - row.unsqueeze(1) @ solution
        solution = torch.cat((solved, solution), dim=1)
    return solution


def _solve(gram, rhs, alpha):
    p = gram.shape[1]
    eye = torch.eye(p, device=gram.device, dtype=gram.dtype)
    matrix = gram + alpha * eye
    cutoff = 0.0
    if alpha == 0:
        # Cholesky pivots have squared units. The threshold intentionally
        # rejects designs too ill-conditioned for normal equations in this dtype.
        cutoff = gram.diagonal(dim1=-2, dim2=-1).amax(dim=-1) * (p * torch.finfo(gram.dtype).eps)
    if gram.device.type == "npu":
        return _cann_spd_solve(matrix, rhs, cutoff)
    chol, info = torch.linalg.cholesky_ex(matrix)
    ok = info == 0
    if alpha == 0:
        pivots = chol.diagonal(dim1=-2, dim2=-1).square()
        ok = ok & (pivots > cutoff[:, None]).all(dim=-1)
    if not ok.all().item():
        raise ValueError("singular or ill-conditioned normal matrix; increase alpha or use float64")
    return torch.cholesky_solve(rhs.contiguous(), chol)


def _block_fits(X, Y, window, alpha, fit_intercept):
    if window == 1 and fit_intercept:
        # One observation fixes the free intercept; the ridge-optimal slope is zero.
        return X.new_zeros(len(X), X.shape[1], Y.shape[1]), Y.clone()
    # One direct matrix product per block supplies the first window's moments.
    # Its neighbors only need the entering and departing row contributions.
    values = torch.cat((X, Y), dim=1)
    if fit_intercept:
        origin = values[0]
        values = values - origin
    p = X.shape[1]
    features = values[:, :p]
    moments = (features[:window].T @ values[:window]).unsqueeze(0)
    if fit_intercept:
        sums = values[:window].sum(dim=0, keepdim=True)
    if window < len(values):
        entering = values[window:]
        leaving = values[:-window]
        deltas = (entering[:, :p, None] * entering[:, None, :]
                  - leaving[:, :p, None] * leaving[:, None, :])
        moments = torch.cat((moments, moments + deltas.cumsum(dim=0)))
        if fit_intercept:
            sums = torch.cat((sums, sums + (entering - leaving).cumsum(dim=0)))
    if fit_intercept:
        relative_means = sums / window
        moments = moments - relative_means[:, :p, None] * sums[:, None, :]
    coef = _solve(moments[:, :, :p], moments[:, :, p:], alpha)
    if fit_intercept:
        means = relative_means + origin
        intercept = means[:, p:] - (means[:, None, :p] @ coef).squeeze(1)
    else:
        intercept = Y.new_zeros(coef.shape[0], Y.shape[1])
    return coef, intercept


def _check_rank_bounds(window, p, alpha, fit_intercept):
    if alpha == 0 and window - int(fit_intercept) < p:
        raise ValueError("alpha=0 requires a full-column-rank design in every window")


def ridge_fit(X, Y, alpha=1.0, *, fit_intercept=True):
    """Fit all target columns with the sum-of-squares penalty alpha * ||coef||².

    X has shape [T,P] and Y has shape [T,K] or [T]. Returns coefficients
    [P,K] and intercept [K] on X.device, with no penalty on the intercept.
    alpha=0 requires numerical full column rank after optional centering.
    Data must be dense, finite and complete. Float64 is available on CPU/CUDA.
    """
    Y = _check_inputs(X, Y, alpha, fit_intercept)
    _check_rank_bounds(X.shape[0], X.shape[1], alpha, fit_intercept)
    coef, intercept = _block_fits(X, Y, X.shape[0], alpha, fit_intercept)
    return coef[0], intercept[0]


def rolling_ridge(X, Y, window, alpha=1.0, *, fit_intercept=True, block_size=32):
    """Fit every complete sliding window in chronological order.

    Entry i describes rows [i, i+window). Returns tensors [T-window+1,P,K]
    and [T-window+1,K]. Bounds, ranks and penalty follow ridge_fit. Every
    block_size windows, moments are rebuilt and centered about a new origin.
    Smaller blocks limit temporary storage and cumulative roundoff.
    """
    Y = _check_inputs(X, Y, alpha, fit_intercept)
    if isinstance(window, bool) or not isinstance(window, Integral) or not 1 <= window <= X.shape[0]:
        raise ValueError("window must be an integer between 1 and the number of observations")
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    _check_rank_bounds(window, X.shape[1], alpha, fit_intercept)
    count = X.shape[0] - window + 1
    coefficients, intercepts = [], []
    for start in range(0, count, block_size):
        stop = min(start + block_size, count) + window - 1
        coef, intercept = _block_fits(X[start:stop], Y[start:stop], window, alpha, fit_intercept)
        coefficients.append(coef)
        intercepts.append(intercept)
    return torch.cat(coefficients), torch.cat(intercepts)
