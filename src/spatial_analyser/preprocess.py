"""Preprocessing primitives (QC, filtering, normalization, HVG).

Phase 1 only needs :func:`normalize_and_log1p` (to derive ``x_expr`` on load); the QC,
filtering and HVG functions are added in Phase 2.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def normalize_and_log1p(x_counts: sp.spmatrix, target_sum: float = 1e4) -> sp.csr_matrix:
    """Library-size normalize each row to ``target_sum`` then apply ``log1p``.

    Equivalent to ``sc.pp.normalize_total(target_sum=...)`` + ``sc.pp.log1p``. Must only
    be called on raw counts (callers check ``counts_status == "raw_counts"``). Rows with
    zero total counts stay all-zero. Returns a new float32 CSR matrix; input untouched.
    """
    if target_sum <= 0:
        raise ValueError(f"target_sum must be positive, got {target_sum}")
    x = sp.csr_matrix(x_counts, dtype=np.float32, copy=True)
    totals = np.asarray(x.sum(axis=1), dtype=np.float64).ravel()
    scale = np.zeros_like(totals)
    nonzero = totals > 0
    scale[nonzero] = target_sum / totals[nonzero]
    row_scale = np.repeat(scale, np.diff(x.indptr)).astype(np.float32)
    x.data *= row_scale
    np.log1p(x.data, out=x.data)
    return x
