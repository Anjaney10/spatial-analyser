"""QC metrics, filtering, normalization and Seurat-style HVG selection (scanpy-free).

Every function returns new objects; input datasets are never mutated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import scipy.sparse as sp

from spatial_analyser.models import SpatialDataset

MT_PATTERN = re.compile(r"^(MT-|mt-)")


class NotRawCountsError(ValueError):
    """Raised when an operation that requires raw counts is applied to transformed data."""


# --------------------------------------------------------------------------------------
# generic helpers
# --------------------------------------------------------------------------------------
def subset_dataset(
    dataset: SpatialDataset,
    obs_mask: np.ndarray | None = None,
    var_mask: np.ndarray | None = None,
) -> SpatialDataset:
    """Return a new dataset restricted to ``obs_mask`` rows and ``var_mask`` genes."""
    obs_idx = np.arange(dataset.n_obs) if obs_mask is None else np.flatnonzero(obs_mask)
    var_idx = np.arange(dataset.n_vars) if var_mask is None else np.flatnonzero(var_mask)

    def take(mat: sp.csr_matrix | None) -> sp.csr_matrix | None:
        return None if mat is None else sp.csr_matrix(mat[obs_idx][:, var_idx])

    var = dataset.var.iloc[var_idx].copy()
    kept_genes = set(var.index)
    uns_tables = {
        key: table.loc[[g for g in table.index if g in kept_genes]].copy()
        if table.index.isin(dataset.var.index).all()
        else table.copy()
        for key, table in dataset.uns_tables.items()
    }
    return replace(
        dataset,
        x_counts=take(dataset.x_counts),
        x_expr=take(dataset.x_expr),
        obs=dataset.obs.iloc[obs_idx].copy(),
        var=var,
        obsm={key: arr[obs_idx].copy() for key, arr in dataset.obsm.items()},
        uns_tables=uns_tables,
    )


def mt_gene_mask(var_names: pd.Index | list[str]) -> np.ndarray:
    return np.fromiter((bool(MT_PATTERN.match(str(g))) for g in var_names), dtype=bool,
                       count=len(var_names))


# --------------------------------------------------------------------------------------
# QC + filtering
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class QCMetrics:
    """Per-cell and per-gene QC tables.

    With raw counts: ``total_counts``, ``n_genes_by_counts``, ``pct_counts_mt`` per cell and
    ``n_cells_by_counts`` / ``total_counts`` per gene. Without raw counts only detection
    based metrics are meaningful, so count-based columns are NaN (never faked).
    """

    cell: pd.DataFrame
    gene: pd.DataFrame
    from_raw_counts: bool
    n_mt_genes: int


def compute_qc_metrics(dataset: SpatialDataset) -> QCMetrics:
    if dataset.counts_status == "scaled_or_negative":
        raise NotRawCountsError("QC metrics cannot be computed on scaled / negative data.")
    from_raw = dataset.has_raw_counts
    x = dataset.x_counts if from_raw else dataset.x_expr
    assert x is not None
    x = sp.csr_matrix(x)
    detected = x.copy()
    detected.data = (detected.data > 0).astype(np.float32)
    n_genes = np.asarray(detected.sum(axis=1)).ravel()
    n_cells = np.asarray(detected.sum(axis=0)).ravel()
    mt = mt_gene_mask(dataset.var.index)

    if from_raw:
        total = np.asarray(x.sum(axis=1), dtype=np.float64).ravel()
        mt_total = np.asarray(x[:, mt].sum(axis=1), dtype=np.float64).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            pct_mt = np.where(total > 0, 100.0 * mt_total / total, 0.0)
        gene_total = np.asarray(x.sum(axis=0), dtype=np.float64).ravel()
    else:
        total = np.full(dataset.n_obs, np.nan)
        pct_mt = np.full(dataset.n_obs, np.nan)
        gene_total = np.full(dataset.n_vars, np.nan)

    cell = pd.DataFrame(
        {
            "total_counts": total,
            "n_genes_by_counts": n_genes.astype(np.int64),
            "pct_counts_mt": pct_mt,
        },
        index=dataset.obs.index.copy(),
    )
    gene = pd.DataFrame(
        {
            "n_cells_by_counts": n_cells.astype(np.int64),
            "total_counts": gene_total,
            "mt": mt,
        },
        index=dataset.var.index.copy(),
    )
    return QCMetrics(cell=cell, gene=gene, from_raw_counts=from_raw, n_mt_genes=int(mt.sum()))


@dataclass(frozen=True, eq=False)
class FilterResult:
    dataset: SpatialDataset
    cell_mask: np.ndarray  # over the input cells
    gene_mask: np.ndarray  # over the input genes
    n_cells_removed: int
    n_genes_removed: int


def filter_dataset(
    dataset: SpatialDataset,
    qc: QCMetrics | None = None,
    *,
    min_genes: int = 200,
    min_cells: int = 3,
    max_pct_mt: float | None = 20.0,
    max_total_counts: float | None = None,
) -> FilterResult:
    """Filter cells then genes.

    1. keep cells with ``n_genes_by_counts >= min_genes``, ``pct_counts_mt <= max_pct_mt``
       and ``total_counts <= max_total_counts`` (count-based thresholds are ignored when
       the dataset has no raw counts);
    2. on the kept cells, keep genes detected in ``>= min_cells`` cells.
    """
    qc = qc if qc is not None else compute_qc_metrics(dataset)
    cells = qc.cell
    cell_mask = cells["n_genes_by_counts"].to_numpy() >= min_genes
    if qc.from_raw_counts and max_pct_mt is not None:
        cell_mask &= cells["pct_counts_mt"].to_numpy() <= max_pct_mt
    if qc.from_raw_counts and max_total_counts is not None:
        cell_mask &= cells["total_counts"].to_numpy() <= max_total_counts
    if not cell_mask.any():
        raise ValueError("Filtering removed every cell; relax the QC thresholds.")

    x = dataset.x_counts if dataset.has_raw_counts else dataset.x_expr
    kept = sp.csr_matrix(x[np.flatnonzero(cell_mask)])
    # count strictly positive entries (user files may contain explicit zeros)
    n_cells = np.asarray((kept > 0).sum(axis=0)).ravel()
    gene_mask = n_cells >= min_cells
    if not gene_mask.any():
        raise ValueError("Filtering removed every gene; lower min_cells.")

    filtered = subset_dataset(dataset, cell_mask, gene_mask)
    return FilterResult(
        dataset=filtered,
        cell_mask=cell_mask,
        gene_mask=gene_mask,
        n_cells_removed=int((~cell_mask).sum()),
        n_genes_removed=int((~gene_mask).sum()),
    )


# --------------------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------------------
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


def normalize_dataset(dataset: SpatialDataset, target_sum: float = 1e4) -> SpatialDataset:
    """Recompute ``x_expr`` from raw counts (e.g. after filtering changed the gene set).

    Raises :class:`NotRawCountsError` for log-normalized or scaled data: those must never
    be normalized again (the app skips this step and shows a banner instead).
    """
    if not dataset.has_raw_counts:
        raise NotRawCountsError(
            f"Dataset is {dataset.counts_status!r}; normalize_total/log1p require raw counts."
        )
    assert dataset.x_counts is not None
    return replace(dataset, x_expr=normalize_and_log1p(dataset.x_counts, target_sum))


# --------------------------------------------------------------------------------------
# highly variable genes (Seurat flavor, as sc.pp.highly_variable_genes(flavor="seurat"))
# --------------------------------------------------------------------------------------
def _sparse_mean_var(x: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Column mean and unbiased (ddof=1) variance of a sparse matrix, in float64."""
    n = x.shape[0]
    mean = np.asarray(x.mean(axis=0), dtype=np.float64).ravel()
    sq = x.copy()
    sq.data = sq.data.astype(np.float64) ** 2
    mean_sq = np.asarray(sq.mean(axis=0), dtype=np.float64).ravel()
    var = (mean_sq - mean**2) * (n / max(n - 1, 1))
    return mean, np.maximum(var, 0.0)


def _cut_codes(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-width bin codes matching ``pd.cut(values, n_bins)`` (right-closed)."""
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        lo, hi = lo - 0.001 * abs(lo or 1.0), hi + 0.001 * abs(hi or 1.0)
        edges = np.linspace(lo, hi, n_bins + 1)
    else:
        edges = np.linspace(lo, hi, n_bins + 1)
        edges[0] -= (hi - lo) * 0.001
    codes = np.searchsorted(edges, values, side="left") - 1
    return np.clip(codes, 0, n_bins - 1)


def select_hvgs(
    x_lognorm: sp.spmatrix,
    var_names: pd.Index | list[str],
    n_top_genes: int = 2000,
    n_bins: int = 20,
) -> pd.DataFrame:
    """Seurat-style HVGs on log1p-normalized data.

    Mirrors ``sc.pp.highly_variable_genes(flavor="seurat", n_top_genes=...)``: dispersion
    = var/mean of ``expm1(X)``; genes are binned into ``n_bins`` equal-width bins of
    ``log1p(mean)`` and dispersions z-scored within each bin. The ``n_top_genes`` genes
    with the largest normalized dispersion are flagged; ``highly_variable_rank`` is
    0 for the most variable gene, ascending, and NaN for non-HVGs.

    Raises ``ValueError`` (never fabricates a ranking) if no gene has a finite
    normalized dispersion.
    """
    if n_top_genes < 1:
        raise ValueError("n_top_genes must be >= 1")
    x = sp.csr_matrix(x_lognorm, dtype=np.float32, copy=True)
    if x.nnz and x.data.min() < 0:
        raise NotRawCountsError("select_hvgs expects log1p-normalized (non-negative) data.")
    np.expm1(x.data, out=x.data)
    mean, var = _sparse_mean_var(x)

    mean_safe = np.where(mean == 0, 1e-12, mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = var / mean_safe
        dispersion = np.where(dispersion == 0, np.nan, dispersion)
        dispersion = np.log(dispersion)
    log_mean = np.log1p(mean)

    codes = _cut_codes(log_mean, n_bins)
    valid = np.isfinite(dispersion)
    counts = np.bincount(codes[valid], minlength=n_bins).astype(np.float64)
    sums = np.bincount(codes[valid], weights=dispersion[valid], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_mean = sums / counts
        dev = np.where(valid, dispersion - bin_mean[codes], 0.0)
        bin_ss = np.bincount(codes, weights=dev**2, minlength=n_bins)
        bin_std = np.sqrt(bin_ss / (counts - 1))
    # scanpy quirk: single-gene bins get std := mean and mean := 0 (keeps them comparable)
    single = counts == 1
    bin_std = np.where(single, bin_mean, bin_std)
    bin_mean = np.where(single, 0.0, bin_mean)
    with np.errstate(invalid="ignore", divide="ignore"):
        disp_norm = (dispersion - bin_mean[codes]) / bin_std[codes]
    disp_norm = np.where(np.isfinite(disp_norm), disp_norm, np.nan)

    finite = np.flatnonzero(np.isfinite(disp_norm))
    if finite.size == 0:
        raise ValueError("No gene has a finite normalized dispersion; cannot rank HVGs.")
    n_select = min(n_top_genes, finite.size)
    order = finite[np.argsort(-disp_norm[finite], kind="stable")][:n_select]
    rank = np.full(len(mean), np.nan)
    rank[order] = np.arange(n_select, dtype=np.float64)

    return pd.DataFrame(
        {
            "means": log_mean,
            "dispersions": dispersion,
            "dispersions_norm": disp_norm,
            "highly_variable": ~np.isnan(rank),
            "highly_variable_rank": rank,
        },
        index=pd.Index([str(g) for g in var_names], dtype=object),
    )


def top_hvg_names(hvg_table: pd.DataFrame, n: int | None = None) -> list[str]:
    """HVG gene names ordered by ``highly_variable_rank`` (most variable first)."""
    ranked = hvg_table.loc[hvg_table["highly_variable"], "highly_variable_rank"]
    names = ranked.sort_values(kind="stable").index.tolist()
    return names if n is None else names[:n]
