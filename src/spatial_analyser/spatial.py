"""Spatial neighbour graphs, Moran's I and neighbourhood enrichment (squidpy-free).

* Graph: ``cKDTree``. ``"grid"`` connects spots within 1.25x the median nearest-neighbour
  spacing (6 neighbours on a Visium hex grid, 4 on a square grid); ``"generic"`` uses
  k nearest neighbours (or a radius), union-symmetrized.
* Moran's I: fully sparse (no densification) with a row-standardized weight matrix and
  the analytical variance under the normality assumption, matching
  ``sq.gr.spatial_autocorr(mode="moran", n_perms=None)``: ``pval_norm`` is one-tailed
  (``norm.sf(|z|)``) and ``pval_norm_fdr_bh`` is the BH-adjusted p-value.
* Neighbourhood enrichment: permutation z-scores of category-pair edge counts, as
  ``sq.gr.nhood_enrichment``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import norm

from spatial_analyser.markers import benjamini_hochberg

GRID_TOLERANCE = 1.25


def build_spatial_graph(
    coords: np.ndarray,
    coord_type: Literal["grid", "generic"] = "grid",
    n_neighbors: int = 6,
    radius: float | None = None,
) -> sp.csr_matrix:
    """Binary, symmetric spatial adjacency (float32 CSR, no self-loops)."""
    xy = np.asarray(coords, dtype=np.float64)
    n = xy.shape[0]
    if xy.ndim != 2 or n < 2:
        raise ValueError("coords must be an (n_obs >= 2, d) array")
    tree = cKDTree(xy)
    if coord_type == "grid":
        nn_dist, _ = tree.query(xy, k=2)
        spacing = float(np.median(nn_dist[:, 1]))
        if spacing <= 0:
            raise ValueError("duplicate coordinates: cannot infer grid spacing")
        pairs = tree.query_pairs(r=spacing * GRID_TOLERANCE, output_type="ndarray")
    elif coord_type == "generic" and radius is not None:
        pairs = tree.query_pairs(r=radius, output_type="ndarray")
    elif coord_type == "generic":
        k = min(n_neighbors, n - 1)
        _, idx = tree.query(xy, k=k + 1)
        rows = np.repeat(np.arange(n), k + 1)
        cols = idx.ravel()
        keep = rows != cols
        pairs = np.column_stack([rows[keep], cols[keep]])
    else:
        raise ValueError(f"unknown coord_type {coord_type!r}")
    if pairs.size == 0:
        return sp.csr_matrix((n, n), dtype=np.float32)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    adj = sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n, n))
    adj.data[:] = 1.0  # duplicates from union-symmetrization collapse to 1
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


def _row_standardize(adjacency: sp.spmatrix) -> sp.csr_matrix:
    w = sp.csr_matrix(adjacency, dtype=np.float64)
    row_sum = np.asarray(w.sum(axis=1)).ravel()
    inv = np.divide(1.0, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
    return sp.csr_matrix(sp.diags(inv) @ w)


def compute_morans_i(
    x_expr: sp.spmatrix,
    var_names: pd.Index | list[str],
    genes: list[str] | pd.Index,
    adjacency: sp.spmatrix,
    row_standardize: bool = True,
) -> pd.DataFrame:
    """Moran's I for the given ``genes`` (e.g. top HVGs), sorted by ``I`` descending.

    Columns: ``I, expected_I, var_norm, z_score, pval_norm, pval_norm_fdr_bh``. Constant
    genes have undefined I and are reported as NaN (not dropped, not faked).
    """
    genes = [str(g) for g in genes]
    if not genes:
        raise ValueError("Select at least one gene (e.g. the top HVGs) for Moran's I.")
    position = {str(g): i for i, g in enumerate(var_names)}
    missing = [g for g in genes if g not in position]
    if missing:
        raise KeyError(f"genes not in dataset: {missing[:5]}")
    n = x_expr.shape[0]
    if adjacency.shape != (n, n):
        raise ValueError("adjacency shape does not match the number of observations")

    w = _row_standardize(adjacency) if row_standardize else sp.csr_matrix(adjacency,
                                                                         dtype=np.float64)
    s0 = float(w.sum())
    if s0 == 0:
        raise ValueError("spatial graph has no edges")
    w_sym = w + w.T
    s1 = 0.5 * float(w_sym.multiply(w_sym).sum())
    row_sum = np.asarray(w.sum(axis=1)).ravel()
    col_sum = np.asarray(w.sum(axis=0)).ravel()
    s2 = float(((row_sum + col_sum) ** 2).sum())

    xg = sp.csc_matrix(x_expr, dtype=np.float64)[:, [position[g] for g in genes]]
    xg = sp.csr_matrix(xg)
    mean = np.asarray(xg.mean(axis=0)).ravel()
    xwx = np.asarray(xg.multiply(w @ xg).sum(axis=0)).ravel()
    cx = xg.T @ col_sum  # 1^T W x
    rx = xg.T @ row_sum  # x^T W 1
    zwz = xwx - mean * (cx + rx) + mean**2 * s0
    sq = xg.copy()
    sq.data **= 2
    zz = np.asarray(sq.sum(axis=0)).ravel() - n * mean**2

    with np.errstate(divide="ignore", invalid="ignore"):
        moran = np.where(zz > 1e-12, (n / s0) * zwz / zz, np.nan)
    expected = -1.0 / (n - 1)
    var_norm = (n**2 * s1 - n * s2 + 3 * s0**2) / ((n**2 - 1) * s0**2) - expected**2
    z = (moran - expected) / np.sqrt(var_norm)
    pval = norm.sf(np.abs(z))
    table = pd.DataFrame(
        {
            "I": moran,
            "expected_I": expected,
            "var_norm": var_norm,
            "z_score": z,
            "pval_norm": pval,
            "pval_norm_fdr_bh": benjamini_hochberg(pval),
        },
        index=pd.Index(genes, dtype=object),
    )
    return table.sort_values("I", ascending=False, kind="stable", na_position="last")


@dataclass(frozen=True, eq=False)
class NhoodEnrichment:
    zscore: np.ndarray  # (k, k); NaN where permutations have zero variance
    counts: np.ndarray  # (k, k) observed edge counts between categories
    categories: tuple[str, ...]


def compute_neighborhood_enrichment(
    adjacency: sp.spmatrix,
    labels: pd.Categorical | pd.Series | np.ndarray | list,
    n_perms: int = 100,
    random_state: int = 0,
) -> NhoodEnrichment:
    """Permutation z-scores of how often category pairs are spatial neighbours."""
    a = sp.csr_matrix(adjacency, dtype=np.float64)
    a.data[:] = 1.0
    cat = pd.Categorical(labels)
    if len(cat) != a.shape[0]:
        raise ValueError("labels length does not match the adjacency")
    if (cat.codes < 0).any():
        raise ValueError("labels contain missing values")
    k = len(cat.categories)
    n = len(cat)
    if n_perms < 2:
        raise ValueError("n_perms must be >= 2")

    def pair_counts(codes: np.ndarray) -> np.ndarray:
        onehot = sp.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, k))
        return np.asarray((onehot.T @ a @ onehot).todense())

    observed = pair_counts(cat.codes)
    rng = np.random.default_rng(random_state)
    perms = np.stack([pair_counts(rng.permutation(cat.codes)) for _ in range(n_perms)])
    mean, std = perms.mean(axis=0), perms.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, (observed - mean) / std, np.nan)
    return NhoodEnrichment(zscore=z, counts=observed,
                           categories=tuple(str(c) for c in cat.categories))
