"""One-vs-rest Wilcoxon rank-sum marker genes (vectorized, blockwise, scanpy-compatible).

Matches ``sc.tl.rank_genes_groups(method="wilcoxon", tie_correct=True)``: z-scores from
the normal approximation with tie correction (no continuity correction), two-sided
p-values, Benjamini-Hochberg ``padj`` per group, and
``log2_fold_change = log2((expm1(mean_in) + 1e-9) / (expm1(mean_out) + 1e-9))`` where the
means are of the log1p-normalized expression.

Memory: the matrix is converted to CSC once and densified in column blocks of at most
256 genes and at most ``MAX_DENSE_ELEMENTS`` values, far below the 2M-element limit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm, rankdata

MAX_BLOCK_GENES = 256
MAX_DENSE_ELEMENTS = 1_000_000


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values; NaNs are ignored and stay NaN."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m = finite.size
    if m == 0:
        return out
    order = finite[np.argsort(p[finite], kind="stable")]
    adjusted = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def _tie_sums(block: np.ndarray) -> np.ndarray:
    """Per column, sum over tie groups of (t^3 - t), fully vectorized."""
    n = block.shape[0]
    s = np.sort(block, axis=0)
    pos = np.arange(n)[:, None]
    starts = np.ones_like(s, dtype=bool)
    starts[1:] = s[1:] != s[:-1]
    ends = np.ones_like(s, dtype=bool)
    ends[:-1] = s[1:] != s[:-1]
    run_start = np.maximum.accumulate(np.where(starts, pos, 0), axis=0)
    run_end = np.minimum.accumulate(np.where(ends, pos, n)[::-1], axis=0)[::-1]
    t = (run_end - run_start + 1).astype(np.float64)
    # each run of length t contributes t*(t^2-1) = sum over its t members of (t^2 - 1)
    return (t**2 - 1.0).sum(axis=0)


def _block_size(n_obs: int, max_block_genes: int) -> int:
    return int(max(1, min(max_block_genes, MAX_DENSE_ELEMENTS // max(n_obs, 1))))


def compute_marker_genes(
    x_lognorm: sp.spmatrix,
    var_names: pd.Index | list[str],
    labels: pd.Categorical | pd.Series | np.ndarray | list,
    max_block_genes: int = MAX_BLOCK_GENES,
) -> pd.DataFrame:
    """Long-format marker table for every group vs. all other cells.

    Columns: ``group, gene, rank, score, log2_fold_change, pval, padj, pct_in_cluster,
    pct_out_cluster, mean_in, mean_out``; sorted by group then ``rank`` (0 = strongest,
    by descending z-score). Groups with < 2 cells (or no other cells) are skipped and
    listed in ``df.attrs["skipped_groups"]``.
    """
    x = sp.csr_matrix(x_lognorm, dtype=np.float32)
    n, n_genes = x.shape
    if x.nnz and x.data.min() < 0:
        raise ValueError("Markers need log-normalized (non-negative) expression.")
    genes = np.asarray([str(g) for g in var_names], dtype=object)
    if genes.size != n_genes:
        raise ValueError("var_names length does not match the matrix")

    cat = pd.Categorical(labels)
    if len(cat) != n:
        raise ValueError("labels length does not match the number of cells")
    groups = [str(c) for c in cat.categories]
    codes = cat.codes
    sizes = np.bincount(codes[codes >= 0], minlength=len(groups))
    tested = [g for g, size in enumerate(sizes) if size >= 2 and n - size >= 2]
    skipped = [groups[g] for g in range(len(groups)) if g not in tested]
    if not tested:
        raise ValueError("Need at least one group with >= 2 cells and >= 2 other cells.")

    n_tested = len(tested)
    member = np.zeros((n_tested, n))
    for row, g in enumerate(tested):
        member[row, codes == g] = 1.0
    member_sp = sp.csr_matrix(member)
    n1 = sizes[tested].astype(np.float64)[:, None]
    n2 = n - n1

    # sparse-friendly means and detection rates (no densification)
    group_sum = np.asarray((member_sp @ x).todense(), dtype=np.float64)
    total_sum = np.asarray(x.sum(axis=0), dtype=np.float64).ravel()[None, :]
    detected = x.copy()
    detected.data = (detected.data > 0).astype(np.float32)
    group_det = np.asarray((member_sp @ detected).todense(), dtype=np.float64)
    total_det = np.asarray(detected.sum(axis=0), dtype=np.float64).ravel()[None, :]
    # "rest" statistics are total - group; clip float rounding (~ -1e-8) back to >= 0
    mean_in = group_sum / n1
    mean_out = np.maximum((total_sum - group_sum) / n2, 0.0)
    pct_in = group_det / n1
    pct_out = np.maximum((total_det - group_det) / n2, 0.0)
    log2fc = np.log2((np.expm1(mean_in) + 1e-9) / (np.expm1(mean_out) + 1e-9))

    # Wilcoxon rank sums, blockwise over genes
    xc = sp.csc_matrix(x)
    scores = np.zeros((n_tested, n_genes))
    step = _block_size(n, max_block_genes)
    for start in range(0, n_genes, step):
        stop = min(start + step, n_genes)
        block = xc[:, start:stop].toarray()
        ranks = rankdata(block, axis=0)
        rank_sums = member @ ranks
        tie_corr = 1.0 - _tie_sums(block) / (float(n) ** 3 - n)
        expected = n1 * (n + 1) / 2.0
        variance = n1 * n2 * (n + 1) / 12.0 * tie_corr[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (rank_sums - expected) / np.sqrt(variance)
        scores[:, start:stop] = np.where(variance > 0, z, 0.0)
    pvals = 2.0 * norm.sf(np.abs(scores))

    frames = []
    for row, g in enumerate(tested):
        order = np.argsort(-scores[row], kind="stable")
        frames.append(
            pd.DataFrame(
                {
                    "group": groups[g],
                    "gene": genes[order],
                    "rank": np.arange(n_genes),
                    "score": scores[row, order],
                    "log2_fold_change": log2fc[row, order],
                    "pval": pvals[row, order],
                    "padj": benjamini_hochberg(pvals[row])[order],
                    "pct_in_cluster": pct_in[row, order],
                    "pct_out_cluster": pct_out[row, order],
                    "mean_in": mean_in[row, order],
                    "mean_out": mean_out[row, order],
                }
            )
        )
    result = pd.concat(frames, ignore_index=True)
    result["group"] = pd.Categorical(result["group"], categories=[groups[g] for g in tested])
    result.attrs["skipped_groups"] = skipped
    return result


def top_markers(
    markers: pd.DataFrame,
    n: int = 10,
    max_padj: float | None = 0.05,
    min_log2fc: float | None = 0.0,
) -> pd.DataFrame:
    """Top ``n`` up-regulated markers per group after optional significance filters."""
    keep = np.ones(len(markers), dtype=bool)
    if max_padj is not None:
        keep &= markers["padj"].to_numpy() <= max_padj
    if min_log2fc is not None:
        keep &= markers["log2_fold_change"].to_numpy() > min_log2fc
    filtered = markers.loc[keep]
    return (
        filtered.sort_values(["group", "rank"], kind="stable")
        .groupby("group", observed=True, sort=True)
        .head(n)
        .reset_index(drop=True)
    )
