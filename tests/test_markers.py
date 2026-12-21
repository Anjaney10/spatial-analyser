from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from conftest import planted_clusters
from scipy.stats import mannwhitneyu

from spatial_analyser.markers import (
    MAX_DENSE_ELEMENTS,
    _block_size,
    _tie_sums,
    benjamini_hochberg,
    compute_marker_genes,
    top_markers,
)
from spatial_analyser.preprocess import normalize_and_log1p


@pytest.fixture(scope="module")
def planted():
    counts, truth, markers = planted_clusters(n_clusters=3, cells_per_cluster=60, n_genes=90,
                                              n_markers=8)
    x = normalize_and_log1p(counts)
    names = [f"g{j}" for j in range(counts.shape[1])]
    labels = pd.Categorical([f"cl{t}" for t in truth])
    return x, names, labels, markers


def test_matches_scipy_mannwhitneyu(planted):
    x, names, labels, _ = planted
    table = compute_marker_genes(x, names, labels).set_index(["group", "gene"])
    dense = x.toarray()
    for group in ("cl0", "cl2"):
        inside = np.asarray(labels) == group
        for j in (0, 5, 20, 47, 89):
            ref = mannwhitneyu(dense[inside, j], dense[~inside, j], alternative="two-sided",
                               method="asymptotic", use_continuity=False)
            # float32 input: compare on log scale (p reaches ~1e-27 in the planted genes)
            got = table.loc[(group, f"g{j}"), "pval"]
            assert np.log10(got) == pytest.approx(np.log10(ref.pvalue), rel=1e-6, abs=1e-9)


def test_planted_markers_recovered(planted):
    x, names, labels, markers = planted
    table = compute_marker_genes(x, names, labels)
    top = top_markers(table, n=8)
    for c, genes in markers.items():
        found = set(top.loc[top["group"] == f"cl{c}", "gene"])
        assert found == {f"g{j}" for j in genes}
    best = table[(table["group"] == "cl0") & (table["rank"] == 0)].iloc[0]
    assert best["log2_fold_change"] > 1 and best["padj"] < 1e-10
    assert best["pct_in_cluster"] > 0.9 and best["pct_out_cluster"] < best["pct_in_cluster"]


def test_effect_size_columns(planted):
    x, names, labels, _ = planted
    table = compute_marker_genes(x, names, labels).set_index(["group", "gene"])
    dense = x.toarray()
    inside = np.asarray(labels) == "cl1"
    j = 10
    row = table.loc[("cl1", f"g{j}")]
    mean_in, mean_out = dense[inside, j].mean(), dense[~inside, j].mean()
    assert row["mean_in"] == pytest.approx(mean_in, rel=1e-5)
    assert row["log2_fold_change"] == pytest.approx(
        np.log2((np.expm1(mean_in) + 1e-9) / (np.expm1(mean_out) + 1e-9)), rel=1e-5)
    assert row["pct_in_cluster"] == pytest.approx((dense[inside, j] > 0).mean())
    assert row["pct_out_cluster"] == pytest.approx((dense[~inside, j] > 0).mean())


def test_block_size_invariance(planted):
    x, names, labels, _ = planted
    a = compute_marker_genes(x, names, labels, max_block_genes=7)
    b = compute_marker_genes(x, names, labels, max_block_genes=256)
    pd.testing.assert_frame_equal(a, b)


def test_block_size_respects_dense_limit():
    for n_obs in (100, 2_700, 8_000, 50_000):
        b = _block_size(n_obs, 256)
        assert 1 <= b <= 256 and n_obs * b <= max(MAX_DENSE_ELEMENTS, n_obs)
        assert n_obs * b < 2_000_000 or b == 1


def test_tie_sums():
    block = np.array([[0, 1], [0, 2], [0, 2], [3, 2]], dtype=float)
    # col0: one tie of 3 -> 27-3 = 24; col1: one tie of 3 -> 24
    np.testing.assert_allclose(_tie_sums(block), [24.0, 24.0])
    assert _tie_sums(np.arange(5.0)[:, None])[0] == 0.0


def test_benjamini_hochberg():
    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
    # manual: sorted 0.01,0.03,0.04,0.2 -> 0.04,0.06,0.0533,0.2 -> cummin from end
    expected = np.array([0.04, 0.05333333, 0.05333333, 0.2, np.nan])
    np.testing.assert_allclose(benjamini_hochberg(p), expected, rtol=1e-6)


def test_small_groups_skipped_and_constant_genes():
    x = sp.csr_matrix(np.array([[1.0, 0], [2.0, 0], [0.5, 0], [3.0, 0], [0.1, 0]]))
    labels = ["a", "a", "b", "b", "single"]
    table = compute_marker_genes(x, ["v", "zero"], labels)
    assert table.attrs["skipped_groups"] == ["single"]
    zero = table[table["gene"] == "zero"]
    assert (zero["score"] == 0).all() and (zero["pval"] == 1).all()
    with pytest.raises(ValueError, match="non-negative"):
        compute_marker_genes(sp.csr_matrix(np.array([[-1.0], [1.0]])), ["g"], ["a", "b"])
