from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from conftest import make_dataset, planted_clusters

from spatial_analyser.preprocess import (
    NotRawCountsError,
    _cut_codes,
    compute_qc_metrics,
    filter_dataset,
    mt_gene_mask,
    normalize_and_log1p,
    normalize_dataset,
    select_hvgs,
    subset_dataset,
    top_hvg_names,
)


def _toy_counts() -> tuple[sp.csr_matrix, list[str]]:
    dense = np.array(
        [
            [10, 0, 5, 5, 0],  # 3 genes, 20 counts, 25% MT (MT-A)... see names below
            [0, 0, 1, 0, 0],  # 1 gene, 1 count
            [2, 2, 2, 2, 2],  # 5 genes, 10 counts
            [0, 0, 0, 0, 0],  # empty cell
        ],
        dtype=np.float32,
    )
    return sp.csr_matrix(dense), ["MT-CO1", "mt-Nd1", "GeneA", "GeneB", "XMT-1"]


def test_mt_regex():
    mask = mt_gene_mask(["MT-CO1", "mt-Nd1", "Mt-Co1", "XMT-1", "GENE", "MTOR"])
    assert mask.tolist() == [True, True, False, False, False, False]


def test_qc_metrics_raw_counts():
    counts, names = _toy_counts()
    qc = compute_qc_metrics(make_dataset(counts, names))
    assert qc.from_raw_counts and qc.n_mt_genes == 2
    np.testing.assert_array_equal(qc.cell["total_counts"], [20, 1, 10, 0])
    np.testing.assert_array_equal(qc.cell["n_genes_by_counts"], [3, 1, 5, 0])
    np.testing.assert_allclose(qc.cell["pct_counts_mt"], [50.0, 0.0, 40.0, 0.0])
    np.testing.assert_array_equal(qc.gene["n_cells_by_counts"], [2, 1, 3, 2, 1])
    assert qc.gene["mt"].tolist() == [True, True, False, False, False]


def test_qc_metrics_without_counts_are_nan_not_faked():
    counts, names = _toy_counts()
    ds = make_dataset(normalize_and_log1p(counts), names, counts_status="log_normalized")
    qc = compute_qc_metrics(ds)
    assert not qc.from_raw_counts
    assert qc.cell["total_counts"].isna().all() and qc.cell["pct_counts_mt"].isna().all()
    np.testing.assert_array_equal(qc.cell["n_genes_by_counts"], [3, 1, 5, 0])


def test_qc_rejects_scaled():
    ds = make_dataset(sp.csr_matrix(np.array([[-1.0, 2.0]])), counts_status="scaled_or_negative")
    with pytest.raises(NotRawCountsError):
        compute_qc_metrics(ds)


def test_filter_dataset_and_immutability():
    counts, names = _toy_counts()
    obsm = {"X_umap": np.arange(8, dtype=float).reshape(4, 2)}
    ds = make_dataset(counts, names, obsm=obsm)
    result = filter_dataset(ds, min_genes=2, min_cells=1, max_pct_mt=45.0)
    # cell0 (50% MT) and cells 1/3 (<2 genes) removed -> only cell2 remains
    assert result.cell_mask.tolist() == [False, False, True, False]
    assert result.n_cells_removed == 3 and result.dataset.n_obs == 1
    # with one cell left, no gene is detected in >= 2 cells -> error is explicit
    with pytest.raises(ValueError, match="every gene"):
        filter_dataset(ds, min_genes=2, min_cells=2, max_pct_mt=45.0)
    loose = filter_dataset(ds, min_genes=1, min_cells=2, max_pct_mt=None)
    assert loose.cell_mask.tolist() == [True, True, True, False]
    assert loose.gene_mask.tolist() == [True, False, True, True, False]
    out = loose.dataset
    assert out.x_counts.shape == (3, 3) and out.x_expr.shape == (3, 3)
    np.testing.assert_array_equal(out.obsm["X_umap"], obsm["X_umap"][:3])
    assert list(out.var.index) == ["MT-CO1", "GeneA", "GeneB"]
    # the input dataset is untouched
    assert ds.x_counts.shape == (4, 5) and ds.n_obs == 4


def test_filter_everything_raises():
    counts, names = _toy_counts()
    with pytest.raises(ValueError, match="every cell"):
        filter_dataset(make_dataset(counts, names), min_genes=100)


def test_subset_filters_gene_indexed_uns_tables():
    counts, names = _toy_counts()
    from dataclasses import replace

    moran = pd.DataFrame({"I": [0.5, 0.2]}, index=["GeneA", "XMT-1"])
    ds = replace(make_dataset(counts, names), uns_tables={"moranI": moran})
    out = subset_dataset(ds, var_mask=np.array([True, True, True, True, False]))
    assert list(out.uns_tables["moranI"].index) == ["GeneA"]


def test_normalize_dataset_guards_non_raw():
    counts, names = _toy_counts()
    raw = make_dataset(counts, names)
    renorm = normalize_dataset(raw, target_sum=100.0)
    row0 = np.expm1(renorm.x_expr.toarray()[0])
    np.testing.assert_allclose(row0.sum(), 100.0, rtol=1e-5)
    lognorm = make_dataset(normalize_and_log1p(counts), names, counts_status="log_normalized")
    with pytest.raises(NotRawCountsError):
        normalize_dataset(lognorm)


def test_normalize_zero_row_stays_zero_and_input_untouched():
    counts, _ = _toy_counts()
    before = counts.toarray().copy()
    out = normalize_and_log1p(counts)
    assert out.dtype == np.float32
    assert out[3].nnz == 0
    np.testing.assert_array_equal(counts.toarray(), before)


def test_cut_codes_match_pandas():
    values = np.random.default_rng(0).gamma(2.0, size=500)
    expected = pd.cut(values, 20).codes
    np.testing.assert_array_equal(_cut_codes(values, 20), expected)


def test_select_hvgs_finds_planted_genes_and_ranks():
    counts, _, markers = planted_clusters()
    x = normalize_and_log1p(counts)
    names = [f"g{j}" for j in range(counts.shape[1])]
    table = select_hvgs(x, names, n_top_genes=60)
    assert table["highly_variable"].sum() == 60
    ranks = table["highly_variable_rank"].dropna().sort_values()
    np.testing.assert_array_equal(ranks.to_numpy(), np.arange(60))  # 0-indexed, ascending
    assert table.loc[~table["highly_variable"], "highly_variable_rank"].isna().all()
    planted = {f"g{j}" for genes in markers.values() for j in genes}
    # planted genes are 30% of all genes; Seurat binning (scanpy-identical, see
    # test_scanpy_parity.py) still flags them far above chance
    assert len(planted & set(top_hvg_names(table))) / 60 >= 0.75
    best = top_hvg_names(table, 1)[0]
    assert table.loc[best, "highly_variable_rank"] == 0
    assert table.loc[best, "dispersions_norm"] == table["dispersions_norm"].max()


def test_select_hvgs_edge_cases():
    counts, _, _ = planted_clusters(n_genes=40, n_markers=5)
    dense = counts.toarray()
    dense[:, 0] = 0  # all-zero gene -> NaN dispersion, never selected
    x = normalize_and_log1p(sp.csr_matrix(dense))
    table = select_hvgs(x, [f"g{j}" for j in range(40)], n_top_genes=1000)
    assert not table.loc["g0", "highly_variable"]
    assert table["highly_variable"].sum() == np.isfinite(table["dispersions_norm"]).sum()
    with pytest.raises(NotRawCountsError):
        select_hvgs(sp.csr_matrix(np.array([[-1.0, 1.0]])), ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        select_hvgs(sp.csr_matrix(np.zeros((5, 3))), ["a", "b", "c"])
