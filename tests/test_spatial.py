from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from spatial_analyser.spatial import (
    build_spatial_graph,
    compute_morans_i,
    compute_neighborhood_enrichment,
)


def hex_grid(n_rows: int = 30, n_cols: int = 30, spacing: float = 100.0) -> np.ndarray:
    """Visium-like hexagonal lattice (offset rows)."""
    rows, cols = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    x = cols * spacing + (rows % 2) * spacing / 2
    y = rows * spacing * np.sqrt(3) / 2
    return np.column_stack([x.ravel(), y.ravel()])


def _degrees(adj: sp.csr_matrix) -> np.ndarray:
    return np.diff(adj.indptr)


def test_grid_graph_hex_and_square():
    hexes = hex_grid(10, 10)
    adj = build_spatial_graph(hexes, "grid")
    assert (adj != adj.T).nnz == 0 and adj.diagonal().sum() == 0
    deg = _degrees(adj).reshape(10, 10)
    assert (deg[1:-1, 1:-1] == 6).all() and deg.max() == 6
    square = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(8.0), np.arange(8.0))])
    sq_deg = _degrees(build_spatial_graph(square, "grid")).reshape(8, 8)
    assert (sq_deg[1:-1, 1:-1] == 4).all()


def test_generic_knn_and_radius():
    pts = np.random.default_rng(0).random((200, 2))
    adj = build_spatial_graph(pts, "generic", n_neighbors=5)
    assert (adj != adj.T).nnz == 0
    assert _degrees(adj).min() >= 5 and set(np.unique(adj.data)) == {1.0}
    rad = build_spatial_graph(pts, "generic", radius=0.05)
    assert (rad != rad.T).nnz == 0
    with pytest.raises(ValueError):
        build_spatial_graph(pts, "visium")


def _brute_moran(x: np.ndarray, w: np.ndarray) -> float:
    z = x - x.mean()
    return len(x) / w.sum() * (z @ w @ z) / (z @ z)


@pytest.fixture(scope="module")
def spatial_genes():
    coords = hex_grid(30, 30)
    rng = np.random.default_rng(0)
    n = coords.shape[0]
    gradient = coords[:, 0] / coords[:, 0].max() * 4 + rng.normal(0, 0.3, n)
    noise = rng.normal(2, 1, n)
    sparse_noise = rng.poisson(0.3, n).astype(float)
    constant = np.full(n, 1.5)
    x = np.clip(np.column_stack([gradient, noise, sparse_noise, constant]), 0, None)
    adj = build_spatial_graph(coords, "grid")
    return coords, sp.csr_matrix(x), ["gradient", "noise", "sparse_noise", "constant"], adj


def test_morans_i_gradient_vs_noise(spatial_genes):
    _, x, names, adj = spatial_genes
    table = compute_morans_i(x, names, names, adj)
    assert table.index[0] == "gradient"
    assert table.loc["gradient", "I"] > 0.5
    assert abs(table.loc["noise", "I"]) < 0.1 and abs(table.loc["sparse_noise", "I"]) < 0.1
    assert table.loc["gradient", "pval_norm_fdr_bh"] < 1e-10
    assert table.loc["noise", "pval_norm"] > 0.001
    assert np.isnan(table.loc["constant", "I"]) and table.index[-1] == "constant"
    assert table.loc["gradient", "expected_I"] == pytest.approx(-1 / (x.shape[0] - 1))


def test_morans_i_matches_dense_formula(spatial_genes):
    _, x, names, adj = spatial_genes
    dense_w = adj.toarray().astype(np.float64)
    dense_w = dense_w / dense_w.sum(axis=1, keepdims=True)
    table = compute_morans_i(x, names, ["gradient", "noise"], adj)
    for j, gene in enumerate(["gradient", "noise"]):
        expected = _brute_moran(x.toarray()[:, j], dense_w)
        assert table.loc[gene, "I"] == pytest.approx(expected, rel=1e-9)
    unstd = compute_morans_i(x, names, ["gradient"], adj, row_standardize=False)
    assert unstd.loc["gradient", "I"] == pytest.approx(
        _brute_moran(x.toarray()[:, 0], adj.toarray().astype(np.float64)), rel=1e-9)


def test_morans_i_requires_explicit_genes(spatial_genes):
    _, x, names, adj = spatial_genes
    with pytest.raises(ValueError, match="at least one gene"):
        compute_morans_i(x, names, [], adj)
    with pytest.raises(KeyError):
        compute_morans_i(x, names, ["nope"], adj)


def test_neighborhood_enrichment_segregated_labels():
    coords = hex_grid(20, 20)
    left = coords[:, 0] < np.median(coords[:, 0])
    labels = pd.Categorical(np.where(left, "left", "right"))
    adj = build_spatial_graph(coords, "grid")
    res = compute_neighborhood_enrichment(adj, labels, n_perms=50, random_state=0)
    assert res.categories == ("left", "right")
    assert res.zscore[0, 0] > 10 and res.zscore[1, 1] > 10
    assert res.zscore[0, 1] < -10 and res.zscore[0, 1] == pytest.approx(res.zscore[1, 0])
    assert res.counts[0, 1] == res.counts[1, 0]
    # random labels: no enrichment
    rand = pd.Categorical(np.random.default_rng(1).choice(["a", "b", "c"], size=len(coords)))
    null = compute_neighborhood_enrichment(adj, rand, n_perms=50, random_state=0)
    assert np.nanmax(np.abs(null.zscore)) < 4
