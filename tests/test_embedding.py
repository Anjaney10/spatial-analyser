from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import make_dataset, planted_clusters
from sklearn.metrics import adjusted_rand_score

from spatial_analyser.embedding import (
    PRECOMPUTED_UMAP_CAPTION,
    build_knn_graph,
    compute_2d_embedding,
    compute_pca,
    run_leiden,
)
from spatial_analyser.preprocess import normalize_and_log1p, select_hvgs


def _lowrank(n=300, p=80, rank=5, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scales = np.array([10.0, 7.0, 5.0, 3.0, 2.0])[:rank]
    signal = (rng.standard_normal((n, rank)) * scales) @ rng.standard_normal((rank, p))
    return np.abs(signal + rng.standard_normal((n, p)) * 0.5)  # non-negative like counts


def test_pca_matches_dense_svd():
    x = _lowrank()
    res = compute_pca(sp.csr_matrix(x), n_comps=10, random_state=0)
    centered = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    ratio = s**2 / (s**2).sum()
    np.testing.assert_allclose(res.explained_variance_ratio[:5], ratio[:5], rtol=1e-4)
    for i in range(5):  # same components up to sign
        corr = abs(np.dot(res.components[i], vt[i]))
        assert corr > 0.999
    assert res.x_pca.shape == (300, 10) and res.x_pca.dtype == np.float32
    assert res.explained_variance_ratio.sum() <= 1.0 + 1e-9


def test_pca_gene_mask_and_determinism():
    x = sp.csr_matrix(_lowrank())
    mask = np.zeros(80, dtype=bool)
    mask[:30] = True
    a = compute_pca(x, n_comps=5, gene_mask=mask, random_state=1)
    b = compute_pca(x, n_comps=5, gene_mask=mask, random_state=1)
    assert a.components.shape == (5, 30)
    np.testing.assert_array_equal(a.x_pca, b.x_pca)
    with pytest.raises(ValueError):
        compute_pca(x, gene_mask=np.ones(3, dtype=bool))


def test_knn_graph_symmetric_weights():
    x = _lowrank()[:, :10]
    knn = build_knn_graph(x, n_neighbors=10)
    conn = knn.connectivities
    assert (abs(conn - conn.T) > 1e-12).nnz == 0
    assert conn.diagonal().sum() == 0
    assert conn.data.min() > 0 and conn.data.max() <= 1.0 + 1e-12
    assert (np.diff(conn.indptr) >= 10).all()  # union keeps every directed edge
    assert knn.indices.shape == (300, 10)
    assert not (knn.indices == np.arange(300)[:, None]).any()


def test_knn_handles_duplicate_points():
    x = np.vstack([np.ones((5, 3)), np.random.default_rng(0).random((20, 3))])
    knn = build_knn_graph(x, n_neighbors=4)
    assert not (knn.indices == np.arange(25)[:, None]).any()


def test_leiden_recovers_planted_clusters():
    counts, truth, _ = planted_clusters()
    x = normalize_and_log1p(counts)
    hvg = select_hvgs(x, [f"g{j}" for j in range(counts.shape[1])], n_top_genes=80)
    pca = compute_pca(x, n_comps=15, gene_mask=hvg["highly_variable"].to_numpy())
    knn = build_knn_graph(pca.x_pca, n_neighbors=15)
    labels = run_leiden(knn.connectivities, resolution=0.5, random_state=0)
    assert adjusted_rand_score(truth, labels.codes) > 0.9
    sizes = np.bincount(labels.codes)
    assert list(labels.categories) == [str(i) for i in range(len(sizes))]
    assert (np.diff(sizes) <= 0).all()  # "0" is the largest cluster
    again = run_leiden(knn.connectivities, resolution=0.5, random_state=0)
    np.testing.assert_array_equal(labels.codes, again.codes)


def test_2d_embeddings():
    x = _lowrank(n=60)[:, :10]
    pca = compute_2d_embedding("pca", x_pca=x)
    assert pca.coords.shape == (60, 2) and pca.axis_labels == ("PC1", "PC2")
    tsne = compute_2d_embedding("tsne", x_pca=x, max_iter=250, random_state=0)
    assert tsne.coords.shape == (60, 2) and np.isfinite(tsne.coords).all()

    counts, _, _ = planted_clusters(n_clusters=2, cells_per_cluster=10, n_genes=20,
                                    n_markers=3)
    no_umap = make_dataset(counts)
    with pytest.raises(ValueError, match="no precomputed UMAP"):
        compute_2d_embedding("precomputed_umap", dataset=no_umap)
    umap = np.random.default_rng(0).random((20, 2))
    ds = make_dataset(counts, obsm={"X_umap": umap})
    emb = compute_2d_embedding("precomputed_umap", dataset=ds)
    np.testing.assert_allclose(emb.coords, umap, rtol=1e-6)
    assert emb.caption == PRECOMPUTED_UMAP_CAPTION and "does NOT change" in emb.caption
    with pytest.raises(ValueError):
        compute_2d_embedding("umap", x_pca=x)
