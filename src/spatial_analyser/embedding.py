"""PCA, kNN graph, Leiden clustering and 2D embeddings (no umap-learn / leidenalg).

* PCA: randomized SVD (Halko et al.) with *implicit* mean-centering, so the sparse
  log-normalized matrix is never densified. ``explained_variance_ratio`` matches
  ``sklearn.decomposition.PCA``.
* kNN: exact cosine neighbours on the PCA space with an adaptive exponential kernel,
  symmetrized by fuzzy union (``a + b - a*b``), similar in spirit to scanpy's UMAP
  connectivities.
* Leiden: ``igraph.Graph.community_leiden(objective_function="modularity")``, matching
  ``sc.tl.leiden(flavor="igraph", n_iterations=2)``; labels "0", "1", ... by size.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import igraph
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import qr, svd
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from spatial_analyser.models import EmbeddingMethod, SpatialDataset

PRECOMPUTED_UMAP_CAPTION = (
    "Precomputed UMAP shipped with the dataset (computed on the full, unfiltered data). "
    "It does NOT change when you move the Pipeline Lab sliders; filtered-out cells are hidden."
)


# --------------------------------------------------------------------------------------
# PCA
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class PCAResult:
    x_pca: np.ndarray  # (n_obs, n_comps) scores
    components: np.ndarray  # (n_comps, n_genes_used) loadings
    explained_variance: np.ndarray  # (n_comps,)
    explained_variance_ratio: np.ndarray  # (n_comps,)
    gene_mask: np.ndarray  # (n_vars,) genes used


def compute_pca(
    x: sp.spmatrix | np.ndarray,
    n_comps: int = 50,
    gene_mask: np.ndarray | None = None,
    random_state: int = 0,
    n_oversamples: int = 10,
    n_power_iter: int = 7,
) -> PCAResult:
    """Randomized PCA of ``x`` (cells x genes) restricted to ``gene_mask`` (e.g. HVGs)."""
    x = sp.csr_matrix(x, dtype=np.float64)
    n_vars_total = x.shape[1]
    mask = np.ones(n_vars_total, dtype=bool) if gene_mask is None else np.asarray(gene_mask)
    if mask.dtype != bool or mask.shape != (n_vars_total,):
        raise ValueError("gene_mask must be a boolean array over all genes")
    x = sp.csr_matrix(x[:, np.flatnonzero(mask)])
    n, p = x.shape
    k = min(n_comps, n - 1, p)
    if k < 1:
        raise ValueError(f"PCA needs at least 2 cells and 1 gene, got shape {x.shape}")

    mu = np.asarray(x.mean(axis=0)).ravel()

    def matmat(q: np.ndarray) -> np.ndarray:  # (X - 1 mu^T) @ q
        return x @ q - np.outer(np.ones(n), mu @ q)

    def rmatmat(q: np.ndarray) -> np.ndarray:  # (X - 1 mu^T)^T @ q
        return x.T @ q - np.outer(mu, q.sum(axis=0))

    rng = np.random.default_rng(random_state)
    n_random = min(k + n_oversamples, min(n, p))
    y = matmat(rng.standard_normal((p, n_random)))
    for _ in range(n_power_iter):
        q, _ = qr(y, mode="economic")
        z, _ = qr(rmatmat(q), mode="economic")
        y = matmat(z)
    q, _ = qr(y, mode="economic")
    u_small, s, vt = svd(rmatmat(q).T, full_matrices=False)
    u = (q @ u_small)[:, :k]
    s, vt = s[:k], vt[:k]
    # deterministic signs (sklearn's svd_flip on U)
    signs = np.sign(u[np.argmax(np.abs(u), axis=0), np.arange(k)])
    signs[signs == 0] = 1.0
    u, vt = u * signs, vt * signs[:, None]

    explained = s**2 / (n - 1)
    sq = x.copy()
    sq.data **= 2
    total_var = float(((np.asarray(sq.sum(axis=0)).ravel() - n * mu**2) / (n - 1)).sum())
    ratio = explained / total_var if total_var > 0 else np.zeros_like(explained)
    return PCAResult(
        x_pca=(u * s).astype(np.float32),
        components=vt.astype(np.float32),
        explained_variance=explained,
        explained_variance_ratio=ratio,
        gene_mask=mask.copy(),
    )


# --------------------------------------------------------------------------------------
# kNN graph
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class KNNGraph:
    connectivities: sp.csr_matrix  # symmetric weights in (0, 1]
    distances: sp.csr_matrix  # directed kNN cosine distances (row i -> its neighbours)
    indices: np.ndarray  # (n_obs, k) neighbour indices
    n_neighbors: int


def build_knn_graph(
    x_pca: np.ndarray, n_neighbors: int = 15, n_pcs: int | None = None
) -> KNNGraph:
    """Exact cosine kNN graph with symmetric adaptive-kernel weights."""
    x = np.asarray(x_pca, dtype=np.float64)
    if n_pcs is not None:
        x = x[:, :n_pcs]
    n = x.shape[0]
    if n < 2:
        raise ValueError("kNN graph needs at least 2 cells")
    k = min(n_neighbors, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(x)
    dist, idx = nn.kneighbors(x)
    # drop self-matches robustly (duplicates may push "self" out of column 0)
    is_self = idx == np.arange(n)[:, None]
    order = np.argsort(is_self, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1)[:, :k]
    dist = np.maximum(np.take_along_axis(dist, order, axis=1)[:, :k], 0.0)

    d_min = dist[:, :1]
    scale = np.maximum(dist.mean(axis=1, keepdims=True) - d_min, 1e-12)
    weights = np.exp(-(dist - d_min) / scale)

    rows = np.repeat(np.arange(n), k)
    directed = sp.csr_matrix((weights.ravel(), (rows, idx.ravel())), shape=(n, n))
    transpose = directed.T.tocsr()
    conn = (directed + transpose - directed.multiply(transpose)).tocsr()
    conn.setdiag(0)
    conn.eliminate_zeros()
    distances = sp.csr_matrix((dist.ravel(), (rows, idx.ravel())), shape=(n, n))
    return KNNGraph(connectivities=conn, distances=distances, indices=idx, n_neighbors=k)


# --------------------------------------------------------------------------------------
# Leiden
# --------------------------------------------------------------------------------------
def run_leiden(
    connectivities: sp.spmatrix,
    resolution: float = 1.0,
    random_state: int = 0,
    n_iterations: int = 2,
) -> pd.Categorical:
    """Leiden (modularity) on a symmetric weighted graph; clusters "0".."k-1" by size."""
    conn = sp.csr_matrix(connectivities)
    n = conn.shape[0]
    if conn.shape != (n, n):
        raise ValueError("connectivities must be square")
    upper = sp.triu(conn, k=1).tocoo()
    graph = igraph.Graph(n=n, edges=np.column_stack([upper.row, upper.col]).tolist(),
                         directed=False)
    graph.es["weight"] = upper.data.astype(float).tolist()

    igraph.set_random_number_generator(random.Random(random_state))
    try:
        partition = graph.community_leiden(
            objective_function="modularity",
            weights="weight",
            resolution=resolution,
            n_iterations=n_iterations,
        )
    finally:
        igraph.set_random_number_generator(random)

    membership = np.asarray(partition.membership)
    sizes = np.bincount(membership)
    order = np.argsort(-sizes, kind="stable")
    relabel = np.empty_like(order)
    relabel[order] = np.arange(order.size)
    labels = relabel[membership]
    categories = [str(i) for i in range(order.size)]
    return pd.Categorical.from_codes(labels, categories=categories)


# --------------------------------------------------------------------------------------
# 2D embeddings
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Embedding2D:
    coords: np.ndarray  # (n_obs, 2)
    method: EmbeddingMethod
    axis_labels: tuple[str, str]
    caption: str = ""


def compute_2d_embedding(
    method: EmbeddingMethod | Literal["pca", "tsne", "precomputed_umap"],
    x_pca: np.ndarray | None = None,
    dataset: SpatialDataset | None = None,
    random_state: int = 0,
    perplexity: float = 30.0,
    max_iter: int = 500,
) -> Embedding2D:
    """2D coordinates for plotting.

    * ``"pca"``: first two principal components (instant).
    * ``"tsne"``: Barnes-Hut t-SNE on ``x_pca`` (seconds locally, slower in WASM).
    * ``"precomputed_umap"``: ``dataset.obsm["X_umap"]``; does not reflect live changes.
    """
    if method == "pca":
        if x_pca is None or x_pca.shape[1] < 2:
            raise ValueError("'pca' embedding needs x_pca with >= 2 components")
        return Embedding2D(np.asarray(x_pca[:, :2], dtype=np.float32), "pca", ("PC1", "PC2"))
    if method == "tsne":
        if x_pca is None:
            raise ValueError("'tsne' embedding needs x_pca")
        n = x_pca.shape[0]
        if n < 5:
            raise ValueError("t-SNE needs at least 5 cells")
        tsne = TSNE(
            n_components=2,
            perplexity=min(perplexity, (n - 1) / 3.0),
            init="pca",
            learning_rate="auto",
            max_iter=max_iter,
            random_state=random_state,
        )
        coords = tsne.fit_transform(np.asarray(x_pca, dtype=np.float64))
        return Embedding2D(coords.astype(np.float32), "tsne", ("tSNE1", "tSNE2"))
    if method == "precomputed_umap":
        if dataset is None or "X_umap" not in dataset.obsm:
            raise ValueError("This dataset has no precomputed UMAP (obsm['X_umap']).")
        coords = np.asarray(dataset.obsm["X_umap"][:, :2], dtype=np.float32)
        return Embedding2D(coords, "precomputed_umap", ("UMAP1", "UMAP2"),
                           PRECOMPUTED_UMAP_CAPTION)
    raise ValueError(f"unknown embedding method {method!r}")
