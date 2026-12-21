"""Fast end-to-end runs of the full compute engine on both curated datasets."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pandas as pd
import pytest
from conftest import CURATED_DIR
from sklearn.metrics import adjusted_rand_score

from spatial_analyser import embedding as em
from spatial_analyser import markers as mk
from spatial_analyser import preprocess as pp
from spatial_analyser import spatial as spx
from spatial_analyser.io import fetch_curated_dataset
from spatial_analyser.models import PipelineParams

MANIFEST = {d["filename"]: d for d in json.loads(
    (CURATED_DIR / "manifest.json").read_text())["datasets"]}
LOW_QUALITY = "Low quality (excluded in reference)"


def run_pipeline(filename: str) -> dict:
    entry = MANIFEST[filename]
    params = PipelineParams(**entry["qc_defaults"])
    ds = asyncio.run(fetch_curated_dataset(filename, CURATED_DIR))
    qc = pp.compute_qc_metrics(ds)
    filtered = pp.filter_dataset(ds, qc, min_genes=params.min_genes,
                                 min_cells=params.min_cells, max_pct_mt=params.max_pct_mt)
    data = pp.normalize_dataset(filtered.dataset, params.target_sum)
    hvg = pp.select_hvgs(data.x_expr, data.var.index, params.n_top_genes)
    pca = em.compute_pca(data.x_expr, params.n_pcs, hvg["highly_variable"].to_numpy(),
                         params.random_state)
    knn = em.build_knn_graph(pca.x_pca, params.n_neighbors)
    leiden = em.run_leiden(knn.connectivities, params.leiden_resolution, params.random_state)
    embedding = em.compute_2d_embedding("pca", pca.x_pca)
    umap = em.compute_2d_embedding("precomputed_umap", dataset=data)
    return {"raw": ds, "qc": qc, "filtered": filtered, "data": data, "hvg": hvg, "pca": pca,
            "knn": knn, "leiden": leiden, "embedding": embedding, "umap": umap,
            "params": params, "annotation": entry["annotation_key"]}


@pytest.fixture(scope="module")
def pbmc():
    return run_pipeline("pbmc3k_workshop.h5ad")


@pytest.fixture(scope="module")
def visium():
    return run_pipeline("visium_hne_workshop.h5ad")


@pytest.mark.parametrize("name", ["pbmc", "visium"])
def test_pipeline_shapes_and_invariants(name, request):
    r = request.getfixturevalue(name)
    data = r["data"]
    assert r["filtered"].cell_mask.mean() > 0.95  # calibrated qc_defaults keep most cells
    assert r["hvg"]["highly_variable"].sum() == r["params"].n_top_genes
    ratio = r["pca"].explained_variance_ratio
    assert r["pca"].x_pca.shape == (data.n_obs, r["params"].n_pcs)
    assert (np.diff(ratio) <= 1e-9).all() and 0 < ratio.sum() < 1
    assert len(r["leiden"]) == data.n_obs and len(r["leiden"].categories) >= 5
    assert r["embedding"].coords.shape == r["umap"].coords.shape == (data.n_obs, 2)
    # the raw dataset was not mutated by any step
    assert r["raw"].n_obs == MANIFEST[f"{data.name}.h5ad"]["n_obs"]


def test_pbmc_clusters_and_markers(pbmc):
    data = pbmc["data"]
    cell_type = data.obs["cell_type"].astype(str).to_numpy()
    good = cell_type != LOW_QUALITY
    assert adjusted_rand_score(cell_type[good], pbmc["leiden"].codes[good]) > 0.4

    labels = pd.Categorical(cell_type[good])
    table = mk.compute_marker_genes(data.x_expr[np.flatnonzero(good)], data.var.index, labels)
    top = mk.top_markers(table, n=10)
    expected = {
        "B cells": {"MS4A1", "CD79A", "CD79B"},
        "CD14+ Monocytes": {"LYZ", "CD14", "S100A8", "S100A9"},
        "NK cells": {"GNLY", "NKG7", "PRF1", "GZMB"},
        "Megakaryocytes": {"PPBP", "PF4", "GP9", "ITGA2B", "ITGB3"},  # CD42a/CD41/CD61
    }
    for group, genes in expected.items():
        found = set(top.loc[top["group"] == group, "gene"])
        assert found & genes, f"{group}: none of {genes} in top 10 {sorted(found)}"


def test_visium_spatial_statistics(visium):
    data = visium["data"]
    adj = spx.build_spatial_graph(data.obsm["spatial"], "grid")
    assert np.median(np.diff(adj.indptr)) == 6  # Visium hex grid

    genes = pp.top_hvg_names(visium["hvg"], visium["params"].n_morans_genes)
    moran = spx.compute_morans_i(data.x_expr, data.var.index, genes, adj)
    assert len(moran) == len(genes) and moran["I"].iloc[0] > 0.5
    assert (moran["pval_norm_fdr_bh"] < 0.05).mean() > 0.5
    ref = data.uns_tables["moranI"]  # squidpy, precomputed on the full transcriptome
    shared = moran.index.intersection(ref.index)
    assert len(shared) > 50
    rho = moran.loc[shared, "I"].corr(ref.loc[shared, "I"], method="spearman")
    assert rho > 0.9

    nhood = spx.compute_neighborhood_enrichment(adj, data.obs[visium["annotation"]],
                                                n_perms=50, random_state=0)
    diag = np.diag(nhood.zscore)
    assert np.nanmean(diag > 2) > 0.8  # anatomical regions are spatially contiguous
