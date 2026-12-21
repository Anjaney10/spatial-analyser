"""Parity of the scanpy-free engine with scanpy / squidpy.

Skipped in the default (WASM-safe) environment; run with:
    pixi run -e prep pytest tests/test_scanpy_parity.py
"""

from __future__ import annotations

import asyncio
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from conftest import CURATED_DIR, planted_clusters

sc = pytest.importorskip("scanpy")
ad = pytest.importorskip("anndata")
warnings.filterwarnings("ignore")

from spatial_analyser.io import fetch_curated_dataset  # noqa: E402
from spatial_analyser.markers import compute_marker_genes  # noqa: E402
from spatial_analyser.preprocess import normalize_and_log1p, select_hvgs  # noqa: E402
from spatial_analyser.spatial import build_spatial_graph, compute_morans_i  # noqa: E402


@pytest.fixture(scope="module")
def pbmc_ds():
    return asyncio.run(fetch_curated_dataset("pbmc3k_workshop.h5ad", CURATED_DIR))


def _hvg_parity(x_lognorm: sp.csr_matrix, n_top: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [f"g{j}" for j in range(x_lognorm.shape[1])]
    ours = select_hvgs(x_lognorm, names, n_top_genes=n_top)
    adata = ad.AnnData(X=x_lognorm.copy(), var=pd.DataFrame(index=names))
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=n_top)
    return ours, adata.var


@pytest.mark.parametrize("source", ["synthetic", "pbmc"])
def test_hvg_parity(source, pbmc_ds):
    if source == "synthetic":
        counts, _, _ = planted_clusters()
        x, n_top = normalize_and_log1p(counts), 60
    else:
        x, n_top = pbmc_ds.x_expr, 1000
    ours, ref = _hvg_parity(x, n_top)
    np.testing.assert_allclose(ours["dispersions_norm"], ref["dispersions_norm"].to_numpy(),
                               rtol=1e-4, atol=1e-5, equal_nan=True)
    agree = (ours["highly_variable"].to_numpy() == ref["highly_variable"].to_numpy()).mean()
    assert agree == 1.0


def test_wilcoxon_parity(pbmc_ds):
    pbmc = pbmc_ds
    labels = pbmc.obs["cell_type"].astype(str)
    keep = labels != "Low quality (excluded in reference)"
    x = pbmc.x_expr[np.flatnonzero(keep.to_numpy())]
    lab = pd.Categorical(labels[keep])
    ours = compute_marker_genes(x, pbmc.var.index, lab)
    adata = ad.AnnData(X=x.copy(), obs=pd.DataFrame({"g": lab}, index=labels[keep].index),
                       var=pd.DataFrame(index=pbmc.var.index))
    adata.uns["log1p"] = {"base": None}
    sc.tl.rank_genes_groups(adata, "g", method="wilcoxon", tie_correct=True,
                            n_genes=adata.n_vars)
    ref = sc.get.rank_genes_groups_df(adata, group=None)
    merged = ours.merge(ref, left_on=["group", "gene"], right_on=["group", "names"])
    assert len(merged) == len(ours)
    np.testing.assert_allclose(merged["score"], merged["scores"], rtol=1e-3, atol=1e-3)
    # |log2FC| > 10 only happens when mean_out ~ 0 and the 1e-9 pseudocount dominates;
    # there scanpy's float32 means make the value ill-conditioned, so compare elsewhere
    finite_fc = merged["logfoldchanges"].abs() < 10
    assert finite_fc.mean() > 0.7  # ~20% are absent-in-group genes (log2FC ~ -25)
    np.testing.assert_allclose(merged.loc[finite_fc, "log2_fold_change"],
                               merged.loc[finite_fc, "logfoldchanges"], rtol=1e-3, atol=1e-3)
    big = merged["pvals_adj"] > 1e-250  # avoid float underflow region
    np.testing.assert_allclose(np.log10(merged.loc[big, "padj"]),
                               np.log10(merged.loc[big, "pvals_adj"]), rtol=1e-3, atol=1e-3)


def test_morans_parity_with_precomputed_squidpy():
    ds = asyncio.run(fetch_curated_dataset("visium_hne_workshop.h5ad", CURATED_DIR))
    ref = ds.uns_tables["moranI"]  # squidpy spatial_autocorr on the full-transcriptome data
    genes = list(ref.index[:200])
    adj = build_spatial_graph(ds.obsm["spatial"], "grid")
    ours = compute_morans_i(ds.x_expr, ds.var.index, genes, adj)
    # same graph & formula; X differs only by the library-size denominator (gene subset)
    rho = pd.Series(ours.loc[genes, "I"]).corr(ref.loc[genes, "I"], method="spearman")
    assert rho > 0.95
    np.testing.assert_allclose(ours.loc[genes, "I"], ref.loc[genes, "I"], atol=0.08)


@pytest.mark.parametrize(("fixture", "embedding"), [("pbmc", "precomputed_umap"),
                                                    ("visium", "pca")])
def test_exported_script_runs_with_scanpy(fixture, embedding, request, tmp_path):
    """The generated script runs end-to-end on the curated data with real scanpy/squidpy."""
    import dataclasses
    import shutil
    import subprocess
    import sys

    from sklearn.metrics import adjusted_rand_score

    from spatial_analyser.code_export import ExportMeta, generate_scanpy_script

    run = request.getfixturevalue(fixture)
    params = dataclasses.replace(run["params"], embedding_method=embedding)
    nhood_key = run["annotation"] if run["raw"].modality == "spatial" else "leiden"
    meta = ExportMeta.from_dataset(run["raw"], run["filename"], run["annotation"], nhood_key)
    script = tmp_path / "analysis.py"
    script.write_text(generate_scanpy_script(params, meta))
    shutil.copy(CURATED_DIR / run["filename"], tmp_path / run["filename"])
    result = subprocess.run([sys.executable, "-W", "ignore", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr[-3000:]

    expected = {"pca_elbow.png", f"embedding_{embedding}.png", "markers_dotplot.png",
                "markers_leiden.csv", f"{run['raw'].name}_analysed.h5ad"}
    if run["raw"].modality == "spatial":
        expected |= {"nhood_enrichment.png", "spatial.png"}
    assert expected <= {p.name for p in tmp_path.iterdir()}

    out = ad.read_h5ad(tmp_path / f"{run['raw'].name}_analysed.h5ad")
    assert out.n_obs == run["data"].n_obs  # identical QC filtering
    assert out.n_vars == run["data"].n_vars
    app_labels = pd.Series(np.asarray(run["leiden"]), index=run["data"].obs.index)
    ari = adjusted_rand_score(app_labels.loc[out.obs_names], out.obs["leiden"])
    print(f"{fixture}: ARI(app Leiden, exported-script Leiden) = {ari:.3f}")
    assert ari > 0.5
