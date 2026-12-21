"""Synthetic ``.h5ad`` fixtures written with plain h5py (anndata on-disk spec >= 0.8).

The default (WASM-safe) environment has no anndata, so tests build files by hand. The
real anndata-written curated datasets in ``apps/public/data`` cross-check this writer.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = REPO_ROOT / "apps" / "public" / "data"

_STR = h5py.string_dtype()


def _write_strings(group: h5py.Group, key: str, values) -> None:
    ds = group.create_dataset(key, data=np.asarray([str(v) for v in values], dtype=object),
                              dtype=_STR)
    ds.attrs["encoding-type"] = "string-array"
    ds.attrs["encoding-version"] = "0.2.0"


def _write_dataframe(parent: h5py.Group, key: str, df: pd.DataFrame) -> None:
    g = parent.create_group(key)
    g.attrs["encoding-type"] = "dataframe"
    g.attrs["encoding-version"] = "0.2.0"
    g.attrs["_index"] = "_index"
    g.attrs["column-order"] = np.asarray(list(df.columns), dtype=object).astype(_STR) \
        if len(df.columns) else np.asarray([], dtype="float64")
    _write_strings(g, "_index", df.index)
    for col in df.columns:
        values = df[col]
        if isinstance(values.dtype, pd.CategoricalDtype):
            cg = g.create_group(col)
            cg.attrs["encoding-type"] = "categorical"
            cg.attrs["encoding-version"] = "0.2.0"
            cg.attrs["ordered"] = bool(values.cat.ordered)
            cg.create_dataset("codes", data=values.cat.codes.to_numpy().astype(np.int8))
            _write_strings(cg, "categories", values.cat.categories)
        elif values.dtype == object:
            _write_strings(g, col, values)
        else:
            ds = g.create_dataset(col, data=values.to_numpy())
            ds.attrs["encoding-type"] = "array"
            ds.attrs["encoding-version"] = "0.2.0"


def _write_matrix(parent: h5py.Group, key: str, x, fmt: str) -> None:
    if fmt == "dense":
        ds = parent.create_dataset(key, data=np.asarray(x.toarray() if sp.issparse(x) else x))
        ds.attrs["encoding-type"] = "array"
        ds.attrs["encoding-version"] = "0.2.0"
        return
    mat = sp.csr_matrix(x) if fmt == "csr" else sp.csc_matrix(x)
    g = parent.create_group(key)
    g.attrs["encoding-type"] = f"{fmt}_matrix"
    g.attrs["encoding-version"] = "0.1.0"
    g.attrs["shape"] = np.asarray(mat.shape, dtype=np.int64)
    g.create_dataset("data", data=mat.data)
    g.create_dataset("indices", data=mat.indices)
    g.create_dataset("indptr", data=mat.indptr)


def write_h5ad(
    target,
    x,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    *,
    fmt: str = "csr",
    layers: dict[str, Any] | None = None,
    raw: tuple[Any, pd.DataFrame] | None = None,
    obsm: dict[str, np.ndarray] | None = None,
    spatial: dict[str, Any] | None = None,
    uns_tables: dict[str, pd.DataFrame] | None = None,
) -> None:
    with h5py.File(target, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        _write_matrix(f, "X", x, fmt)
        _write_dataframe(f, "obs", obs)
        _write_dataframe(f, "var", var)
        lg = f.create_group("layers")
        for k, v in (layers or {}).items():
            _write_matrix(lg, k, v, fmt)
        if raw is not None:
            rg = f.create_group("raw")
            _write_matrix(rg, "X", raw[0], fmt)
            _write_dataframe(rg, "var", raw[1])
        og = f.create_group("obsm")
        for k, v in (obsm or {}).items():
            og.create_dataset(k, data=v)
        ug = f.create_group("uns")
        if spatial is not None:
            lib = ug.create_group("spatial").create_group(spatial.get("library_id", "lib1"))
            ig = lib.create_group("images")
            for res, img in spatial["images"].items():
                ig.create_dataset(res, data=img)
            sg = lib.create_group("scalefactors")
            for k, v in spatial["scalefactors"].items():
                sg.create_dataset(k, data=v)
        for k, df in (uns_tables or {}).items():
            _write_dataframe(ug, k, df)


def make_counts(n_obs: int = 60, n_vars: int = 40, seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    dense = rng.poisson(0.8, size=(n_obs, n_vars)).astype(np.float32)
    dense[:, 0] = 0  # an all-zero gene
    return sp.csr_matrix(dense)


def make_obs(n_obs: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_type": pd.Categorical(np.array(["T", "B", "NK"])[np.arange(n_obs) % 3]),
            "n_counts": np.arange(n_obs, dtype=np.float64),
            "sample": np.array(["s1", "s2"], dtype=object)[np.arange(n_obs) % 2],
        },
        index=[f"cell_{i}" for i in range(n_obs)],
    )


def make_var(n_vars: int, prefix: str = "Gene") -> pd.DataFrame:
    names = [f"MT-{prefix}{i}" if i < 2 else f"{prefix}{i}" for i in range(n_vars)]
    return pd.DataFrame({"gene_ids": [f"ENSG{i:05d}" for i in range(n_vars)]}, index=names)


@pytest.fixture
def h5ad_bytes() -> Callable[..., bytes]:
    """Factory returning the bytes of a synthetic h5ad; kwargs forwarded to write_h5ad."""

    def _factory(x=None, obs=None, var=None, **kwargs) -> bytes:
        x = make_counts() if x is None else x
        obs = make_obs(x.shape[0]) if obs is None else obs
        var = make_var(x.shape[1]) if var is None else var
        buf = io.BytesIO()
        write_h5ad(buf, x, obs, var, **kwargs)
        return buf.getvalue()

    return _factory


# --------------------------------------------------------------------------------------
# in-memory synthetic datasets for compute-engine tests
# --------------------------------------------------------------------------------------
def make_dataset(
    counts: sp.spmatrix,
    var_names: list[str] | None = None,
    obsm: dict[str, np.ndarray] | None = None,
    obs: pd.DataFrame | None = None,
    counts_status: str = "raw_counts",
):
    from spatial_analyser.models import SpatialDataset
    from spatial_analyser.preprocess import normalize_and_log1p

    counts = sp.csr_matrix(counts, dtype=np.float32)
    n_obs, n_vars = counts.shape
    raw = counts_status == "raw_counts"
    return SpatialDataset(
        name="synthetic",
        modality="spatial" if obsm and "spatial" in obsm else "single_cell",
        x_counts=counts if raw else None,
        x_expr=normalize_and_log1p(counts) if raw else counts,
        obs=obs if obs is not None else pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=var_names or [f"g{j}" for j in range(n_vars)]),
        obsm=obsm or {},
        spatial_image=None,
        counts_status=counts_status,
        source_kind="uploaded",
        counts_source="X" if raw else "none",
    )


def planted_clusters(
    n_clusters: int = 4,
    cells_per_cluster: int = 100,
    n_genes: int = 200,
    n_markers: int = 15,
    seed: int = 0,
) -> tuple[sp.csr_matrix, np.ndarray, dict[int, list[int]]]:
    """Poisson counts with ``n_markers`` 6x up-regulated genes per cluster + size factors.

    Baseline gene rates span a realistic range (gamma-distributed), so planted genes fall
    into many mean bins, as Seurat-style HVG selection assumes.
    """
    rng = np.random.default_rng(seed)
    n = n_clusters * cells_per_cluster
    truth = np.repeat(np.arange(n_clusters), cells_per_cluster)
    base = rng.gamma(1.5, 0.8, size=n_genes) + 0.05
    rates = np.tile(base, (n, 1))
    markers: dict[int, list[int]] = {}
    for c in range(n_clusters):
        genes = list(range(c * n_markers, (c + 1) * n_markers))
        markers[c] = genes
        rates[np.ix_(truth == c, genes)] *= 6.0
    size_factors = rng.lognormal(0.0, 0.3, size=(n, 1))
    counts = rng.poisson(rates * size_factors).astype(np.float32)
    return sp.csr_matrix(counts), truth, markers


# --------------------------------------------------------------------------------------
# full engine on both curated datasets (session-scoped: shared by e2e + plot tests)
# --------------------------------------------------------------------------------------
def _manifest() -> dict:
    import json

    return {d["filename"]: d for d in json.loads(
        (CURATED_DIR / "manifest.json").read_text())["datasets"]}


def run_curated_pipeline(filename: str) -> dict:
    import asyncio

    from spatial_analyser import embedding as em
    from spatial_analyser import preprocess as pp
    from spatial_analyser.io import fetch_curated_dataset
    from spatial_analyser.models import PipelineParams

    entry = _manifest()[filename]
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
            "params": params, "annotation": entry["annotation_key"], "manifest": entry,
            "filename": filename}


@pytest.fixture(scope="session")
def pbmc():
    return run_curated_pipeline("pbmc3k_workshop.h5ad")


@pytest.fixture(scope="session")
def visium():
    return run_curated_pipeline("visium_hne_workshop.h5ad")
