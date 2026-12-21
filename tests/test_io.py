from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from conftest import CURATED_DIR, make_counts, make_obs, make_var

from spatial_analyser import io as sio
from spatial_analyser.io import (
    MAX_UPLOAD_BYTES,
    H5adFormatError,
    UploadRejectedError,
    check_upload_limits,
    detect_counts_status,
    fetch_bytes,
    fetch_curated_dataset,
    fetch_manifest,
    load_h5ad_bytes,
)
from spatial_analyser.preprocess import normalize_and_log1p


def _lognorm(counts: sp.csr_matrix) -> sp.csr_matrix:
    return normalize_and_log1p(counts)


# --------------------------------------------------------------------------------------
# detect_counts_status
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        (sp.csr_matrix(np.array([[0, 3], [1, 0]], dtype=np.float32)), "raw_counts"),
        (np.array([[0.0, 2.0], [5.0, 1.0]]), "raw_counts"),
        (sp.csr_matrix((3, 3), dtype=np.float32), "raw_counts"),
        (sp.csr_matrix(np.array([[0, 1.386], [0.693, 0]], dtype=np.float32)), "log_normalized"),
        (np.array([[-0.5, 1.2], [0.3, -2.0]]), "scaled_or_negative"),
        (np.array([[1.0, np.nan]]), "scaled_or_negative"),
        (sp.csr_matrix(np.array([[2, -1]], dtype=np.float32)), "scaled_or_negative"),
    ],
)
def test_detect_counts_status(matrix, expected):
    assert detect_counts_status(matrix) == expected


def test_detect_counts_status_float32_rounding_tolerated():
    x = sp.csr_matrix(np.array([[3.0000002, 7.0]], dtype=np.float32))
    assert detect_counts_status(x) == "raw_counts"


# --------------------------------------------------------------------------------------
# matrix formats + dataframe decoding
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_matrix_formats_load_as_float32_csr(h5ad_bytes, fmt):
    counts = make_counts()
    ds = load_h5ad_bytes(h5ad_bytes(x=counts, fmt=fmt), "toy", is_wasm=False)
    assert isinstance(ds.x_counts, sp.csr_matrix)
    assert ds.x_counts.dtype == np.float32 and ds.x_expr.dtype == np.float32
    np.testing.assert_array_equal(ds.x_counts.toarray(), counts.toarray())
    np.testing.assert_allclose(ds.x_expr.toarray(), _lognorm(counts).toarray(), rtol=1e-6)
    assert ds.counts_status == "raw_counts"
    assert ds.counts_source == "X"
    assert ds.modality == "single_cell"
    assert (ds.n_obs, ds.n_vars) == counts.shape


def test_obs_var_decoding(h5ad_bytes):
    ds = load_h5ad_bytes(h5ad_bytes(), "toy", is_wasm=False)
    assert list(ds.obs.index[:2]) == ["cell_0", "cell_1"]
    assert isinstance(ds.obs["cell_type"].dtype, pd.CategoricalDtype)
    assert list(ds.obs["cell_type"].cat.categories) == ["B", "NK", "T"]
    assert list(ds.obs["cell_type"][:3]) == ["T", "B", "NK"]
    assert ds.obs["n_counts"].dtype == np.float64
    assert list(ds.obs["sample"][:2]) == ["s1", "s2"]
    assert ds.var.index[0] == "MT-Gene0"
    assert ds.var["gene_ids"].iloc[3] == "ENSG00003"


def test_duplicate_gene_names_made_unique(h5ad_bytes):
    var = make_var(40)
    var.index = ["DUP"] * 3 + list(var.index[3:])
    ds = load_h5ad_bytes(h5ad_bytes(var=var), "toy", is_wasm=False)
    assert list(ds.var.index[:3]) == ["DUP", "DUP-1", "DUP-2"]
    assert ds.var.index.is_unique
    assert any("duplicate gene names" in n for n in ds.notes)


# --------------------------------------------------------------------------------------
# counts-source priority + status flags
# --------------------------------------------------------------------------------------
def test_layers_counts_take_priority_over_lognorm_x(h5ad_bytes):
    counts = make_counts()
    data = h5ad_bytes(x=_lognorm(counts), layers={"counts": counts})
    ds = load_h5ad_bytes(data, "toy", is_wasm=False)
    assert ds.counts_status == "raw_counts"
    assert ds.counts_source == "layers/counts"
    np.testing.assert_array_equal(ds.x_counts.toarray(), counts.toarray())


def test_raw_x_used_with_raw_var(h5ad_bytes):
    counts_all = make_counts(n_vars=50)
    raw_var = make_var(50, prefix="RawGene")
    x_hvg = _lognorm(counts_all)[:, :20]  # X holds only 20 "HVGs", log-normalized
    data = h5ad_bytes(x=x_hvg, var=make_var(20), raw=(counts_all, raw_var))
    ds = load_h5ad_bytes(data, "toy", is_wasm=False)
    assert ds.counts_source == "raw/X"
    assert ds.n_vars == 50
    assert ds.var.index[5] == "RawGene5"


def test_non_integer_counts_layer_is_ignored(h5ad_bytes):
    counts = make_counts()
    data = h5ad_bytes(x=counts, layers={"counts": _lognorm(counts)})
    ds = load_h5ad_bytes(data, "toy", is_wasm=False)
    assert ds.counts_source == "X"
    assert any("Ignored layers/counts" in n for n in ds.notes)


def test_log_normalized_only(h5ad_bytes):
    x = _lognorm(make_counts())
    ds = load_h5ad_bytes(h5ad_bytes(x=x), "toy", is_wasm=False)
    assert ds.counts_status == "log_normalized"
    assert ds.x_counts is None
    assert ds.counts_source == "none"
    np.testing.assert_allclose(ds.x_expr.toarray(), x.toarray())  # not re-normalized


def test_scaled_or_negative(h5ad_bytes):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 10)).astype(np.float32)
    ds = load_h5ad_bytes(h5ad_bytes(x=x, fmt="dense"), "toy", is_wasm=False)
    assert ds.counts_status == "scaled_or_negative"
    assert ds.x_counts is None and not ds.has_raw_counts
    np.testing.assert_allclose(ds.x_expr.toarray(), x, rtol=1e-6)


# --------------------------------------------------------------------------------------
# obsm, spatial image, uns tables
# --------------------------------------------------------------------------------------
def _spatial_kwargs(n_obs: int, images: dict, scalefactors: dict | None = None) -> dict:
    coords = np.column_stack([np.arange(n_obs) * 100.0, np.arange(n_obs) * 50.0])
    return {
        "obsm": {"spatial": coords, "X_umap": np.zeros((n_obs, 2))},
        "spatial": {
            "library_id": "V1_test",
            "images": images,
            "scalefactors": scalefactors
            or {"tissue_lowres_scalef": 0.05, "tissue_hires_scalef": 0.17,
                "spot_diameter_fullres": 90.0},
        },
    }


def test_spatial_image_lowres_extraction(h5ad_bytes):
    img = np.full((60, 80, 3), 200, dtype=np.uint8)
    ds = load_h5ad_bytes(h5ad_bytes(**_spatial_kwargs(60, {"lowres": img})), "v", is_wasm=False)
    assert ds.modality == "spatial" and ds.has_spatial
    si = ds.spatial_image
    assert si is not None and si.library_id == "V1_test"
    assert si.image_rgb.shape == (60, 80, 3) and si.image_rgb.dtype == np.uint8
    assert si.scale_factor == pytest.approx(0.05)
    assert si.spot_diameter_px == pytest.approx(90.0 * 0.05)
    assert set(ds.obsm) == {"spatial", "X_umap"}


def test_spatial_float_rgba_hires_is_downsampled(h5ad_bytes):
    img = np.random.default_rng(0).random((1500, 2000, 4)).astype(np.float32)  # RGBA 0..1
    sf = {"tissue_hires_scalef": 0.2, "spot_diameter_fullres": 100.0}
    ds = load_h5ad_bytes(h5ad_bytes(**_spatial_kwargs(60, {"hires": img}, sf)), "v",
                         is_wasm=False)
    si = ds.spatial_image
    assert si.image_rgb.shape == (768, 1024, 3) and si.image_rgb.dtype == np.uint8
    assert si.scale_factor == pytest.approx(0.2 * 1024 / 2000)
    assert si.spot_diameter_px == pytest.approx(100.0 * si.scale_factor)


def test_x_spatial_alias_and_uns_tables(h5ad_bytes):
    n = 60
    moran = pd.DataFrame({"I": [0.8, 0.1], "pval_norm": [1e-5, 0.4]}, index=["Gene3", "Gene4"])
    data = h5ad_bytes(obsm={"X_spatial": np.ones((n, 2))}, uns_tables={"moranI": moran})
    ds = load_h5ad_bytes(data, "toy", is_wasm=False)
    assert ds.modality == "spatial" and ds.spatial_image is None
    pd.testing.assert_frame_equal(ds.uns_tables["moranI"], moran, check_index_type=False)


def test_dataset_is_immutable(h5ad_bytes):
    ds = load_h5ad_bytes(h5ad_bytes(), "toy", is_wasm=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ds.name = "other"
    with pytest.raises(TypeError):
        ds.obsm["X_new"] = np.zeros((ds.n_obs, 2))


# --------------------------------------------------------------------------------------
# upload guardrails + error handling
# --------------------------------------------------------------------------------------
def test_oversized_upload_rejected_before_parsing():
    junk = b"\0" * (MAX_UPLOAD_BYTES + 1)
    with pytest.raises(UploadRejectedError, match="15 MB.*pixi run app"):
        load_h5ad_bytes(junk, "big.h5ad", is_wasm=True)


@pytest.mark.parametrize(("shape", "match"), [((8001, 3), "8,001 cells"),
                                              ((3, 25001), "25,001 genes")])
def test_too_many_obs_or_vars_rejected_in_wasm(h5ad_bytes, shape, match):
    x = sp.csr_matrix(shape, dtype=np.float32)
    data = h5ad_bytes(x=x, obs=make_obs(shape[0]), var=make_var(shape[1]))
    with pytest.raises(UploadRejectedError, match=match):
        load_h5ad_bytes(data, "wide", is_wasm=True)
    # same file is fine locally and for curated assets
    assert load_h5ad_bytes(data, "wide", is_wasm=False).x_expr.shape == shape
    assert load_h5ad_bytes(data, "wide", is_wasm=True, source_kind="curated").n_obs == shape[0]


def test_check_upload_limits_local_is_unrestricted():
    check_upload_limits(10**10, 10**6, 10**6, is_wasm=False)


def test_invalid_bytes_raise_format_error_and_cleanup_temp(monkeypatch):
    created: list[str] = []
    real_mkstemp = tempfile.mkstemp

    def spy(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created.append(path)
        return fd, path

    monkeypatch.setattr(sio.tempfile, "mkstemp", spy)
    with pytest.raises(H5adFormatError):
        load_h5ad_bytes(b"not an hdf5 file", "bad.h5ad", is_wasm=True)
    assert created and not any(os.path.exists(p) for p in created)


# --------------------------------------------------------------------------------------
# fetching (local + mocked pyodide)
# --------------------------------------------------------------------------------------
def test_fetch_bytes_local(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"datasets": []}))
    assert asyncio.run(fetch_manifest(tmp_path)) == {"datasets": []}


@pytest.mark.parametrize("bad", ["../secret", "a/b.h5ad", ".hidden", ""])
def test_fetch_bytes_rejects_unsafe_names(tmp_path, bad):
    with pytest.raises(ValueError):
        asyncio.run(fetch_bytes(bad, tmp_path))


def test_fetch_bytes_wasm_uses_pyfetch(monkeypatch):
    calls: list[str] = []

    class FakeResponse:
        def __init__(self, ok: bool):
            self.ok, self.status = ok, 200 if ok else 404

        async def bytes(self) -> bytes:
            return b"payload"

    async def fake_pyfetch(url: str):
        calls.append(url)
        return FakeResponse(ok=not url.endswith("missing.h5ad"))

    http_mod = types.ModuleType("pyodide.http")
    http_mod.pyfetch = fake_pyfetch
    monkeypatch.setitem(sys.modules, "pyodide", types.ModuleType("pyodide"))
    monkeypatch.setitem(sys.modules, "pyodide.http", http_mod)
    monkeypatch.setattr(sio, "is_wasm", lambda: True)

    base = "https://example.github.io/spatial_analyser/public/data/"
    assert asyncio.run(fetch_bytes("x.h5ad", base)) == b"payload"
    assert calls == ["https://example.github.io/spatial_analyser/public/data/x.h5ad"]
    with pytest.raises(FileNotFoundError, match="HTTP 404"):
        asyncio.run(fetch_bytes("missing.h5ad", base))


# --------------------------------------------------------------------------------------
# real curated datasets
# --------------------------------------------------------------------------------------
CURATED = {
    "pbmc3k_workshop.h5ad": {"modality": "single_cell", "label": "cell_type"},
    "visium_hne_workshop.h5ad": {"modality": "spatial", "label": "cluster"},
}


@pytest.fixture(scope="module")
def curated_datasets():
    return {
        fn: asyncio.run(fetch_curated_dataset(fn, CURATED_DIR)) for fn in CURATED
    }


@pytest.mark.parametrize("filename", sorted(CURATED))
def test_curated_dataset_loads(curated_datasets, filename):
    path = CURATED_DIR / filename
    assert path.stat().st_size <= 5 * 1024 * 1024
    ds = curated_datasets[filename]
    spec = CURATED[filename]
    assert ds.counts_status == "raw_counts" and ds.counts_source == "X"
    assert ds.source_kind == "curated"
    assert ds.modality == spec["modality"]
    assert 2_500 <= ds.n_vars <= 3_500
    assert ds.obsm["X_umap"].shape == (ds.n_obs, 2)
    for col in ("leiden", spec["label"]):
        assert isinstance(ds.obs[col].dtype, pd.CategoricalDtype)
        assert ds.obs[col].notna().all()
    assert ds.var.index.is_unique and ds.obs.index.is_unique


def test_curated_visium_spatial_fields(curated_datasets):
    ds = curated_datasets["visium_hne_workshop.h5ad"]
    si = ds.spatial_image
    assert si is not None and max(si.shape) <= 1024
    px = ds.obsm["spatial"] * si.scale_factor
    h, w = si.shape
    assert (px[:, 0] >= 0).all() and (px[:, 0] < w).all()
    assert (px[:, 1] >= 0).all() and (px[:, 1] < h).all()
    assert si.spot_diameter_px > 1
    moran = ds.uns_tables["moranI"]
    assert {"I", "pval_norm"} <= set(moran.columns)
    assert set(moran.index) <= set(ds.var.index)


def test_manifest_matches_files(curated_datasets):
    manifest = json.loads((CURATED_DIR / "manifest.json").read_text())
    entries = {d["filename"]: d for d in manifest["datasets"]}
    assert set(entries) == set(CURATED)
    for fn, ds in curated_datasets.items():
        entry = entries[fn]
        assert entry["n_obs"] == ds.n_obs and entry["n_vars"] == ds.n_vars
        assert entry["modality"] == ds.modality
        assert entry["size_bytes"] == (CURATED_DIR / fn).stat().st_size


def test_compact_uint16_matrix_is_upcast_for_scipy(tmp_path):
    """Third-party files may store uint16 data/indices; scipy/sklearn must see float32/int32."""
    import h5py

    counts = make_counts()
    path = tmp_path / "compact.h5ad"
    from conftest import write_h5ad

    write_h5ad(path, counts, make_obs(counts.shape[0]), make_var(counts.shape[1]))
    with h5py.File(path, "r+") as f:
        for key, dtype in (("data", np.uint16), ("indices", np.uint16), ("indptr", np.int64)):
            values = f["X"][key][()].astype(dtype)
            del f["X"][key]
            f["X"].create_dataset(key, data=values, compression="gzip", shuffle=True)
    ds = load_h5ad_bytes(path.read_bytes(), "compact", is_wasm=False)
    for mat in (ds.x_counts, ds.x_expr):
        assert mat.data.dtype == np.float32
        assert mat.indices.dtype == np.int32 and mat.indptr.dtype == np.int32
    np.testing.assert_array_equal(ds.x_counts.toarray(), counts.toarray())


def test_curated_files_are_compact_on_disk_but_upcast_on_load(curated_datasets):
    import h5py

    for fn, ds in curated_datasets.items():
        with h5py.File(CURATED_DIR / fn, "r") as f:
            # compact uint16 values; int32 indices so scipy/scanpy can use the file as-is
            assert f["X/data"].dtype == np.uint16 and f["X/indices"].dtype == np.int32
            assert f["X/indptr"].dtype == np.int32  # must match indices for scipy/anndata
        assert ds.x_counts.indices.dtype == np.int32 and ds.x_counts.data.dtype == np.float32
