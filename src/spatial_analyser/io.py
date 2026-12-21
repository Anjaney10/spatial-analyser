"""WASM-safe ``.h5ad`` loading without ``anndata``.

* Curated assets are fetched with ``pyodide.http.pyfetch`` in WASM and
  ``Path.read_bytes()`` locally (never ``open()`` on ``mo.notebook_location()``).
* Bytes are written to a temp file (MEMFS ``/tmp`` in Pyodide), read with ``h5py`` and the
  temp file is always removed.
* Counts are taken from ``layers["counts"]`` -> ``raw/X`` -> ``X`` (first one holding
  non-negative integers wins); ``x_expr`` is then derived as log1p(normalize_total).
  Without raw counts, ``X`` is used as-is and flagged ``log_normalized`` or
  ``scaled_or_negative`` so no step ever re-normalizes already-transformed data.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePath
from typing import Any

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from spatial_analyser.models import (
    CountsSource,
    CountsStatus,
    SourceKind,
    SpatialDataset,
    SpatialImage,
)
from spatial_analyser.preprocess import normalize_and_log1p

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_UPLOAD_OBS = 8_000
MAX_UPLOAD_VARS = 25_000
MAX_IMAGE_PX = 1024
INTEGER_TOLERANCE = 1e-4
_CHUNK = 4_000_000

LOCAL_RUN_HINT = (
    "Larger datasets can't be analysed in the browser (WebAssembly is limited to ~2 GB of "
    "memory). Run the app locally instead: install pixi (https://pixi.sh), clone the "
    "repository, then run `pixi run app` and upload your file there."
)


class UploadRejectedError(ValueError):
    """An uploaded file exceeds the in-browser limits; message is user-facing."""


class H5adFormatError(ValueError):
    """The bytes are not a readable ``.h5ad`` file; message is user-facing."""


def is_wasm() -> bool:
    return sys.platform == "emscripten"


# --------------------------------------------------------------------------------------
# count-status detection & upload guardrails
# --------------------------------------------------------------------------------------
def detect_counts_status(matrix: sp.spmatrix | np.ndarray) -> CountsStatus:
    """Classify a matrix as raw counts, log-normalized, or scaled/negative.

    * any negative or non-finite value -> ``"scaled_or_negative"``
    * all values non-negative integers (within float tolerance) -> ``"raw_counts"``
    * otherwise (non-negative, fractional) -> ``"log_normalized"``
    """
    data = matrix.data if sp.issparse(matrix) else np.asarray(matrix).ravel()
    is_integer = True
    for start in range(0, data.size, _CHUNK):
        chunk = np.asarray(data[start : start + _CHUNK], dtype=np.float64)
        if not np.all(np.isfinite(chunk)) or np.any(chunk < 0):
            return "scaled_or_negative"
        if is_integer and np.any(np.abs(chunk - np.rint(chunk)) > INTEGER_TOLERANCE):
            is_integer = False
    return "raw_counts" if is_integer else "log_normalized"


def check_upload_limits(
    n_bytes: int | None = None,
    n_obs: int | None = None,
    n_vars: int | None = None,
    *,
    is_wasm: bool,
) -> None:
    """Raise :class:`UploadRejectedError` if an upload exceeds the WASM limits.

    Limits only apply in WASM; local (pixi) runs are unrestricted.
    """
    if not is_wasm:
        return
    problems: list[str] = []
    if n_bytes is not None and n_bytes > MAX_UPLOAD_BYTES:
        problems.append(
            f"file is {n_bytes / 1024**2:.1f} MB (limit {MAX_UPLOAD_BYTES // 1024**2} MB)"
        )
    if n_obs is not None and n_obs > MAX_UPLOAD_OBS:
        problems.append(f"{n_obs:,} cells/spots (limit {MAX_UPLOAD_OBS:,})")
    if n_vars is not None and n_vars > MAX_UPLOAD_VARS:
        problems.append(f"{n_vars:,} genes (limit {MAX_UPLOAD_VARS:,})")
    if problems:
        raise UploadRejectedError(
            "This file is too large for the in-browser app: "
            + "; ".join(problems)
            + ". "
            + LOCAL_RUN_HINT
        )


# --------------------------------------------------------------------------------------
# low-level h5ad element readers
# --------------------------------------------------------------------------------------
def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype.kind in ("S", "O"):
        return [_decode(v) for v in value.tolist()]
    return value


def _encoding(elem: h5py.Group | h5py.Dataset) -> str:
    enc = elem.attrs.get("encoding-type")
    if enc is None and "h5sparse_format" in elem.attrs:  # anndata < 0.7
        enc = f"{_decode(elem.attrs['h5sparse_format'])}_matrix"
    return str(_decode(enc)) if enc is not None else ""


def _read_strings_or_values(ds: h5py.Dataset) -> np.ndarray:
    if h5py.check_string_dtype(ds.dtype) is not None:
        return np.asarray(ds.asstr()[()], dtype=object)
    return np.asarray(ds[()])


def _matrix_shape(elem: h5py.Group | h5py.Dataset) -> tuple[int, int]:
    if isinstance(elem, h5py.Dataset):
        if elem.ndim != 2:
            raise H5adFormatError(f"expected a 2D matrix, got shape {elem.shape}")
        return int(elem.shape[0]), int(elem.shape[1])
    shape = elem.attrs.get("shape", elem.attrs.get("h5sparse_shape"))
    if shape is None:
        raise H5adFormatError(f"sparse matrix {elem.name!r} has no shape attribute")
    return int(shape[0]), int(shape[1])


def _read_matrix(elem: h5py.Group | h5py.Dataset) -> sp.csr_matrix:
    """Read a dense / CSR / CSC h5ad matrix as float32 CSR."""
    shape = _matrix_shape(elem)
    if isinstance(elem, h5py.Dataset):
        return sp.csr_matrix(np.asarray(elem[()], dtype=np.float32))
    enc = _encoding(elem)
    # curated files store compact uint16 data/indices; normalize dtypes for scipy
    indptr = np.asarray(elem["indptr"][()], dtype=np.int64)
    index_dtype = np.int32 if indptr[-1] < np.iinfo(np.int32).max else np.int64
    parts = (
        np.asarray(elem["data"][()], dtype=np.float32),
        np.asarray(elem["indices"][()], dtype=index_dtype),
        indptr.astype(index_dtype),
    )
    if enc == "csr_matrix":
        mat = sp.csr_matrix(parts, shape=shape)
    elif enc == "csc_matrix":
        mat = sp.csc_matrix(parts, shape=shape).tocsr()
    else:
        raise H5adFormatError(f"unsupported matrix encoding {enc!r} at {elem.name!r}")
    mat.sum_duplicates()
    mat.sort_indices()
    return mat


def _read_column(elem: h5py.Group | h5py.Dataset, legacy_categories: h5py.Group | None):
    if isinstance(elem, h5py.Dataset):
        values = _read_strings_or_values(elem)
        name = elem.name.rsplit("/", 1)[-1]
        if legacy_categories is not None and name in legacy_categories:  # anndata < 0.7
            cats = _read_strings_or_values(legacy_categories[name])
            return pd.Categorical.from_codes(values.astype(np.int64), categories=cats)
        return values
    enc = _encoding(elem)
    if enc == "categorical":
        codes = np.asarray(elem["codes"][()], dtype=np.int64)
        cats = _read_strings_or_values(elem["categories"])
        ordered = bool(elem.attrs.get("ordered", False))
        return pd.Categorical.from_codes(codes, categories=cats, ordered=ordered)
    if enc in ("nullable-integer", "nullable-boolean"):
        values = np.asarray(elem["values"][()])
        mask = np.asarray(elem["mask"][()], dtype=bool)
        dtype = "boolean" if enc == "nullable-boolean" else "Int64"
        return pd.array(np.where(mask, None, values).tolist(), dtype=dtype)
    if enc == "nullable-string-array":
        values = _read_strings_or_values(elem["values"])
        mask = np.asarray(elem["mask"][()], dtype=bool)
        return np.where(mask, None, values).astype(object)
    return None  # unsupported nested encodings are skipped


def _read_dataframe(group: h5py.Group) -> pd.DataFrame:
    index_key = str(_decode(group.attrs.get("_index", "_index")))
    order = group.attrs.get("column-order", [])
    columns = [str(c) for c in _decode(np.atleast_1d(np.asarray(order)))] if len(order) else []
    legacy = group["__categories"] if "__categories" in group else None
    data: dict[str, Any] = {}
    for col in columns:
        if col not in group:
            continue
        values = _read_column(group[col], legacy)
        if values is not None:
            data[col] = values
    index = pd.Index(_read_strings_or_values(group[index_key]).astype(str), dtype=object)
    return pd.DataFrame(data, index=index)


def _make_unique(index: pd.Index) -> tuple[pd.Index, int]:
    """anndata-style ``var_names_make_unique``: duplicates get ``-1``, ``-2`` suffixes."""
    if index.is_unique:
        return index, 0
    seen: dict[str, int] = {}
    existing = set(index)
    out: list[str] = []
    n_renamed = 0
    for name in index:
        if name not in seen:
            seen[name] = 0
            out.append(name)
            continue
        seen[name] += 1
        candidate = f"{name}-{seen[name]}"
        while candidate in existing:
            seen[name] += 1
            candidate = f"{name}-{seen[name]}"
        existing.add(candidate)
        out.append(candidate)
        n_renamed += 1
    return pd.Index(out, dtype=object), n_renamed


def _read_obsm(f: h5py.File, n_obs: int) -> dict[str, np.ndarray]:
    obsm: dict[str, np.ndarray] = {}
    if "obsm" not in f:
        return obsm
    for key, elem in f["obsm"].items():
        if not isinstance(elem, h5py.Dataset) or elem.dtype.kind not in "iuf":
            continue
        arr = np.asarray(elem[()], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == n_obs:
            obsm[key] = arr
    if "spatial" not in obsm and "X_spatial" in obsm:
        obsm["spatial"] = obsm["X_spatial"]
    return obsm


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]
    if img.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(img)) <= 1.0 else 1.0
        img = np.clip(np.nan_to_num(img) * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _read_spatial_image(f: h5py.File) -> SpatialImage | None:
    """Extract the lowres (else hires) tissue image from ``uns/spatial/<library_id>``."""
    if "uns/spatial" not in f:
        return None
    for library_id, lib in f["uns/spatial"].items():
        if not isinstance(lib, h5py.Group) or "images" not in lib:
            continue
        sf = lib["scalefactors"] if "scalefactors" in lib else {}
        for res in ("lowres", "hires"):
            if res not in lib["images"] or f"tissue_{res}_scalef" not in sf:
                continue
            img = _to_uint8_rgb(lib["images"][res][()])
            scale = float(np.asarray(sf[f"tissue_{res}_scalef"][()]))
            spot_fullres = (
                float(np.asarray(sf["spot_diameter_fullres"][()]))
                if "spot_diameter_fullres" in sf
                else 0.0
            )
            height, width = img.shape[:2]
            if max(height, width) > MAX_IMAGE_PX:
                from PIL import Image

                ratio = MAX_IMAGE_PX / max(height, width)
                new_size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
                img = np.asarray(Image.fromarray(img).resize(new_size, Image.LANCZOS))
                scale *= new_size[0] / width
            return SpatialImage(
                image_rgb=img,
                scale_factor=scale,
                spot_diameter_px=spot_fullres * scale,
                library_id=str(library_id),
            )
    return None


def _read_uns_tables(f: h5py.File) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if "uns" not in f:
        return tables
    for key, elem in f["uns"].items():
        if isinstance(elem, h5py.Group) and _encoding(elem) == "dataframe":
            tables[key] = _read_dataframe(elem)
    return tables


# --------------------------------------------------------------------------------------
# dataset assembly
# --------------------------------------------------------------------------------------
def _read_dataset(
    f: h5py.File,
    name: str,
    source_kind: SourceKind,
    check_shape: Callable[[tuple[int, int]], None],
) -> SpatialDataset:
    if "X" not in f or "obs" not in f or "var" not in f:
        raise H5adFormatError("file is missing X, obs or var; is it an AnnData .h5ad file?")
    x_shape = _matrix_shape(f["X"])
    check_shape(x_shape)
    obs = _read_dataframe(f["obs"])
    var = _read_dataframe(f["var"])
    notes: list[str] = []

    x_counts: sp.csr_matrix | None = None
    counts_source: CountsSource = "none"
    x_matrix: sp.csr_matrix | None = None
    candidates: list[tuple[CountsSource, str, str | None]] = [
        ("layers/counts", "layers/counts", None),
        ("raw/X", "raw/X", "raw/var"),
        ("X", "X", None),
    ]
    for source, key, var_key in candidates:
        if key not in f:
            continue
        shape = _matrix_shape(f[key])
        if shape[0] != x_shape[0]:
            notes.append(f"Ignored {key}: {shape[0]} rows but X has {x_shape[0]}.")
            continue
        check_shape(shape)
        mat = _read_matrix(f[key])
        if key == "X":
            x_matrix = mat
        if detect_counts_status(mat) == "raw_counts":
            x_counts, counts_source = mat, source
            if var_key is not None:
                var = _read_dataframe(f[var_key])
            break
        if key != "X":
            notes.append(f"Ignored {key}: it does not contain raw integer counts.")

    if x_counts is not None:
        counts_status: CountsStatus = "raw_counts"
        x_expr = normalize_and_log1p(x_counts)
        if counts_source != "X":
            notes.append(f"Raw counts taken from {counts_source}; expression = log1p(CP10k).")
    else:
        assert x_matrix is not None
        counts_status = detect_counts_status(x_matrix)
        x_expr = x_matrix
        notes.append(
            "No raw integer counts found (checked layers['counts'], raw/X, X); "
            f"X is treated as {counts_status.replace('_', ' ')} and will not be re-normalized."
        )

    var.index, n_renamed = _make_unique(var.index.astype(str))
    if n_renamed:
        notes.append(f"Made {n_renamed} duplicate gene names unique (suffixes -1, -2, ...).")
    obs.index, n_obs_renamed = _make_unique(obs.index.astype(str))
    if n_obs_renamed:
        notes.append(f"Made {n_obs_renamed} duplicate barcodes unique.")

    obsm = _read_obsm(f, x_shape[0])
    return SpatialDataset(
        name=name,
        modality="spatial" if "spatial" in obsm else "single_cell",
        x_counts=x_counts,
        x_expr=x_expr,
        obs=obs,
        var=var,
        obsm=obsm,
        spatial_image=_read_spatial_image(f),
        counts_status=counts_status,
        source_kind=source_kind,
        counts_source=counts_source,
        uns_tables=_read_uns_tables(f),
        notes=tuple(notes),
    )


def load_h5ad_file(
    path: str | Path,
    name: str | None = None,
    *,
    is_wasm: bool = False,
    source_kind: SourceKind = "uploaded",
) -> SpatialDataset:
    """Read a local ``.h5ad`` file (already on the local filesystem / MEMFS)."""
    path = Path(path)
    enforce = is_wasm and source_kind == "uploaded"
    check_upload_limits(path.stat().st_size, is_wasm=enforce)

    def check_shape(shape: tuple[int, int]) -> None:
        check_upload_limits(n_obs=shape[0], n_vars=shape[1], is_wasm=enforce)

    try:
        f = h5py.File(path, "r")
    except OSError as err:
        raise H5adFormatError(
            f"Could not read {name or path.name!r} as an .h5ad (HDF5) file."
        ) from err
    with f:
        return _read_dataset(f, name or path.stem, source_kind, check_shape)


def load_h5ad_bytes(
    raw_bytes: bytes,
    name: str,
    is_wasm: bool,
    source_kind: SourceKind = "uploaded",
) -> SpatialDataset:
    """Load an ``.h5ad`` from bytes via a temp file (MEMFS in WASM) that is always removed.

    In WASM, uploads are rejected before parsing if the file exceeds 15 MB, and before
    reading any matrix if it has > 8,000 observations or > 25,000 genes.
    """
    if is_wasm and source_kind == "uploaded":
        check_upload_limits(len(raw_bytes), is_wasm=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".h5ad")
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(raw_bytes)
        return load_h5ad_file(tmp_path, name, is_wasm=is_wasm, source_kind=source_kind)
    finally:
        os.unlink(tmp_path)


# --------------------------------------------------------------------------------------
# curated asset fetching (local Path or WASM HTTP URL)
# --------------------------------------------------------------------------------------
def _validate_filename(filename: str) -> None:
    if not filename or "/" in filename or "\\" in filename or filename.startswith("."):
        raise ValueError(f"invalid curated asset filename: {filename!r}")


async def fetch_bytes(filename: str, base_location: str | PurePath) -> bytes:
    """Fetch a curated asset from ``base_location`` (``mo.notebook_location()/"public"/"data"``).

    Uses ``pyodide.http.pyfetch`` in WASM (where the location is an HTTP URL) and
    ``Path.read_bytes()`` locally.
    """
    _validate_filename(filename)
    if is_wasm():
        from pyodide.http import pyfetch  # type: ignore[import-not-found]

        url = f"{str(base_location).rstrip('/')}/{filename}"
        response = await pyfetch(url)
        if not response.ok:
            raise FileNotFoundError(f"HTTP {response.status} while fetching {url}")
        return await response.bytes()
    return (Path(base_location) / filename).read_bytes()


async def fetch_manifest(base_location: str | PurePath) -> dict[str, Any]:
    return json.loads((await fetch_bytes("manifest.json", base_location)).decode("utf-8"))


async def fetch_curated_dataset(
    filename: str, base_location: str | PurePath, name: str | None = None
) -> SpatialDataset:
    """Fetch and load a curated ``.h5ad`` (upload limits do not apply to curated data)."""
    raw = await fetch_bytes(filename, base_location)
    return load_h5ad_bytes(
        raw, name or Path(filename).stem, is_wasm=is_wasm(), source_kind="curated"
    )
