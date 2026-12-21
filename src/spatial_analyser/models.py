"""Immutable data containers shared by the compute engine and the marimo app.

All containers are ``frozen`` dataclasses: marimo cells must never mutate a dataset in
place. Derive new objects with :func:`dataclasses.replace` instead. ``eq=False`` keeps
dataclass equality from attempting element-wise comparisons of arrays / DataFrames.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

Modality = Literal["single_cell", "spatial"]
CountsStatus = Literal["raw_counts", "log_normalized", "scaled_or_negative"]
CountsSource = Literal["layers/counts", "raw/X", "X", "none"]
SourceKind = Literal["curated", "uploaded"]
EmbeddingMethod = Literal["pca", "tsne", "precomputed_umap"]


def _frozen_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True, eq=False)
class SpatialImage:
    """A downsampled tissue image aligned to the spot coordinates in ``obsm["spatial"]``."""

    image_rgb: np.ndarray  # uint8 (H, W, 3)
    scale_factor: float  # pixel = spot coord * scale_factor
    spot_diameter_px: float  # spot_diameter_fullres * scale_factor
    library_id: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.image_rgb.shape[0]), int(self.image_rgb.shape[1])


@dataclass(frozen=True, eq=False)
class SpatialDataset:
    """A lightweight, read-only stand-in for AnnData (no anndata dependency in WASM).

    ``x_counts`` holds raw integer counts when any were found (``counts_status ==
    "raw_counts"``), otherwise ``None``. ``x_expr`` is always the matrix used for
    display: log1p(normalize_total) of the counts when counts exist, else the file's
    own ``X`` (already log-normalized or scaled).
    """

    name: str
    modality: Modality
    x_counts: sp.csr_matrix | None  # float32 (n_obs, n_vars)
    x_expr: sp.csr_matrix  # float32 (n_obs, n_vars)
    obs: pd.DataFrame  # indexed by barcode (str)
    var: pd.DataFrame  # indexed by gene symbol (str)
    obsm: Mapping[str, np.ndarray]  # e.g. "X_umap", "X_pca", "spatial" -> (n_obs, k)
    spatial_image: SpatialImage | None
    counts_status: CountsStatus
    source_kind: SourceKind
    counts_source: CountsSource = "none"
    uns_tables: Mapping[str, pd.DataFrame] = field(default_factory=dict)  # e.g. "moranI"
    notes: tuple[str, ...] = ()  # human-readable load-time notes shown in the UI

    def __post_init__(self) -> None:
        object.__setattr__(self, "obsm", _frozen_mapping(self.obsm))
        object.__setattr__(self, "uns_tables", _frozen_mapping(self.uns_tables))
        n_obs, n_vars = self.x_expr.shape
        if len(self.obs) != n_obs or len(self.var) != n_vars:
            raise ValueError(
                f"obs/var lengths ({len(self.obs)}, {len(self.var)}) do not match "
                f"matrix shape ({n_obs}, {n_vars})"
            )
        if self.x_counts is not None and self.x_counts.shape != self.x_expr.shape:
            raise ValueError("x_counts and x_expr must have the same shape")
        for key, arr in self.obsm.items():
            if arr.shape[0] != n_obs:
                raise ValueError(f"obsm[{key!r}] has {arr.shape[0]} rows, expected {n_obs}")

    @property
    def n_obs(self) -> int:
        return int(self.x_expr.shape[0])

    @property
    def n_vars(self) -> int:
        return int(self.x_expr.shape[1])

    @property
    def has_raw_counts(self) -> bool:
        return self.counts_status == "raw_counts" and self.x_counts is not None

    @property
    def has_spatial(self) -> bool:
        return "spatial" in self.obsm


@dataclass(frozen=True)
class PipelineParams:
    """Every user-tunable Pipeline Lab parameter (also drives the ``.py`` code exporter)."""

    # QC / filtering
    min_genes: int = 200
    min_cells: int = 3
    max_pct_mt: float = 20.0
    max_total_counts: int | None = None
    # normalization + HVG
    target_sum: float = 1e4
    n_top_genes: int = 2000
    # PCA / graph / clustering / embedding
    n_pcs: int = 30
    n_neighbors: int = 15
    leiden_resolution: float = 1.0
    embedding_method: EmbeddingMethod = "pca"
    random_state: int = 0
    # markers
    n_marker_genes: int = 10
    # spatial
    spatial_n_neighbors: int = 6
    n_morans_genes: int = 100
    n_permutations: int = 100

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, eq=False)
class PipelineResult:
    """Outputs of the Pipeline Lab steps; later steps stay ``None`` until run."""

    params: PipelineParams
    dataset: SpatialDataset  # filtered + normalized dataset
    qc_obs: pd.DataFrame | None = None  # per-cell QC metrics (pre-filter)
    hvg_table: pd.DataFrame | None = None  # per-gene means/dispersions/highly_variable_rank
    x_pca: np.ndarray | None = None  # (n_obs, n_pcs)
    pca_variance_ratio: np.ndarray | None = None
    knn_graph: sp.csr_matrix | None = None  # (n_obs, n_obs) connectivities
    leiden_labels: pd.Series | None = None  # categorical, indexed by barcode
    embedding_2d: np.ndarray | None = None  # (n_obs, 2)
    markers: pd.DataFrame | None = None  # long-format marker table


@dataclass(frozen=True, eq=False)
class SpatialResult:
    """Outputs of the spatial statistics step."""

    params: PipelineParams
    spatial_graph: sp.csr_matrix  # (n_obs, n_obs) binary/weighted adjacency
    morans: pd.DataFrame | None = None  # gene-indexed: I, z, pval, fdr
    nhood_zscore: np.ndarray | None = None  # (n_categories, n_categories)
    nhood_categories: tuple[str, ...] = ()
