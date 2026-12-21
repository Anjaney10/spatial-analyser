"""Core data containers for spatial_analyser (completed in Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass(frozen=True)
class SpatialImage:
    image_rgb: np.ndarray          # uint8 (H, W, 3) downsampled lowres H&E
    scale_factor: float            # tissue_lowres_scalef: pixel = spot coord * scale_factor
    spot_diameter_px: float        # spot_diameter_fullres * scale_factor

@dataclass
class SpatialDataset:
    name: str
    modality: Literal["single_cell", "spatial"]
    x_counts: sp.csr_matrix        # float32 (n_obs, n_vars), raw counts if available
    x_expr: sp.csr_matrix | None   # float32 (n_obs, n_vars), log1p-normalized if precomputed
    obs: pd.DataFrame              # indexed by barcode str
    var: pd.DataFrame              # indexed by gene symbol str
    obsm: dict[str, np.ndarray]    # e.g., "X_umap", "X_pca", "spatial" (n_obs, 2)
    spatial_image: SpatialImage | None
    counts_status: Literal["raw_counts", "log_normalized", "scaled_or_negative"]
    source_kind: Literal["curated", "uploaded"]
