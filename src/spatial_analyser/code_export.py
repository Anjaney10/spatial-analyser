"""Generate a standalone, reproducible scanpy (+ squidpy) script from the app's settings.

The generated text uses scanpy/squidpy; this module itself only builds strings (no
imports of either), so it is WASM-safe. The script mirrors the app's order of operations:
QC on all cells -> cell filter -> gene filter -> normalize/log1p -> Seurat HVGs -> PCA on
HVGs (no scaling) -> cosine kNN -> Leiden (igraph, modularity) -> 2D embedding ->
Wilcoxon markers -> (spatial) Moran's I on top HVGs + neighbourhood enrichment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import PurePath
from typing import Any

from spatial_analyser.models import CountsSource, CountsStatus, Modality, PipelineParams

SCANPY_MIN_VERSION = "1.10"


@dataclass(frozen=True)
class ExportMeta:
    """Dataset facts the script needs (built from a SpatialDataset or a plain dict)."""

    filename: str
    name: str = ""
    modality: Modality = "single_cell"
    counts_status: CountsStatus = "raw_counts"
    counts_source: CountsSource = "X"
    annotation_key: str | None = None  # e.g. "cell_type" / "cluster", also coloured
    nhood_key: str = "leiden"  # labels used for neighbourhood enrichment
    spatial_coord_type: str = "grid"

    @classmethod
    def from_any(cls, meta: ExportMeta | Mapping[str, Any]) -> ExportMeta:
        if isinstance(meta, ExportMeta):
            return meta
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in meta.items() if k in known})

    @classmethod
    def from_dataset(cls, dataset, filename: str, annotation_key: str | None = None,
                     nhood_key: str = "leiden") -> ExportMeta:
        return cls(filename=filename, name=dataset.name, modality=dataset.modality,
                   counts_status=dataset.counts_status, counts_source=dataset.counts_source,
                   annotation_key=annotation_key, nhood_key=nhood_key)


def _comment_safe(text: str) -> str:
    """Single line, no quotes/backslashes: safe inside the script's docstring."""
    text = re.sub(r"[\r\n]+", " ", str(text)).replace("\\", "/")
    return text.replace('"', "'").strip()


def _const(name: str, value: Any) -> str:
    return f"{name} = {value!r}"


def generate_scanpy_script(
    params: PipelineParams, dataset_meta: ExportMeta | Mapping[str, Any]
) -> str:
    """Return the full script text (PEP 8, parseable with ``ast.parse``)."""
    meta = ExportMeta.from_any(dataset_meta)
    if meta.counts_status == "scaled_or_negative":
        raise ValueError(
            "Scaled / negative data cannot be re-run from the start (no raw counts); "
            "the Pipeline Lab is disabled for this dataset, so there is no script to export."
        )
    if meta.annotation_key is not None and not meta.annotation_key.strip():
        raise ValueError("annotation_key must be a non-empty column name")
    raw = meta.counts_status == "raw_counts"
    spatial = meta.modality == "spatial"
    stem = PurePath(meta.filename).stem or "dataset"
    out_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)  # safe inside a string literal
    colour_keys = ["leiden"] + ([meta.annotation_key] if meta.annotation_key else [])

    lines: list[str] = []
    add = lines.append
    add('"""Reproducible analysis exported from Spatial Analyser.')
    add("")
    add(f"Dataset: {_comment_safe(meta.name or meta.filename)} ({meta.modality}, "
        f"{meta.counts_status})")
    add(f"Requires scanpy>={SCANPY_MIN_VERSION}"
        + (" and squidpy" if spatial else "") + ". Figures are saved as PNG files.")
    add("")
    add("Note: the app's kNN graph uses cosine distances with its own edge weighting, so")
    add("Leiden labels can differ slightly from this script; the steps and parameters are")
    add("the same.")
    add('"""')
    add("")
    add("import matplotlib")
    add("")
    add('matplotlib.use("Agg")  # headless; remove to show plots interactively')
    add("")
    add("import matplotlib.pyplot as plt  # noqa: E402")
    add("import scanpy as sc  # noqa: E402")
    if spatial:
        add("import squidpy as sq  # noqa: E402")
    add("")
    add("# ---- parameters (exactly as set in the app) " + "-" * 32)
    add(_const("DATA_PATH", meta.filename))
    add(_const("MIN_GENES", params.min_genes))
    add(_const("MIN_CELLS", params.min_cells))
    if raw:
        add(_const("MAX_PCT_MT", params.max_pct_mt))
        add(_const("MAX_TOTAL_COUNTS", params.max_total_counts))
    else:
        add("# (no % MT / total-count thresholds: they need raw counts)")
    add(_const("TARGET_SUM", params.target_sum))
    add(_const("N_TOP_GENES", params.n_top_genes))
    add(_const("N_PCS", params.n_pcs))
    add(_const("N_NEIGHBORS", params.n_neighbors))
    add(_const("LEIDEN_RESOLUTION", params.leiden_resolution))
    add(_const("EMBEDDING", params.embedding_method))
    add(_const("RANDOM_STATE", params.random_state))
    add(_const("N_MARKER_GENES", params.n_marker_genes))
    if spatial:
        add(_const("SPATIAL_N_NEIGHBORS", params.spatial_n_neighbors))
        add(_const("SPATIAL_COORD_TYPE", meta.spatial_coord_type))
        add(_const("N_MORANS_GENES", params.n_morans_genes))
        add(_const("N_PERMUTATIONS", params.n_permutations))
        add(_const("NHOOD_KEY", meta.nhood_key))
    add(_const("COLOR_KEYS", colour_keys))
    add("")
    add("sc.settings.verbosity = 1")
    add("")
    add("# ---- load " + "-" * 66)
    add("adata = sc.read_h5ad(DATA_PATH)")
    add("adata.var_names_make_unique()")
    if meta.counts_source == "layers/counts":
        add('adata.X = adata.layers["counts"].copy()  # raw counts live in layers["counts"]')
    elif meta.counts_source == "raw/X":
        add("adata = adata.raw.to_adata()  # raw counts live in adata.raw")
        add("adata.var_names_make_unique()")
    add("")
    add("# ---- quality control " + "-" * 55)
    add('adata.var["mt"] = adata.var_names.str.match(r"^(MT-|mt-)")')
    add('sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False,')
    add("                           inplace=True)")
    add('keep = adata.obs["n_genes_by_counts"] >= MIN_GENES')
    if raw:
        add("if MAX_PCT_MT is not None:")
        add('    keep &= adata.obs["pct_counts_mt"] <= MAX_PCT_MT')
        add("if MAX_TOTAL_COUNTS is not None:")
        add('    keep &= adata.obs["total_counts"] <= MAX_TOTAL_COUNTS')
    else:
        add("# No raw counts: total-count and % MT filters are skipped (they are only")
        add("# meaningful on raw counts).")
    add("adata = adata[keep.to_numpy()].copy()")
    add("sc.pp.filter_genes(adata, min_cells=MIN_CELLS)")
    add('print(f"after QC: {adata.n_obs} cells x {adata.n_vars} genes")')
    add("")
    add("# ---- normalization " + "-" * 57)
    if raw:
        add("sc.pp.normalize_total(adata, target_sum=TARGET_SUM)")
        add("sc.pp.log1p(adata)")
    else:
        add("# This dataset is already log-normalized, so normalize_total/log1p are NOT")
        add("# applied again (doing so would distort the data):")
        add("# sc.pp.normalize_total(adata, target_sum=TARGET_SUM)")
        add("# sc.pp.log1p(adata)")
    add("")
    add("# ---- highly variable genes, PCA, neighbours, Leiden " + "-" * 23)
    add('sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=N_TOP_GENES)')
    add('sc.pp.pca(adata, n_comps=N_PCS, mask_var="highly_variable",')
    add("          random_state=RANDOM_STATE)")
    add("sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS, metric=\"cosine\",")
    add("                random_state=RANDOM_STATE)")
    add('sc.tl.leiden(adata, resolution=LEIDEN_RESOLUTION, flavor="igraph", n_iterations=2,')
    add("             directed=False, random_state=RANDOM_STATE)")
    add("sc.pl.pca_variance_ratio(adata, n_pcs=N_PCS, show=False)")
    add('plt.savefig("pca_elbow.png", dpi=150, bbox_inches="tight")')
    add("")
    add("# ---- 2D embedding " + "-" * 58)
    add('if EMBEDDING == "tsne":')
    add("    sc.tl.tsne(adata, n_pcs=N_PCS, random_state=RANDOM_STATE)")
    add("    sc.pl.tsne(adata, color=COLOR_KEYS, show=False)")
    add('elif EMBEDDING == "precomputed_umap":')
    add("    # precomputed UMAP shipped with the file (not recomputed from these settings)")
    add("    sc.pl.umap(adata, color=COLOR_KEYS, show=False)")
    add("else:")
    add("    sc.pl.pca(adata, color=COLOR_KEYS, show=False)")
    add('plt.savefig(f"embedding_{EMBEDDING}.png", dpi=150, bbox_inches="tight")')
    add("")
    add("# ---- marker genes (Wilcoxon rank-sum, one vs rest) " + "-" * 25)
    add('sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", tie_correct=True)')
    add('markers = sc.get.rank_genes_groups_df(adata, group=None)')
    add('markers.to_csv("markers_leiden.csv", index=False)')
    add("sc.pl.rank_genes_groups_dotplot(adata, n_genes=N_MARKER_GENES, show=False)")
    add('plt.savefig("markers_dotplot.png", dpi=150, bbox_inches="tight")')
    if spatial:
        add("")
        add("# ---- spatial statistics " + "-" * 52)
        add("sq.gr.spatial_neighbors(adata, coord_type=SPATIAL_COORD_TYPE,")
        add("                        n_neighs=SPATIAL_N_NEIGHBORS)")
        add('hvg = adata.var.loc[adata.var["highly_variable"], "dispersions_norm"]')
        add("top_hvgs = list(hvg.sort_values(ascending=False).index[:N_MORANS_GENES])")
        add('sq.gr.spatial_autocorr(adata, mode="moran", genes=top_hvgs, n_perms=None)')
        add('print(adata.uns["moranI"].head(20))')
        add("sq.gr.nhood_enrichment(adata, cluster_key=NHOOD_KEY, n_perms=N_PERMUTATIONS,")
        add("                       seed=RANDOM_STATE)")
        add("sq.pl.nhood_enrichment(adata, cluster_key=NHOOD_KEY)")
        add('plt.savefig("nhood_enrichment.png", dpi=150, bbox_inches="tight")')
        add('top_spatial = list(adata.uns["moranI"].index[:3])')
        add("# use whichever tissue image the file has (hires preferred); none -> coords only")
        add('library = next(iter(adata.uns.get("spatial", {}).values()), {})')
        add('images = library.get("images", {})')
        add("if images:")
        add('    res_key = "hires" if "hires" in images else next(iter(images))')
        add("    image_kwargs = {\"img_res_key\": res_key}")
        add("else:")
        add('    image_kwargs = {"img": False, "shape": None}')
        add("sq.pl.spatial_scatter(adata, color=COLOR_KEYS + top_spatial, **image_kwargs)")
        add('plt.savefig("spatial.png", dpi=150, bbox_inches="tight")')
    add("")
    add("# ---- save " + "-" * 66)
    add(f'adata.write_h5ad("{out_stem}_analysed.h5ad")')
    add("")
    return "\n".join(lines)
