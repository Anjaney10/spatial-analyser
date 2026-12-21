"""Offline preparation of the curated workshop datasets (run with ``pixi run prep-data``).

Uses scanpy / squidpy / anndata -- allowed ONLY here, never in the app runtime.

Outputs (``apps/public/data/``):
* ``pbmc3k_workshop.h5ad``   -- 10x PBMC 3k, all 2,700 cells (QC can be taught), raw counts.
* ``visium_hne_workshop.h5ad`` -- 10x Visium adult mouse brain (H&E), 2,688 spots, raw counts.
* ``manifest.json``          -- dataset metadata for the app.

Both files store **raw integer counts directly in X** (no duplicate ``layers["counts"]``;
the app derives log1p(CP10k) on load) for a subset of ~2,500-3,500 genes chosen as:
top HVGs + most highly expressed genes (so per-cell library sizes and %MT stay close to
whole-transcriptome values) + canonical markers + all mitochondrial genes. Precomputed
``X_umap`` / ``leiden`` (and ``moranI`` for Visium) come from the full-transcriptome
standard scanpy recipe. X is written with compact unsigned-integer dtypes and HDF5
shuffle+gzip filters to stay under the 5 MB per-file budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "apps" / "public" / "data"
CACHE_DIR = REPO_ROOT / ".data_cache"
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PX = 1024
SEED = 0

RECIPE = (
    "scanpy on the full transcriptome: normalize_total(1e4) -> log1p -> "
    "highly_variable_genes(seurat, 2000) -> pca(50) -> neighbors(15, 30 PCs) -> umap -> "
    "leiden(igraph, resolution 1.0)"
)

PBMC_MARKERS = [
    "IL7R", "CCR7", "CD3D", "CD3E", "CD4", "IL32", "S100A4", "CD8A", "CD8B", "GZMK",
    "MS4A1", "CD79A", "CD79B", "CD14", "LYZ", "S100A8", "S100A9", "FCGR3A", "MS4A7",
    "GNLY", "NKG7", "GZMB", "PRF1", "KLRD1", "FCER1A", "CST3", "HLA-DRA", "PPBP", "PF4",
]
BRAIN_MARKERS = [
    "Hpca", "Prox1", "Calb2", "Ttr", "Mbp", "Plp1", "Mobp", "Nrgn", "Snap25", "Slc17a7",
    "Gad1", "Gad2", "Sst", "Pvalb", "Gfap", "Aqp4", "Olig2", "Ppp1r1b", "Penk", "Tac1",
    "Rgs4", "Rorb", "Cux2", "Satb2", "Bcl11b", "Tbr1", "Pcp4", "Nptxr", "Itpka", "Cck",
    "Hba-a1", "Hbb-bs", "Ptgds", "Cldn5", "Prkcd", "Tcf7l2", "Hap1", "Gal", "Avp", "Oxt",
]


# --------------------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------------------
def _reference_embedding(adata: ad.AnnData) -> ad.AnnData:
    """Standard scanpy recipe on a log-normalized copy; returns that copy."""
    lg = adata.copy()
    sc.pp.normalize_total(lg, target_sum=1e4)
    sc.pp.log1p(lg)
    sc.pp.highly_variable_genes(lg, flavor="seurat", n_top_genes=2000)
    sc.pp.pca(lg, n_comps=50, mask_var="highly_variable", random_state=SEED)
    sc.pp.neighbors(lg, n_neighbors=15, n_pcs=30, random_state=SEED)
    sc.tl.umap(lg, random_state=SEED)
    sc.tl.leiden(lg, flavor="igraph", n_iterations=2, directed=False, resolution=1.0,
                 random_state=SEED)
    return lg


def _select_genes(
    counts: ad.AnnData, lognorm: ad.AnnData, n_hvg: int, n_top_expr: int,
    markers: list[str], mt_prefix: str,
) -> list[str]:
    """Union of top HVGs (by normalized dispersion), top-expressed genes, markers, MT genes."""
    disp = lognorm.var["dispersions_norm"].fillna(-np.inf)
    hvgs = disp.sort_values(ascending=False).index[:n_hvg]
    totals = pd.Series(np.asarray(counts.X.sum(axis=0)).ravel(), index=counts.var_names)
    top_expr = totals.sort_values(ascending=False).index[:n_top_expr]
    present_markers = [g for g in markers if g in counts.var_names]
    missing = sorted(set(markers) - set(present_markers))
    if missing:
        print(f"  note: markers not in dataset: {missing}")
    mt = [g for g in counts.var_names if g.startswith(mt_prefix)]
    keep = set(hvgs) | set(top_expr) | set(present_markers) | set(mt)
    return [g for g in counts.var_names if g in keep]  # preserve original gene order


def _counts_retained(counts: ad.AnnData, genes: list[str]) -> float:
    full = np.asarray(counts.X.sum(axis=1)).ravel()
    sub = np.asarray(counts[:, genes].X.sum(axis=1)).ravel()
    return float(np.median(sub / np.maximum(full, 1)))


def _assert_integer_counts(x: sp.spmatrix) -> None:
    d = x.data
    if d.size and (d.min() < 0 or not np.allclose(d, np.round(d))):
        raise ValueError("expected raw integer counts")


def _compact_x(src: Path, dst: Path) -> None:
    """Copy an h5ad, rewriting X with the smallest unsigned dtypes + shuffle/gzip-9."""
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        for k, v in fin.attrs.items():
            fout.attrs[k] = v
        for key in fin:
            if key != "X":
                fin.copy(fin[key], fout, name=key)
        x_in = fin["X"]
        x_out = fout.create_group("X")
        for k, v in x_in.attrs.items():
            x_out.attrs[k] = v
        data = x_in["data"][()]
        indices = x_in["indices"][()]
        indptr = x_in["indptr"][()]
        u16_max = np.iinfo(np.uint16).max
        data_dtype = np.uint16 if data.max(initial=0) <= u16_max else np.uint32
        n_cols = int(x_in.attrs["shape"][1])
        # indices must stay int32/int64: scipy's compiled sparse routines (used by scanpy
        # when attendees open these files) reject uint16 indices. With shuffle+gzip the
        # extra bytes cost only ~30 KB; the uint16 *values* are fine for scipy.
        # indptr must use the SAME dtype as indices: anndata loads them as stored and
        # scipy's in-place routines (e.g. eliminate_zeros in sc.pp.calculate_qc_metrics)
        # reject mixed int32/int64 index arrays.
        fits_int32 = max(n_cols - 1, int(indptr[-1])) <= np.iinfo(np.int32).max
        idx_dtype = np.int32 if fits_int32 else np.int64
        compact_data = np.rint(data).astype(data_dtype)
        compact_indices = indices.astype(idx_dtype)
        # lossless-cast guards: counts must be non-negative integers that fit the dtype
        if data.min(initial=0) < 0 or not np.array_equal(compact_data, data):
            raise AssertionError(f"X/data does not fit {np.dtype(data_dtype).name} losslessly")
        if indices.max(initial=0) > np.iinfo(idx_dtype).max or not np.array_equal(
            compact_indices, indices
        ):
            raise AssertionError(f"X/indices do not fit {np.dtype(idx_dtype).name}")
        opts = {"compression": "gzip", "compression_opts": 9, "shuffle": True}
        x_out.create_dataset("data", data=compact_data, **opts)
        x_out.create_dataset("indices", data=compact_indices, **opts)
        x_out.create_dataset("indptr", data=indptr.astype(idx_dtype), **opts)


def _write(adata: ad.AnnData, path: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        raw_path = Path(tmp) / "raw.h5ad"
        adata.write_h5ad(raw_path, compression="gzip", compression_opts=9)
        _compact_x(raw_path, path)
    back = ad.read_h5ad(path)  # round-trip check with real anndata
    if (back.X != adata.X).nnz or back.shape != adata.shape:
        raise AssertionError(f"round-trip mismatch for {path.name}")
    # the file must be directly usable by scipy/scanpy (in-place sparse routines)
    if back.X.indices.dtype != back.X.indptr.dtype:
        raise AssertionError(f"{path.name}: indices/indptr dtypes differ")
    back.X.eliminate_zeros()
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise SystemExit(f"{path.name} is {size / 1024**2:.2f} MB > 5 MB budget")
    return size


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------
# PBMC 3k
# --------------------------------------------------------------------------------------
def prepare_pbmc(n_hvg: int, n_top_expr: int) -> dict:
    print("PBMC 3k: loading")
    counts = sc.datasets.pbmc3k()
    counts.var_names_make_unique()
    _assert_integer_counts(counts.X)
    labels = sc.datasets.pbmc3k_processed().obs["louvain"].astype(str)

    lognorm = _reference_embedding(counts)
    genes = _select_genes(counts, lognorm, n_hvg, n_top_expr, PBMC_MARKERS, "MT-")
    retained = _counts_retained(counts, genes)

    cell_type = labels.reindex(counts.obs_names).fillna("Low quality (excluded in reference)")
    out = ad.AnnData(
        X=sp.csr_matrix(counts[:, genes].X, dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(cell_type),
                "leiden": lognorm.obs["leiden"].astype("category"),
            },
            index=counts.obs_names.astype(str),
        ),
        var=pd.DataFrame({"gene_ids": counts.var.loc[genes, "gene_ids"].astype(str)},
                         index=pd.Index(genes, dtype=str)),
        obsm={"X_umap": lognorm.obsm["X_umap"].astype(np.float32)},
    )
    path = OUT_DIR / "pbmc3k_workshop.h5ad"
    size = _write(out, path)
    print(f"  {out.n_obs} cells x {out.n_vars} genes, median counts retained "
          f"{retained:.1%}, {size:,} bytes")
    return {
        "id": "pbmc3k",
        "filename": path.name,
        "title": "PBMC 3k (10x Genomics)",
        "modality": "single_cell",
        "organism": "Homo sapiens",
        "technology": "10x Chromium 3' v1",
        "n_obs": int(out.n_obs),
        "n_vars": int(out.n_vars),
        "size_bytes": size,
        "sha256": _sha256(path),
        "annotation_key": "cell_type",
        "default_color_by": "cell_type",
        "obs_columns": list(out.obs.columns),
        "obsm_keys": list(out.obsm.keys()),
        "median_fraction_counts_retained": round(retained, 4),
        # %MT on the shipped gene subset is ~1.2x the full-transcriptome value (MT genes
        # are all kept, the denominator shrinks); 6% here ~ the scanpy tutorial's 5%.
        "qc_defaults": {"min_genes": 200, "min_cells": 3, "max_pct_mt": 6.0},
        "description": (
            "~2,700 peripheral blood mononuclear cells from a healthy donor. All cells are "
            "kept (including low-quality ones) so QC filtering can be explored; cell types "
            "come from the scanpy PBMC3k tutorial (cells that failed its QC are labelled "
            "'Low quality (excluded in reference)')."
        ),
        "source": "scanpy.datasets.pbmc3k() + pbmc3k_processed() louvain labels",
        "precomputed": RECIPE,
    }


# --------------------------------------------------------------------------------------
# Visium H&E mouse brain
# --------------------------------------------------------------------------------------
def _resized_cropped_image(
    adata: ad.AnnData, library_id: str, spatial: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """Resize the hires H&E to <= MAX_IMAGE_PX, then crop to the tissue (spots + margin).

    Returns ``(image, lowres_scalef, offset_fullres)``. Cropping drops empty slide area
    (~half the pixels) without losing resolution; the caller must subtract
    ``offset_fullres`` from ``obsm["spatial"]`` so ``pixel = spatial * scalef`` still holds.
    """
    lib = adata.uns["spatial"][library_id]
    img = np.asarray(lib["images"]["hires"])
    scalef = float(lib["scalefactors"]["tissue_hires_scalef"])
    spot_fullres = float(lib["scalefactors"]["spot_diameter_fullres"])
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    img = img[..., :3]
    h, w = img.shape[:2]
    ratio = min(1.0, MAX_IMAGE_PX / max(h, w))
    new_size = (round(w * ratio), round(h * ratio))
    resized = np.asarray(Image.fromarray(img).resize(new_size, Image.LANCZOS))
    scalef *= new_size[1] / h

    px = spatial * scalef
    margin = 3 * spot_fullres * scalef
    x0, y0 = (max(0, int(np.floor(px[:, i].min() - margin))) for i in (0, 1))
    x1 = min(resized.shape[1], int(np.ceil(px[:, 0].max() + margin)))
    y1 = min(resized.shape[0], int(np.ceil(px[:, 1].max() + margin)))
    cropped = np.ascontiguousarray(resized[y0:y1, x0:x1])
    return cropped, scalef, np.array([x0, y0], dtype=np.float64) / scalef


def prepare_visium(n_hvg: int, n_top_expr: int, n_moran: int) -> dict:
    import squidpy as sq

    print("Visium H&E: loading")
    src = sq.datasets.visium_hne_adata(path=CACHE_DIR / "visium_hne_adata.h5ad")
    library_id = next(iter(src.uns["spatial"]))
    counts = ad.AnnData(X=sp.csr_matrix(src.raw.X, dtype=np.float32),
                        obs=src.obs[["cluster"]].copy(), var=src.raw.var.copy())
    counts.var_names_make_unique()
    counts.obsm["spatial"] = np.asarray(src.obsm["spatial"], dtype=np.float64)
    _assert_integer_counts(counts.X)

    lognorm = _reference_embedding(counts)
    genes = _select_genes(counts, lognorm, n_hvg, n_top_expr, BRAIN_MARKERS, "mt-")
    retained = _counts_retained(counts, genes)

    # Moran's I (analytical) on the top HVGs that are part of the shipped gene subset
    sq.gr.spatial_neighbors(lognorm, coord_type="grid", n_neighs=6)
    hvg_rank = lognorm.var.loc[lognorm.var["highly_variable"], "dispersions_norm"]
    moran_genes = [g for g in hvg_rank.sort_values(ascending=False).index if g in set(genes)]
    moran_genes = moran_genes[:n_moran]
    sq.gr.spatial_autocorr(lognorm, mode="moran", genes=moran_genes, n_perms=None,
                           seed=SEED)
    moran = lognorm.uns["moranI"][["I", "pval_norm", "var_norm", "pval_norm_fdr_bh"]]
    moran = moran.astype(np.float64).sort_values("I", ascending=False)

    image, lowres_scalef, offset_fullres = _resized_cropped_image(
        src, library_id, counts.obsm["spatial"]
    )
    spot_diameter = float(src.uns["spatial"][library_id]["scalefactors"]["spot_diameter_fullres"])
    out = ad.AnnData(
        X=sp.csr_matrix(counts[:, genes].X, dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cluster": counts.obs["cluster"].astype("category"),
                "leiden": lognorm.obs["leiden"].astype("category"),
            },
            index=counts.obs_names.astype(str),
        ),
        var=pd.DataFrame(index=pd.Index(genes, dtype=str)),
        obsm={
            "spatial": counts.obsm["spatial"] - offset_fullres,
            "X_umap": lognorm.obsm["X_umap"].astype(np.float32),
        },
        uns={
            "spatial": {
                library_id: {
                    "images": {"lowres": image},
                    "scalefactors": {
                        "tissue_lowres_scalef": lowres_scalef,
                        "spot_diameter_fullres": spot_diameter,
                    },
                }
            },
            "moranI": moran,
        },
    )
    path = OUT_DIR / "visium_hne_workshop.h5ad"
    size = _write(out, path)
    print(f"  {out.n_obs} spots x {out.n_vars} genes, image {image.shape}, median counts "
          f"retained {retained:.1%}, Moran's I on {len(moran)} genes, {size:,} bytes")
    return {
        "id": "visium_hne",
        "filename": path.name,
        "title": "Visium H&E: adult mouse brain (10x Genomics)",
        "modality": "spatial",
        "organism": "Mus musculus",
        "technology": "10x Visium (coronal section, H&E)",
        "n_obs": int(out.n_obs),
        "n_vars": int(out.n_vars),
        "size_bytes": size,
        "sha256": _sha256(path),
        "annotation_key": "cluster",
        "default_color_by": "cluster",
        "obs_columns": list(out.obs.columns),
        "obsm_keys": list(out.obsm.keys()),
        "image_shape": list(image.shape),
        "image_note": (
            "hires H&E resized to <= 1024 px then cropped to the tissue; obsm['spatial'] "
            "was shifted by -spatial_offset_fullres so pixel = spatial * tissue_lowres_scalef"
        ),
        "spatial_offset_fullres": [round(float(v), 3) for v in offset_fullres],
        "n_moran_genes": int(len(moran)),
        "median_fraction_counts_retained": round(retained, 4),
        # Mouse-brain Visium is MT-rich (full-transcriptome median ~16%) and the subset
        # inflates %MT ~1.8x (median ~28%); 50% only removes clear outliers.
        "qc_defaults": {"min_genes": 200, "min_cells": 3, "max_pct_mt": 50.0},
        "description": (
            "Coronal section of the adult mouse brain with an H&E image. Spot annotations "
            "('cluster') are the anatomical regions provided by squidpy; Moran's I was "
            "computed on the top highly variable genes with a 6-neighbour hexagonal grid."
        ),
        "source": "squidpy.datasets.visium_hne_adata() (raw counts from .raw.X)",
        "precomputed": RECIPE + "; squidpy spatial_neighbors(grid, 6) + spatial_autocorr(moran)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Gene-subset budgets. Visium spots are ~6x denser than PBMC cells, so it trades
    # top-expressed (dense) genes for sparser HVGs to fit in 5 MB next to the H&E image.
    parser.add_argument("--pbmc-n-hvg", type=int, default=2000)
    parser.add_argument("--pbmc-top-expr", type=int, default=1000)
    parser.add_argument("--visium-n-hvg", type=int, default=2400)
    parser.add_argument("--visium-top-expr", type=int, default=250)
    parser.add_argument("--n-moran", type=int, default=1000)
    args = parser.parse_args()

    CACHE_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.datasetdir = CACHE_DIR
    sc.settings.verbosity = 0

    entries = [
        prepare_pbmc(args.pbmc_n_hvg, args.pbmc_top_expr),
        prepare_visium(args.visium_n_hvg, args.visium_top_expr, args.n_moran),
    ]
    manifest = {
        "schema_version": 1,
        "generated_by": "scripts/prepare_datasets.py",
        "versions": {
            "scanpy": sc.__version__,
            "squidpy": __import__("squidpy").__version__,
            "anndata": ad.__version__,
        },
        "counts_storage": (
            "raw integer counts in X (CSR: uint16 values, int32 indices, shuffle+gzip); "
            "no layers"
        ),
        "datasets": entries,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    keep = OUT_DIR / ".gitkeep"
    if keep.exists():
        keep.unlink()
    print("wrote", OUT_DIR / "manifest.json")


if __name__ == "__main__":
    main()
