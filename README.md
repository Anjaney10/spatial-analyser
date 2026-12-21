# Spatial Analyser

Zero-install, client-side interactive teaching app for **single-cell and spatial transcriptomics**, built with [marimo](https://marimo.io) and exported to WebAssembly (Pyodide). Everything runs directly in the browser — no backend server, no login, and no local installation required for workshop attendees.

**Live workshop app:** `https://<username>.github.io/spatial_analyser/` *(replace `<username>` after enabling GitHub Pages)*

## Modes

### Atlas Explorer (instant view)
- Loads precomputed workshop datasets immediately with zero compute wait.
- Color cells or spots by categorical/metadata columns (`obs`) or searchable gene expression (`x_expr`).
- For spatial datasets, displays side-by-side **UMAP + H&E tissue overlay** (`go.Scattergl` WebGL) with spot size, opacity, and tissue-image toggles.
- **Linked selection:** box or lasso select on either plot to highlight the exact same barcodes on the other view, inspect cluster composition, and see the top 15 differentially expressed genes (selection vs rest).

### Pipeline Lab (interactive workflow)
Five progressive tabs with short pedagogical callouts and live parameter controls:
1. **QC & Filtering:** `min_genes`, `min_cells`, `max_pct_mt`, and optional `max_total_counts` cap with before/after counts and threshold plots.
2. **Normalization & HVGs:** library-size normalization (`target_sum`) + `log1p` (raw counts only) and Seurat-style highly variable gene selection with dispersion plot and top-20 ranked table.
3. **PCA, Clustering & Embedding:** randomized PCA (sliced interactively up to 50 PCs), cosine kNN graph, `igraph` Leiden clustering, PCA elbow plot, and 2D embedding (`PCA`, clearly labelled unfiltered `precomputed_umap` when present, or `t-SNE` gated behind a run button with a `~25–30s in browser` hint).
4. **Marker Genes:** blockwise one-vs-rest Wilcoxon rank-sum test with tie correction, Benjamini-Hochberg FDR, bounded `log2fc` display, cluster table, and marker dotplot.
5. **Spatial Analysis:** available for spatial datasets — grid/hex lattice, kNN, or radius neighbor graph; Moran's I on top HVGs with bar chart, table, and H&E gene overlay; and permutation-based neighborhood enrichment heatmap.

Includes a **Code Export Drawer** that previews and downloads a standalone, reproducible `scanpy` (+ `squidpy` for spatial) `.py` script synced to every active Pipeline Lab parameter.

## Curated Workshop Datasets

Generated offline by `scripts/prepare_datasets.py` (`apps/public/data/`), storing raw integer counts directly in `X` (`CSR`, `uint16` values, `int32` indices):

| File | Modality | Size | Cells/Spots × Genes | Default `max_pct_mt` | Median counts retained |
| --- | --- | --- | --- | --- | --- |
| `pbmc3k_workshop.h5ad` | Single-cell (PBMC 3k, 10x) | ~2.1 MB | 2,700 × 2,811 | `6.0%` | ~84.0% |
| `visium_hne_workshop.h5ad` | Spatial (Visium mouse brain + H&E) | ~4.6 MB | 2,688 × 2,611 | `50.0%` | ~57.9% |

**Gene subsetting & why `%MT` defaults differ:** To keep each file compact for browser download (< 5 MB), datasets retain top HVGs, top-expressed genes, canonical markers, and **all mitochondrial genes** while subsetting nuclear genes. Shrinking the total-count denominator inflates `%MT` relative to full-transcriptome tutorials — especially in Visium (~58% median counts retained vs ~84% in PBMC 3k) — so Pipeline Lab initializes `%MT` from `manifest.json` `qc_defaults` and explains this denominator effect inline.

The Visium H&E image is resized (≤ 1024 px) and cropped to the tissue bounds (`809 × 623`), with `obsm["spatial"]` shifted accordingly (offset recorded in `apps/public/data/manifest.json`).

## Upload Limits & `counts_status` Handling

### Browser (WASM) vs Local Limits
| Environment | File size | Cells / spots | Genes |
| --- | --- | --- | --- |
| Browser / WASM | ≤ **15 MB** | ≤ **8,000** | ≤ **25,000** |
| Local (`pixi run app`) | No Python-side limit* | No Python-side limit* | No Python-side limit* |

\*Python-side upload guards in `io.check_upload_limits` are disabled locally (the file picker buffer allows up to 500 MB; typical laptops handle ~250 MB / ~50,000 cells comfortably in memory). Files exceeding browser limits are rejected with an explicit message pointing to the local setup below.

### Scientific Integrity (`counts_status`)
On load, `spatial_analyser.io` searches `layers["counts"]` → `raw/X` → `X` for non-negative integer counts and assigns one of three states:
- **`raw_counts`:** Full Atlas Explorer and all 5 Pipeline Lab steps enabled.
- **`log_normalized`:** Allowed in Atlas Explorer; Pipeline Lab displays a warning banner, skips `normalize_total` / `log1p`, and omits `%MT` and total-count filter sliders.
- **`scaled_or_negative`:** Atlas Explorer only; Pipeline Lab is blocked with a pointer back to Atlas Explorer.

## Running Locally on Your Own Files

To analyze larger `.h5ad` files without the 15 MB browser limit:

1. Install [pixi](https://pixi.sh).
2. Clone the repository and launch the app:
   ```bash
   git clone https://github.com/<username>/spatial_analyser.git
   cd spatial_analyser
   pixi run app
   ```
   Use `pixi run edit` to open the notebook in marimo's editor. Both tasks pass `--no-sandbox` so they run directly inside the `pixi` environment without prompting for a separate `uv` sandbox.

## Developer & Reproducibility Commands

```bash
pixi run test                # Run unit and end-to-end tests (pytest)
pixi run lint                # Lint src, tests, scripts, and apps (ruff)
pixi run marimo check apps/spatial_analyser_app.py  # Validate marimo DAG

pixi run -e prep prep-data   # Rebuild curated .h5ad files & manifest.json (uses scanpy/squidpy)
pixi run -e prep test-parity # Verify HVG, Wilcoxon, and Moran's I parity vs scanpy/squidpy

pixi run build-wasm          # Export static WASM bundle to _site/ (--mode run --no-show-code -f --no-sandbox)
pixi run serve-wasm          # Serve _site/ locally at http://localhost:8000
```

## Runtime Architecture

The app runtime (`src/spatial_analyser/` and `apps/`) uses only WASM-safe packages (`marimo`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `h5py`, `igraph`, `plotly`, `Pillow`). `scanpy`, `squidpy`, `anndata`, and `leidenalg` are confined to the optional `prep` environment (`scripts/prepare_datasets.py` and parity tests) and generated text inside the `.py` code exporter.

Deployment is automated via [`.github/workflows/deploy_pages.yml`](.github/workflows/deploy_pages.yml): pushes to `main` verify tests, linting, `marimo check`, and `pixi run build-wasm`, write `_site/.nojekyll`, and deploy `_site/` to GitHub Pages.
