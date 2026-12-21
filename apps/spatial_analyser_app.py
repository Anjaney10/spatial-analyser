# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "pandas",
#     "scikit-learn",
#     "h5py",
#     "igraph",
#     "plotly",
#     "pillow",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Spatial Analyser")


@app.cell
async def _():
    # Ensure Pyodide has every runtime package (marimo's auto-packed wheel omits Requires-Dist).
    # Use a non-underscore name so marimo creates a real DAG edge before the imports cell.
    import importlib.util
    import sys

    if sys.platform == "emscripten":
        import micropip  # type: ignore[import-not-found]

        _required = (
            ("plotly", "plotly"),
            ("h5py", "h5py"),
            ("igraph", "igraph"),
            ("sklearn", "scikit-learn"),
            ("PIL", "pillow"),
        )
        _missing = [pkg for mod, pkg in _required if importlib.util.find_spec(mod) is None]
        if _missing:
            await micropip.install(_missing)
    wasm_ready = True
    return (wasm_ready,)


@app.cell
def _(wasm_ready):
    _ = wasm_ready
    import pathlib

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import scipy.sparse as sp

    # Explicit static imports so `marimo export html-wasm` bundles every submodule.
    import spatial_analyser
    from spatial_analyser import (
        code_export,
        embedding,
        io,
        markers,
        models,
        plots,
        preprocess,
        spatial,
    )

    return (
        code_export,
        embedding,
        go,
        io,
        markers,
        mo,
        models,
        np,
        pathlib,
        pd,
        plots,
        preprocess,
        sp,
        spatial,
        spatial_analyser,
    )


@app.cell
def _(io, mo, np, pd, plots, sp):
    # Pure UI helper functions (no state mutation).
    def extract_barcodes(points) -> frozenset[str]:
        """Extract unique cell/spot barcodes from a mo.ui.plotly selection payload."""
        out: set[str] = set()
        for pt in points or ():
            if not isinstance(pt, dict):
                continue
            cd = pt.get("customdata")
            if isinstance(cd, (list, tuple)):
                if len(cd) > 0 and cd[0] is not None:
                    out.add(str(cd[0]))
            elif isinstance(cd, np.ndarray):
                if cd.size > 0:
                    out.add(str(cd.flat[0]))
            elif cd is not None:
                out.add(str(cd))
        return frozenset(out)

    def summarize_selection_genes(
        x_expr: sp.csr_matrix,
        var_names: pd.Index,
        obs_index: pd.Index,
        selected_barcodes: frozenset[str],
        top_n: int = 15,
    ) -> pd.DataFrame:
        """Top differentially expressed genes (selection vs rest), computed sparsely."""
        idx_map = {str(b): i for i, b in enumerate(obs_index)}
        sel_idx = np.asarray(
            sorted(idx_map[b] for b in selected_barcodes if b in idx_map), dtype=np.int64
        )
        n_obs = x_expr.shape[0]
        n_sel = sel_idx.size
        n_rest = n_obs - n_sel
        if n_sel == 0 or n_rest == 0:
            return pd.DataFrame()

        x_sel = sp.csr_matrix(x_expr[sel_idx], dtype=np.float64)
        sel_sum = np.asarray(x_sel.sum(axis=0), dtype=np.float64).ravel()
        tot_sum = np.asarray(x_expr.sum(axis=0), dtype=np.float64).ravel()
        mean_in = sel_sum / n_sel
        mean_out = np.maximum((tot_sum - sel_sum) / n_rest, 0.0)
        diff = mean_in - mean_out
        log2fc = np.log2((np.expm1(mean_in) + 1e-9) / (np.expm1(mean_out) + 1e-9))

        det_sel = x_sel.copy()
        det_sel.data = (det_sel.data > 0).astype(np.float64)
        pct_in = np.asarray(det_sel.sum(axis=0), dtype=np.float64).ravel() / n_sel

        order = np.argsort(-diff, kind="stable")[:top_n]
        return pd.DataFrame(
            {
                "gene": [str(var_names[i]) for i in order],
                "mean_in": np.round(mean_in[order], 3),
                "mean_out": np.round(mean_out[order], 3),
                "diff": np.round(diff[order], 3),
                "log2fc": [plots.format_log2fc(float(log2fc[i])) for i in order],
                "pct_in": [f"{100.0 * pct_in[i]:.1f}%" for i in order],
            }
        )

    def make_composition_figure(
        labels: pd.Series,
        selected_mask: np.ndarray | None,
        color_label: str,
        title: str,
        go_mod,
    ):
        """Bar chart of cluster/category counts (for selection or full dataset)."""
        cat = pd.Categorical(labels.astype(object).where(labels.notna(), "NA"))
        df_tmp = pd.DataFrame({"cat": cat})
        if selected_mask is not None and selected_mask.any():
            df_sel = df_tmp.loc[selected_mask]
            counts = (
                df_sel.groupby("cat", observed=True)
                .size()
                .reindex(cat.categories, fill_value=0)
            )
        else:
            counts = (
                df_tmp.groupby("cat", observed=True)
                .size()
                .reindex(cat.categories, fill_value=0)
            )
        total = max(int(counts.sum()), 1)
        pcts = [100.0 * int(v) / total for v in counts.to_numpy()]
        cats = [str(c) for c in counts.index]
        colors = [plots.discrete_color(i) for i in range(len(cats))]
        fig = go_mod.Figure(
            go_mod.Bar(
                x=cats,
                y=counts.to_numpy(),
                marker_color=colors,
                customdata=np.column_stack([cats, pcts]),
                hovertemplate=(
                    f"{color_label}: %{{customdata[0]}}<br>"
                    "count: %{y:,}<br>share: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            template=plots.TEMPLATE,
            paper_bgcolor="white",
            plot_bgcolor="white",
            title={"text": title, "x": 0.01, "xanchor": "left"},
            margin={"l": 45, "r": 15, "t": 45, "b": 70},
            height=290,
            showlegend=False,
        )
        fig.update_xaxes(tickangle=-35, title=None)
        fig.update_yaxes(title="cells / spots", rangemode="tozero")
        return fig

    def preferred_obs_columns(obs: pd.DataFrame) -> list[str]:
        """Return categorical/string/low-cardinality columns first for color-by."""
        preferred: list[str] = []
        other: list[str] = []
        for col in obs.columns:
            dtype = obs[col].dtype
            if (
                isinstance(dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
                or obs[col].nunique(dropna=True) <= 50
            ):
                preferred.append(str(col))
            else:
                other.append(str(col))
        return preferred + other

    def is_categorical_series(series: pd.Series) -> bool:
        dtype = series.dtype
        return (
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        )

    def format_upload_error(err: Exception) -> str:
        return f"**Could not load uploaded file:** {err}"

    def make_upload_widget():
        return mo.ui.file(
            filetypes=[".h5ad"],
            multiple=False,
            kind="button",
            max_size=100_000_000 if io.is_wasm() else 500_000_000,
            label="Upload .h5ad",
        )

    return (
        extract_barcodes,
        format_upload_error,
        is_categorical_series,
        make_composition_figure,
        make_upload_widget,
        preferred_obs_columns,
        summarize_selection_genes,
    )


@app.cell
def _(io, mo, spatial_analyser):
    # Header + global runtime context + collapsible local-run guide.
    runtime_badge = (
        "WebAssembly (in-browser Pyodide)"
        if io.is_wasm()
        else "Local Python (pixi)"
    )
    upload_note = (
        "In-browser upload limits: **15 MB**, **8,000 cells/spots**, **25,000 genes**."
        if io.is_wasm()
        else "Local mode: upload size limits are disabled."
    )

    header_md = mo.md(
        f"""
        # Spatial Analyser
        Interactive, zero-install **single-cell & spatial transcriptomics** teaching app
        (`v{spatial_analyser.__version__}` · {runtime_badge}). {upload_note}
        """
    )

    local_guide = mo.accordion(
        {
            "Running locally on your own files (no 15 MB browser limit)": mo.md(
                """
                For larger `.h5ad` datasets (> 15 MB, > 8,000 cells/spots, or > 25,000 genes),
                run the app locally with [pixi](https://pixi.sh):

                ```bash
                git clone https://github.com/<your-org>/spatial_analyser.git
                cd spatial_analyser
                pixi run app
                ```

                Upload limits are automatically lifted when running locally in Python.
                """
            )
        }
    )
    mo.vstack([header_md, local_guide], gap=0.25)
    return


@app.cell
async def _(io, mo):
    # Load curated dataset manifest (works in both local Python and browser Pyodide).
    data_base = mo.notebook_location() / "public" / "data"
    manifest = await io.fetch_manifest(data_base)
    manifest_by_id = {entry["id"]: entry for entry in manifest["datasets"]}
    return data_base, manifest, manifest_by_id


@app.cell
def _(make_upload_widget, manifest, mo):
    # Dataset selector + guarded .h5ad upload widget.
    curated_options = {
        f"{entry['title']} — {entry['n_obs']:,} × {entry['n_vars']:,}": entry["id"]
        for entry in manifest["datasets"]
    }
    first_id = manifest["datasets"][0]["id"]
    source_radio = mo.ui.radio(
        options={"Curated workshop dataset": "curated", "Upload .h5ad file": "upload"},
        value="Curated workshop dataset",
        inline=True,
        label="Data source",
    )
    dataset_dropdown = mo.ui.dropdown(
        options=curated_options,
        value=next(k for k, v in curated_options.items() if v == first_id),
        label="Curated dataset",
    )
    upload_widget = make_upload_widget()
    return dataset_dropdown, source_radio, upload_widget


@app.cell
def _(dataset_dropdown, mo, source_radio, upload_widget):
    (
        mo.hstack([source_radio, dataset_dropdown], justify="start", align="end", gap=2)
        if source_radio.value == "curated"
        else mo.hstack([source_radio, upload_widget], justify="start", align="end", gap=2)
    )
    return


@app.cell
async def _(
    data_base,
    dataset_dropdown,
    format_upload_error,
    io,
    manifest_by_id,
    pathlib,
    source_radio,
    upload_widget,
):
    # Resolve the active immutable SpatialDataset and a unique dataset_key.
    load_error: str | None = None
    active_entry: dict | None = None
    active_dataset = None
    dataset_filename = ""
    dataset_key = ""

    if source_radio.value == "curated":
        ds_id = dataset_dropdown.value
        active_entry = manifest_by_id[ds_id]
        dataset_filename = active_entry["filename"]
        dataset_key = f"curated:{ds_id}:{dataset_filename}"
        try:
            active_dataset = await io.fetch_curated_dataset(
                dataset_filename, data_base, name=active_entry["title"]
            )
        except Exception as err:  # pragma: no cover - surfaced to user
            load_error = f"**Failed to load curated dataset:** {err}"
    else:
        uploaded = upload_widget.value
        if uploaded:
            item = uploaded[0]
            raw_bytes = bytes(item.contents)
            dataset_filename = item.name or "uploaded.h5ad"
            # Key includes filename + byte length + quick prefix hash so re-uploading
            # a different file resets downstream selection/run state cleanly.
            dataset_key = f"upload:{dataset_filename}:{len(raw_bytes)}:{hash(raw_bytes[:2048])}"
            try:
                active_dataset = io.load_h5ad_bytes(
                    raw_bytes,
                    name=pathlib.Path(dataset_filename).stem,
                    is_wasm=io.is_wasm(),
                    source_kind="uploaded",
                )
            except (io.UploadRejectedError, io.H5adFormatError, ValueError) as err:
                load_error = format_upload_error(err)
            except Exception as err:
                load_error = format_upload_error(err)
    return active_dataset, active_entry, dataset_filename, dataset_key, load_error


@app.cell
def _(mo):
    # Acyclic linked selection state keyed by dataset_key so switching datasets
    # automatically clears stale highlights with zero imperative set_state calls.
    get_selection_state, set_selection_state = mo.state(("", frozenset(), None))
    return get_selection_state, set_selection_state


@app.cell
def _(active_dataset, active_entry, load_error, mo, source_radio):
    # Dataset summary bar + load/guard banners.
    summary_items = []
    if load_error:
        summary_items.append(mo.callout(mo.md(load_error), kind="danger"))
    elif active_dataset is None:
        if source_radio.value == "upload":
            summary_items.append(
                mo.callout(
                    mo.md(
                        "Upload an `.h5ad` file above to begin. In the browser, files must be "
                        "**≤ 15 MB**, **≤ 8,000 cells/spots**, and **≤ 25,000 genes**."
                    ),
                    kind="info",
                )
            )
    else:
        status_label = {
            "raw_counts": "raw counts",
            "log_normalized": "log-normalized (no raw counts)",
            "scaled_or_negative": "scaled / negative (Atlas Explorer only)",
        }[active_dataset.counts_status]
        stats_row = mo.hstack(
            [
                mo.stat(label="Cells / Spots", value=f"{active_dataset.n_obs:,}"),
                mo.stat(label="Genes", value=f"{active_dataset.n_vars:,}"),
                mo.stat(label="Modality", value=active_dataset.modality.replace("_", " ")),
                mo.stat(label="Counts status", value=status_label),
                mo.stat(
                    label="Tissue image",
                    value="yes" if active_dataset.spatial_image is not None else "no",
                ),
            ],
            justify="start",
            gap=2,
        )
        summary_items.append(stats_row)
        if active_entry and active_entry.get("description"):
            summary_items.append(mo.md(f"*{active_entry['description']}*"))
        if active_dataset.notes:
            note_lines = "\n".join(f"- {n}" for n in active_dataset.notes)
            summary_items.append(mo.callout(mo.md(note_lines), kind="info"))

    mo.vstack(summary_items, gap=0.5) if summary_items else None
    return


@app.cell
def _(active_dataset, mo):
    # Top-level mode switch: Atlas Explorer vs Pipeline Lab.
    mode_selector = mo.ui.radio(
        options={
            "Atlas Explorer (instant view)": "atlas",
            "Pipeline Lab (interactive workflow)": "pipeline",
        },
        value="Atlas Explorer (instant view)",
        inline=True,
        label="Mode",
    )
    mo.vstack([mo.md("---"), mode_selector]) if active_dataset is not None else None
    return (mode_selector,)


@app.cell
def _(
    active_dataset,
    active_entry,
    dataset_key,
    mo,
    preferred_obs_columns,
    set_selection_state,
):
    # Atlas Explorer controls (re-created when dataset_key changes).
    _ = dataset_key
    if active_dataset is None:
        atlas_color_kind = None
        atlas_obs_col = None
        atlas_gene_col = None
        atlas_point_size = None
        atlas_opacity = None
        atlas_show_image = None
        clear_selection_btn = None
    else:
        _obs_cols = preferred_obs_columns(active_dataset.obs)
        default_obs = None
        if active_entry and active_entry.get("default_color_by") in _obs_cols:
            default_obs = active_entry["default_color_by"]
        elif _obs_cols:
            default_obs = _obs_cols[0]

        gene_options = sorted(str(g) for g in active_dataset.var.index)
        default_gene = gene_options[0] if gene_options else None

        atlas_color_kind = mo.ui.radio(
            options={"Metadata (obs)": "obs", "Gene expression": "gene"},
            value="Metadata (obs)" if default_obs else "Gene expression",
            inline=True,
            label="Color by",
        )
        atlas_obs_col = mo.ui.dropdown(
            options=_obs_cols or ["(none)"],
            value=default_obs or "(none)",
            label="Obs column",
            disabled=not _obs_cols,
        )
        atlas_gene_col = mo.ui.dropdown(
            options=gene_options or ["(none)"],
            value=default_gene or "(none)",
            searchable=True,
            label="Gene (search)",
            disabled=not gene_options,
        )
        atlas_point_size = mo.ui.slider(
            start=2, stop=12, step=0.5, value=5 if active_dataset.has_spatial else 4,
            label="Point / spot size", show_value=True,
        )
        atlas_opacity = mo.ui.slider(
            start=0.2, stop=1.0, step=0.05, value=0.85,
            label="Opacity", show_value=True,
        )
        atlas_show_image = mo.ui.switch(
            value=active_dataset.spatial_image is not None,
            label="Show H&E image",
            disabled=active_dataset.spatial_image is None,
        )
        clear_selection_btn = mo.ui.button(
            label="Clear selection",
            kind="neutral",
            on_click=lambda _: set_selection_state(("", frozenset(), None)),
        )
    return (
        atlas_color_kind,
        atlas_gene_col,
        atlas_obs_col,
        atlas_opacity,
        atlas_point_size,
        atlas_show_image,
        clear_selection_btn,
    )


@app.cell
def _(active_dataset, embedding):
    # Precompute fallback 2D coordinates for Atlas Explorer if X_umap is absent.
    if active_dataset is None:
        atlas_coords = None
        atlas_axis_labels = ("dim 1", "dim 2")
        atlas_embed_title = ""
        atlas_embed_caption = ""
    elif "X_umap" in active_dataset.obsm:
        atlas_coords = active_dataset.obsm["X_umap"][:, :2]
        atlas_axis_labels = ("UMAP1", "UMAP2")
        atlas_embed_title = "UMAP embedding"
        atlas_embed_caption = "Precomputed X_umap stored in the dataset."
    elif "X_pca" in active_dataset.obsm and active_dataset.obsm["X_pca"].shape[1] >= 2:
        atlas_coords = active_dataset.obsm["X_pca"][:, :2]
        atlas_axis_labels = ("PC1", "PC2")
        atlas_embed_title = "PCA embedding"
        atlas_embed_caption = "Precomputed X_pca stored in the dataset (no X_umap found)."
    elif active_dataset.n_obs >= 2 and active_dataset.n_vars >= 2:
        pca_quick = embedding.compute_pca(
            active_dataset.x_expr, n_comps=2, random_state=0
        )
        atlas_coords = pca_quick.x_pca[:, :2]
        atlas_axis_labels = ("PC1", "PC2")
        atlas_embed_title = "PCA embedding (computed on load)"
        atlas_embed_caption = "No X_umap / X_pca in file; showing first 2 PCs of X."
    else:
        atlas_coords = None
        atlas_axis_labels = ("dim 1", "dim 2")
        atlas_embed_title = ""
        atlas_embed_caption = ""
    return atlas_axis_labels, atlas_coords, atlas_embed_caption, atlas_embed_title


@app.cell
def _(
    active_dataset,
    atlas_axis_labels,
    atlas_color_kind,
    atlas_coords,
    atlas_embed_caption,
    atlas_embed_title,
    atlas_gene_col,
    atlas_obs_col,
    atlas_opacity,
    atlas_point_size,
    atlas_show_image,
    dataset_key,
    extract_barcodes,
    get_selection_state,
    mo,
    mode_selector,
    np,
    pd,
    plots,
    set_selection_state,
):
    # Build linked mo.ui.plotly widgets for Atlas Explorer.
    # Both plots read `selected_barcodes` from mo.state; neither depends on the other.
    sel_key, sel_barcodes, sel_source = get_selection_state()
    active_selected = sel_barcodes if sel_key == dataset_key else frozenset()
    active_sel_source = sel_source if sel_key == dataset_key else None

    atlas_color_values = None
    atlas_color_label = ""
    atlas_umap_widget = None
    atlas_spatial_widget = None

    if active_dataset is not None and mode_selector.value == "atlas":
        if (
            atlas_color_kind.value == "gene"
            and atlas_gene_col.value
            and atlas_gene_col.value in active_dataset.var.index
        ):
            gene_name = atlas_gene_col.value
            gene_pos = active_dataset.var.index.get_loc(gene_name)
            if isinstance(gene_pos, slice):
                gene_pos = gene_pos.start
            elif isinstance(gene_pos, np.ndarray):
                gene_pos = int(np.flatnonzero(gene_pos)[0])
            col_vec = active_dataset.x_expr[:, int(gene_pos)].toarray().ravel()
            atlas_color_values = pd.Series(col_vec, index=active_dataset.obs.index)
            atlas_color_label = gene_name
        elif (
            atlas_obs_col.value
            and atlas_obs_col.value in active_dataset.obs.columns
        ):
            atlas_color_label = atlas_obs_col.value
            atlas_color_values = active_dataset.obs[atlas_color_label]

        def _make_handler(source_name: str, key: str):
            def _on_select(points):
                bcs = extract_barcodes(points)
                if bcs:
                    set_selection_state((key, bcs, source_name))

            return _on_select

        selected_arg = active_selected if active_selected else None
        barcodes = active_dataset.obs.index.to_numpy().astype(str)

        if atlas_coords is not None:
            umap_title = (
                f"{atlas_embed_title} — {atlas_color_label}"
                if atlas_color_label
                else atlas_embed_title
            )
            umap_fig = plots.plot_embedding(
                atlas_coords,
                barcodes,
                color=atlas_color_values,
                color_label=atlas_color_label,
                axis_labels=atlas_axis_labels,
                selected_barcodes=selected_arg,
                point_size=float(atlas_point_size.value),
                opacity=float(atlas_opacity.value),
                title=umap_title,
                caption=atlas_embed_caption,
            )
            umap_fig.update_layout(height=490)
            atlas_umap_widget = mo.ui.plotly(
                umap_fig, on_change=_make_handler("UMAP / embedding", dataset_key)
            )

        if active_dataset.has_spatial:
            spatial_title = (
                f"Spatial H&E — {atlas_color_label}"
                if atlas_color_label
                else "Spatial H&E"
            )
            spatial_fig = plots.plot_spatial_overlay(
                active_dataset.obsm["spatial"],
                barcodes,
                spatial_image=active_dataset.spatial_image,
                color=atlas_color_values,
                color_label=atlas_color_label,
                spot_size=float(atlas_point_size.value),
                spot_opacity=float(atlas_opacity.value),
                show_image=bool(atlas_show_image.value),
                selected_barcodes=selected_arg,
                title=spatial_title,
            )
            spatial_fig.update_layout(height=490)
            atlas_spatial_widget = mo.ui.plotly(
                spatial_fig, on_change=_make_handler("Spatial H&E", dataset_key)
            )
    return (
        active_sel_source,
        active_selected,
        atlas_color_label,
        atlas_color_values,
        atlas_spatial_widget,
        atlas_umap_widget,
    )


@app.cell
def _(
    active_dataset,
    active_entry,
    active_sel_source,
    active_selected,
    atlas_color_kind,
    atlas_color_label,
    atlas_color_values,
    atlas_gene_col,
    atlas_obs_col,
    atlas_opacity,
    atlas_point_size,
    atlas_show_image,
    atlas_spatial_widget,
    atlas_umap_widget,
    clear_selection_btn,
    go,
    is_categorical_series,
    make_composition_figure,
    mo,
    mode_selector,
    np,
    preferred_obs_columns,
    summarize_selection_genes,
):
    # Render Atlas Explorer view.
    atlas_output = None
    if active_dataset is not None and mode_selector.value == "atlas":
        color_picker = (
            atlas_obs_col if atlas_color_kind.value == "obs" else atlas_gene_col
        )
        controls_row = mo.hstack(
            [
                atlas_color_kind,
                color_picker,
                atlas_point_size,
                atlas_opacity,
                *(
                    [atlas_show_image]
                    if active_dataset.spatial_image is not None
                    else []
                ),
                clear_selection_btn,
            ],
            justify="start",
            align="end",
            wrap=True,
            gap=1.5,
        )

        hint = mo.md(
            "Use **lasso** or **box select** on either plot to inspect cells/spots"
            + (
                " and highlight the same barcodes across both views."
                if active_dataset.has_spatial
                else "."
            )
        )

        if active_dataset.has_spatial and atlas_umap_widget is not None:
            plots_block = mo.hstack(
                [atlas_umap_widget, atlas_spatial_widget],
                widths="equal",
                gap=1.0,
            )
        elif atlas_umap_widget is not None:
            plots_block = atlas_umap_widget
        elif atlas_spatial_widget is not None:
            plots_block = atlas_spatial_widget
        else:
            plots_block = mo.callout(
                mo.md("No 2D coordinates available to plot for this dataset."),
                kind="warn",
            )

        # Selection summary panel.
        n_sel = len(active_selected)
        n_obs = active_dataset.n_obs
        _obs_cols = preferred_obs_columns(active_dataset.obs)
        comp_col = None
        if active_entry and active_entry.get("annotation_key") in _obs_cols:
            comp_col = active_entry["annotation_key"]
        elif (
            atlas_color_kind.value == "obs"
            and atlas_obs_col.value in active_dataset.obs.columns
            and is_categorical_series(active_dataset.obs[atlas_obs_col.value])
        ):
            comp_col = atlas_obs_col.value
        elif _obs_cols:
            comp_col = next(
                (c for c in _obs_cols if is_categorical_series(active_dataset.obs[c])),
                None,
            )

        summary_blocks = []
        if n_sel > 0:
            sel_mask = active_dataset.obs.index.astype(str).isin(active_selected)
            sel_mask_arr = np.asarray(sel_mask, dtype=bool)
            pct = 100.0 * n_sel / max(n_obs, 1)
            source_text = f" · selected on **{active_sel_source}**" if active_sel_source else ""
            summary_blocks.append(
                mo.md(
                    f"### Selection Summary: **{n_sel:,} / {n_obs:,}** "
                    f"({pct:.1f}%){source_text}"
                )
            )
            detail_cols = []
            if comp_col is not None:
                comp_fig = make_composition_figure(
                    active_dataset.obs[comp_col],
                    sel_mask_arr,
                    comp_col,
                    f"Cluster composition in selection ({comp_col})",
                    go,
                )
                detail_cols.append(mo.ui.plotly(comp_fig))
            top_sel_df = summarize_selection_genes(
                active_dataset.x_expr,
                active_dataset.var.index,
                active_dataset.obs.index,
                active_selected,
                top_n=15,
            )
            if not top_sel_df.empty:
                detail_cols.append(
                    mo.vstack(
                        [
                            mo.md("**Top expressed genes (selection vs rest)**"),
                            mo.ui.table(
                                top_sel_df,
                                selection=None,
                                pagination=False,
                                show_column_summaries=False,
                            ),
                        ]
                    )
                )
            if detail_cols:
                summary_blocks.append(
                    mo.hstack(detail_cols, widths="equal", gap=1.5)
                )
        else:
            info_cols = []
            if comp_col is not None:
                comp_fig = make_composition_figure(
                    active_dataset.obs[comp_col],
                    None,
                    comp_col,
                    f"Overall proportions ({comp_col})",
                    go,
                )
                info_cols.append(mo.ui.plotly(comp_fig))
            if (
                atlas_color_kind.value == "gene"
                and atlas_color_values is not None
                and atlas_color_label
            ):
                vals = np.asarray(atlas_color_values, dtype=np.float64)
                expr_pct = 100.0 * float((vals > 0).mean())
                info_cols.append(
                    mo.vstack(
                        [
                            mo.md(f"### Gene expression: `{atlas_color_label}`"),
                            mo.hstack(
                                [
                                    mo.stat(label="Mean (log1p)", value=f"{vals.mean():.2f}"),
                                    mo.stat(label="Max (log1p)", value=f"{vals.max():.2f}"),
                                    mo.stat(label="% expressing", value=f"{expr_pct:.1f}%"),
                                ],
                                gap=1.5,
                            ),
                            mo.md("*Select cells/spots on the plot to compare selection vs rest.*"),
                        ]
                    )
                )
            else:
                info_cols.append(
                    mo.callout(
                        mo.md(
                            "No subset selected yet. Draw a **lasso** or **box** on the plot "
                            "to see cluster composition and top expressed genes vs the rest."
                        ),
                        kind="info",
                    )
                )
            summary_blocks.append(mo.hstack(info_cols, widths="equal", gap=1.5))

        atlas_output = mo.vstack(
            [
                mo.md("## Atlas Explorer"),
                controls_row,
                hint,
                plots_block,
                mo.md("---"),
                *summary_blocks,
            ],
            gap=0.75,
        )
    mo.output.replace(atlas_output)
    return


@app.cell
def _(active_dataset, active_entry, dataset_key, mo, preprocess):
    # Pipeline Lab gating + QC slider defaults (re-created on dataset switch).
    _ = dataset_key
    pipeline_allowed = False
    qc_pre = None
    qc_defaults = {"min_genes": 200, "min_cells": 3, "max_pct_mt": 20.0}
    median_retained = None

    if active_dataset is not None and active_dataset.counts_status != "scaled_or_negative":
        pipeline_allowed = True
        qc_pre = preprocess.compute_qc_metrics(active_dataset)
        if active_entry and active_entry.get("qc_defaults"):
            qc_defaults = dict(active_entry["qc_defaults"])
        if active_entry and active_entry.get("median_fraction_counts_retained") is not None:
            median_retained = float(active_entry["median_fraction_counts_retained"])

    if pipeline_allowed and active_dataset is not None and qc_pre is not None:
        is_raw = active_dataset.counts_status == "raw_counts"
        max_genes_slider = max(500, int(qc_pre.cell["n_genes_by_counts"].max()))
        min_genes_slider = mo.ui.slider(
            start=0,
            stop=min(max_genes_slider, 2000),
            step=10,
            value=min(int(qc_defaults.get("min_genes", 200)), min(max_genes_slider, 2000)),
            label="min_genes (per cell/spot)",
            show_value=True,
        )
        min_cells_slider = mo.ui.slider(
            start=1,
            stop=min(100, max(10, active_dataset.n_obs // 20)),
            step=1,
            value=int(qc_defaults.get("min_cells", 3)),
            label="min_cells (per gene)",
            show_value=True,
        )
        if is_raw:
            max_mt_slider = mo.ui.slider(
                start=1.0,
                stop=100.0,
                step=1.0,
                value=float(qc_defaults.get("max_pct_mt", 20.0)),
                label="max_pct_mt (%)",
                show_value=True,
            )
            max_counts_hi = int(max(1000, qc_pre.cell["total_counts"].max()))
            use_max_counts = mo.ui.checkbox(value=False, label="Cap total counts")
            max_counts_number = mo.ui.number(
                start=100,
                stop=max_counts_hi * 2,
                step=500,
                value=max_counts_hi,
                label="max_total_counts",
            )
        else:
            max_mt_slider = None
            use_max_counts = None
            max_counts_number = None

        target_sum_dropdown = mo.ui.dropdown(
            options={"1,000": 1e3, "10,000 (standard)": 1e4, "100,000": 1e5},
            value="10,000 (standard)",
            label="target_sum",
            disabled=not is_raw,
        )
        n_top_genes_max = max(50, min(active_dataset.n_vars, 3000))
        n_top_genes_min = min(200, n_top_genes_max)
        n_top_genes_slider = mo.ui.slider(
            start=n_top_genes_min,
            stop=n_top_genes_max,
            step=100 if n_top_genes_max > n_top_genes_min else 1,
            value=min(2000, n_top_genes_max),
            label="n_top_genes (HVGs)",
            show_value=True,
        )
        n_pcs_slider = mo.ui.slider(
            start=5, stop=50, step=1, value=30, label="n_pcs", show_value=True
        )
        n_neighbors_slider = mo.ui.slider(
            start=5, stop=50, step=1, value=15, label="n_neighbors", show_value=True
        )
        leiden_res_slider = mo.ui.slider(
            start=0.1, stop=2.5, step=0.1, value=1.0,
            label="leiden_resolution", show_value=True,
        )
        embed_options = {"PCA (instant)": "pca"}
        if "X_umap" in active_dataset.obsm:
            embed_options["Precomputed UMAP (unfiltered)"] = "precomputed_umap"
        embed_options["t-SNE (~25–30s in browser)"] = "tsne"
        embed_dropdown = mo.ui.dropdown(
            options=embed_options,
            value="PCA (instant)",
            label="2D embedding",
        )
        tsne_run_btn = mo.ui.run_button(
            label="Compute t-SNE (~25–30s in browser)", kind="warn"
        )
        n_dotplot_genes_slider = mo.ui.slider(
            start=1, stop=10, step=1, value=3,
            label="Genes per cluster (dotplot)", show_value=True,
        )
        spatial_graph_dropdown = mo.ui.dropdown(
            options={
                "Grid / hex lattice (~6 neighbors)": "grid",
                "k-nearest neighbors": "knn",
                "Fixed radius": "radius",
            },
            value="Grid / hex lattice (~6 neighbors)",
            label="Spatial graph",
        )
        spatial_k_slider = mo.ui.slider(
            start=4, stop=18, step=1, value=6,
            label="Spatial k neighbors", show_value=True,
        )
        spatial_radius_num = mo.ui.number(
            start=1.0, stop=10000.0, step=10.0, value=250.0,
            label="Spatial radius (coord units)",
        )
        n_morans_max = max(5, min(500, active_dataset.n_vars))
        n_morans_min = min(20, n_morans_max)
        n_morans_slider = mo.ui.slider(
            start=n_morans_min,
            stop=n_morans_max,
            step=20 if n_morans_max > n_morans_min else 1,
            value=min(100, n_morans_max),
            label="n_hvgs_for_moran",
            show_value=True,
        )
        n_perms_slider = mo.ui.slider(
            start=50, stop=300, step=50, value=100,
            label="n_permutations (enrichment)", show_value=True,
        )
    else:
        min_genes_slider = None
        min_cells_slider = None
        max_mt_slider = None
        use_max_counts = None
        max_counts_number = None
        target_sum_dropdown = None
        n_top_genes_slider = None
        n_pcs_slider = None
        n_neighbors_slider = None
        leiden_res_slider = None
        embed_dropdown = None
        tsne_run_btn = None
        n_dotplot_genes_slider = None
        spatial_graph_dropdown = None
        spatial_k_slider = None
        spatial_radius_num = None
        n_morans_slider = None
        n_perms_slider = None
    return (
        embed_dropdown,
        leiden_res_slider,
        max_counts_number,
        max_mt_slider,
        median_retained,
        min_cells_slider,
        min_genes_slider,
        n_dotplot_genes_slider,
        n_morans_slider,
        n_neighbors_slider,
        n_pcs_slider,
        n_perms_slider,
        n_top_genes_slider,
        pipeline_allowed,
        qc_pre,
        spatial_graph_dropdown,
        spatial_k_slider,
        spatial_radius_num,
        target_sum_dropdown,
        tsne_run_btn,
        use_max_counts,
    )


@app.cell
def _(
    active_dataset,
    max_counts_number,
    max_mt_slider,
    min_cells_slider,
    min_genes_slider,
    mode_selector,
    n_top_genes_slider,
    pipeline_allowed,
    preprocess,
    qc_pre,
    target_sum_dropdown,
    use_max_counts,
):
    # Step 1 & 2 compute: QC filtering, normalization (raw only), Seurat HVGs.
    filter_res = None
    norm_ds = None
    hvg_table = None
    pipe_error: str | None = None
    active_max_counts: int | None = None
    active_max_mt: float | None = None
    active_target_sum = 1e4

    if pipeline_allowed and mode_selector.value == "pipeline" and active_dataset is not None:
        is_raw_pipe = active_dataset.counts_status == "raw_counts"
        if is_raw_pipe and max_mt_slider is not None:
            active_max_mt = float(max_mt_slider.value)
        if is_raw_pipe and use_max_counts is not None and use_max_counts.value:
            active_max_counts = int(max_counts_number.value)
        if is_raw_pipe and target_sum_dropdown is not None:
            active_target_sum = float(target_sum_dropdown.value)

        try:
            filter_res = preprocess.filter_dataset(
                active_dataset,
                qc_pre,
                min_genes=int(min_genes_slider.value),
                min_cells=int(min_cells_slider.value),
                max_pct_mt=active_max_mt,
                max_total_counts=active_max_counts,
            )
            if is_raw_pipe:
                norm_ds = preprocess.normalize_dataset(
                    filter_res.dataset, target_sum=active_target_sum
                )
            else:
                norm_ds = filter_res.dataset
            hvg_table = preprocess.select_hvgs(
                norm_ds.x_expr,
                norm_ds.var.index,
                n_top_genes=min(int(n_top_genes_slider.value), norm_ds.n_vars),
            )
        except Exception as err:
            pipe_error = str(err)
    return (
        active_max_counts,
        active_max_mt,
        active_target_sum,
        filter_res,
        hvg_table,
        norm_ds,
        pipe_error,
    )


@app.cell
def _(
    embedding,
    hvg_table,
    leiden_res_slider,
    n_neighbors_slider,
    n_pcs_slider,
    norm_ds,
    pd,
):
    # Step 3 compute: PCA (once up to 50 PCs), cosine kNN, igraph Leiden.
    pca_res = None
    active_n_pcs = 30
    knn_res = None
    leiden_labels = None
    step3_error: str | None = None

    if norm_ds is not None and hvg_table is not None:
        try:
            hvg_mask = hvg_table["highly_variable"].to_numpy(dtype=bool)
            max_pcs = min(50, norm_ds.n_obs - 1, int(hvg_mask.sum()))
            pca_res = embedding.compute_pca(
                norm_ds.x_expr, n_comps=max_pcs, gene_mask=hvg_mask, random_state=0
            )
            active_n_pcs = min(int(n_pcs_slider.value), pca_res.x_pca.shape[1])
            knn_res = embedding.build_knn_graph(
                pca_res.x_pca,
                n_neighbors=min(int(n_neighbors_slider.value), norm_ds.n_obs - 1),
                n_pcs=active_n_pcs,
            )
            leiden_cat = embedding.run_leiden(
                knn_res.connectivities,
                resolution=float(leiden_res_slider.value),
                random_state=0,
            )
            leiden_labels = pd.Series(leiden_cat, index=norm_ds.obs.index, name="leiden")
        except Exception as err:
            step3_error = str(err)
    return active_n_pcs, knn_res, leiden_labels, pca_res, step3_error


@app.cell
def _(active_n_pcs, embed_dropdown, embedding, norm_ds, pca_res, tsne_run_btn):
    # Step 3 embedding (t-SNE explicitly gated behind run_button).
    embed_2d = None
    tsne_pending = False
    embed_error: str | None = None

    if norm_ds is not None and pca_res is not None and embed_dropdown is not None:
        method = embed_dropdown.value
        try:
            if method == "pca":
                embed_2d = embedding.compute_2d_embedding(
                    "pca", x_pca=pca_res.x_pca[:, :active_n_pcs], dataset=norm_ds
                )
            elif method == "precomputed_umap":
                embed_2d = embedding.compute_2d_embedding(
                    "precomputed_umap", dataset=norm_ds
                )
            elif method == "tsne":
                if tsne_run_btn.value:
                    embed_2d = embedding.compute_2d_embedding(
                        "tsne", x_pca=pca_res.x_pca[:, :active_n_pcs], random_state=0
                    )
                else:
                    tsne_pending = True
        except Exception as err:
            embed_error = str(err)
    return embed_2d, embed_error, tsne_pending


@app.cell
def _(dataset_key, leiden_labels, mo):
    # Step 4 cluster selector + color-by option for Step 3 embedding.
    _ = dataset_key
    if leiden_labels is not None:
        cats = [str(c) for c in leiden_labels.cat.categories]
        marker_cluster_dropdown = mo.ui.dropdown(
            options=cats,
            value=cats[0] if cats else None,
            label="Inspect cluster",
        )
    else:
        marker_cluster_dropdown = None
    return (marker_cluster_dropdown,)


@app.cell
def _(leiden_labels, markers, norm_ds):
    # Step 4 compute: Wilcoxon rank-sum markers (blockwise, memory-safe).
    marker_df = None
    marker_error: str | None = None
    if norm_ds is not None and leiden_labels is not None:
        try:
            marker_df = markers.compute_marker_genes(
                norm_ds.x_expr, norm_ds.var.index, leiden_labels
            )
        except Exception as err:
            marker_error = str(err)
    return marker_df, marker_error


@app.cell
def _(active_entry, dataset_key, mo, norm_ds):
    # Spatial controls that depend on available filtered obs columns.
    _ = dataset_key
    if norm_ds is not None and norm_ds.modality == "spatial" and norm_ds.has_spatial:
        nhood_options = ["leiden"]
        if active_entry and active_entry.get("annotation_key") in norm_ds.obs.columns:
            ann = active_entry["annotation_key"]
            if ann != "leiden":
                nhood_options.append(ann)
        for c in norm_ds.obs.columns:
            sc = str(c)
            if sc not in nhood_options and norm_ds.obs[c].nunique(dropna=True) <= 40:
                nhood_options.append(sc)
        nhood_key_dropdown = mo.ui.dropdown(
            options=nhood_options,
            value="leiden",
            label="Enrichment label",
        )
    else:
        nhood_key_dropdown = None
    return (nhood_key_dropdown,)


@app.cell
def _(
    hvg_table,
    leiden_labels,
    n_morans_slider,
    n_perms_slider,
    nhood_key_dropdown,
    norm_ds,
    preprocess,
    spatial,
    spatial_graph_dropdown,
    spatial_k_slider,
    spatial_radius_num,
):
    # Step 5 compute: Spatial graph, Moran's I on top HVGs, neighborhood enrichment.
    spatial_adj = None
    morans_df = None
    nhood_res = None
    spatial_error: str | None = None
    moran_genes_used: list[str] = []

    if (
        norm_ds is not None
        and hvg_table is not None
        and leiden_labels is not None
        and norm_ds.modality == "spatial"
        and norm_ds.has_spatial
        and spatial_graph_dropdown is not None
    ):
        try:
            gmode = spatial_graph_dropdown.value
            coords = norm_ds.obsm["spatial"]
            if gmode == "grid":
                spatial_adj = spatial.build_spatial_graph(coords, coord_type="grid")
            elif gmode == "knn":
                spatial_adj = spatial.build_spatial_graph(
                    coords, coord_type="generic", n_neighbors=int(spatial_k_slider.value)
                )
            else:
                spatial_adj = spatial.build_spatial_graph(
                    coords, coord_type="generic", radius=float(spatial_radius_num.value)
                )
            n_m = min(int(n_morans_slider.value), int(hvg_table["highly_variable"].sum()))
            moran_genes_used = preprocess.top_hvg_names(hvg_table, n=max(1, n_m))
            morans_df = spatial.compute_morans_i(
                norm_ds.x_expr, norm_ds.var.index, moran_genes_used, spatial_adj
            )
            nhood_key = nhood_key_dropdown.value if nhood_key_dropdown else "leiden"
            labels_for_nhood = (
                leiden_labels
                if nhood_key == "leiden"
                else norm_ds.obs[nhood_key].astype(str)
            )
            nhood_res = spatial.compute_neighborhood_enrichment(
                spatial_adj,
                labels_for_nhood,
                n_perms=int(n_perms_slider.value),
                random_state=0,
            )
        except Exception as err:
            spatial_error = str(err)
    return moran_genes_used, morans_df, nhood_res, spatial_adj, spatial_error


@app.cell
def _(dataset_key, mo, morans_df):
    # Dropdown for choosing a top Moran's I gene to overlay on H&E.
    _ = dataset_key
    if morans_df is not None and not morans_df.empty:
        top_genes = [str(g) for g in morans_df.head(40).index]
        moran_gene_dropdown = mo.ui.dropdown(
            options=top_genes,
            value=top_genes[0],
            searchable=True,
            label="Overlay Moran's I gene",
        )
    else:
        moran_gene_dropdown = None
    return (moran_gene_dropdown,)


@app.cell
def _(
    active_dataset,
    active_entry,
    active_max_counts,
    active_max_mt,
    active_n_pcs,
    active_target_sum,
    code_export,
    dataset_filename,
    embed_dropdown,
    leiden_res_slider,
    min_cells_slider,
    min_genes_slider,
    mo,
    mode_selector,
    models,
    moran_genes_used,
    n_dotplot_genes_slider,
    n_morans_slider,
    n_neighbors_slider,
    n_perms_slider,
    n_top_genes_slider,
    nhood_key_dropdown,
    pipeline_allowed,
    spatial_graph_dropdown,
    spatial_k_slider,
):
    # Code Export Drawer builder (synced to active Pipeline Lab parameters).
    export_drawer = None
    if (
        active_dataset is not None
        and mode_selector.value == "pipeline"
        and pipeline_allowed
        and min_genes_slider is not None
    ):
        params = models.PipelineParams(
            min_genes=int(min_genes_slider.value),
            min_cells=int(min_cells_slider.value),
            max_pct_mt=float(active_max_mt) if active_max_mt is not None else 20.0,
            max_total_counts=active_max_counts,
            target_sum=float(active_target_sum),
            n_top_genes=int(n_top_genes_slider.value),
            n_pcs=int(active_n_pcs),
            n_neighbors=int(n_neighbors_slider.value),
            leiden_resolution=float(leiden_res_slider.value),
            embedding_method=embed_dropdown.value,
            random_state=0,
            n_marker_genes=int(n_dotplot_genes_slider.value),
            spatial_n_neighbors=int(spatial_k_slider.value),
            n_morans_genes=len(moran_genes_used) or int(n_morans_slider.value),
            n_permutations=int(n_perms_slider.value),
        )
        coord_type = (
            "grid"
            if (spatial_graph_dropdown and spatial_graph_dropdown.value == "grid")
            else "generic"
        )
        ann_key = (
            active_entry.get("annotation_key")
            if active_entry and active_entry.get("annotation_key") in active_dataset.obs.columns
            else None
        )
        meta = code_export.ExportMeta(
            filename=dataset_filename or f"{active_dataset.name}.h5ad",
            name=active_dataset.name,
            modality=active_dataset.modality,
            counts_status=active_dataset.counts_status,
            counts_source=active_dataset.counts_source,
            annotation_key=ann_key,
            nhood_key=nhood_key_dropdown.value if nhood_key_dropdown else "leiden",
            spatial_coord_type=coord_type,
        )
        script_text = code_export.generate_scanpy_script(params, meta)
        dl_btn = mo.download(
            data=script_text.encode("utf-8"),
            filename="spatial_analyser_pipeline.py",
            mimetype="text/x-python",
            label="Download spatial_analyser_pipeline.py",
        )
        export_drawer = mo.accordion(
            {
                "Code Export Drawer — reproducible scanpy / squidpy script": mo.vstack(
                    [
                        mo.md(
                            "This script mirrors your active Pipeline Lab parameters. "
                            "Run it locally in an environment with `scanpy` "
                            + ("and `squidpy`." if active_dataset.modality == "spatial" else ".")
                        ),
                        dl_btn,
                        mo.md(f"```python\n{script_text}\n```"),
                    ]
                )
            }
        )
    return (export_drawer,)


@app.cell
def _(
    active_dataset,
    active_max_counts,
    active_max_mt,
    active_n_pcs,
    embed_2d,
    embed_dropdown,
    embed_error,
    export_drawer,
    filter_res,
    hvg_table,
    leiden_labels,
    leiden_res_slider,
    marker_cluster_dropdown,
    marker_df,
    marker_error,
    max_counts_number,
    max_mt_slider,
    median_retained,
    min_cells_slider,
    min_genes_slider,
    mo,
    mode_selector,
    moran_gene_dropdown,
    morans_df,
    n_dotplot_genes_slider,
    n_morans_slider,
    n_neighbors_slider,
    n_pcs_slider,
    n_perms_slider,
    n_top_genes_slider,
    nhood_key_dropdown,
    nhood_res,
    norm_ds,
    np,
    pca_res,
    pd,
    pipe_error,
    pipeline_allowed,
    plots,
    qc_pre,
    spatial_error,
    spatial_graph_dropdown,
    spatial_k_slider,
    spatial_radius_num,
    step3_error,
    target_sum_dropdown,
    tsne_pending,
    tsne_run_btn,
    use_max_counts,
):
    # Render Pipeline Lab view (5 progressive tabs + Code Export Drawer).
    pipeline_output = None
    if active_dataset is not None and mode_selector.value == "pipeline":
        if not pipeline_allowed:
            pipeline_output = mo.vstack(
                [
                    mo.md("## Pipeline Lab"),
                    mo.callout(
                        mo.md(
                            "**Pipeline Lab is disabled for this dataset (`scaled_or_negative`).** "
                            "Negative or non-finite values cannot be normalized, log-transformed, "
                            "or tested for raw-count QC. Switch to **Atlas Explorer** to inspect "
                            "this dataset's embeddings and gene expression."
                        ),
                        kind="danger",
                    ),
                ]
            )
        else:
            is_raw_ui = active_dataset.counts_status == "raw_counts"
            top_banners = []
            if not is_raw_ui:
                top_banners.append(
                    mo.callout(
                        mo.md(
                            "**Log-normalized input detected:** `normalize_total`, `log1p`, "
                            "`%MT`, and total-count filters are skipped to avoid distorting "
                            "already-transformed values."
                        ),
                        kind="warn",
                    )
                )

            # ---- Tab 1: QC & Filtering ----------------------------------------
            pct_share = (
                f" (median **{100 * median_retained:.1f}%** of original counts retained)"
                if median_retained is not None
                else ""
            )
            mt_note = mo.callout(
                mo.md(
                    "Why is `%MT` higher than in full-transcriptome tutorials? "
                    "Curated workshop files keep all mitochondrial genes while subsetting "
                    "nuclear genes, shrinking the denominator and inflating `%MT`"
                    f"{pct_share}."
                ),
                kind="info",
            )
            qc_ctrl_items = [min_genes_slider, min_cells_slider]
            if is_raw_ui and max_mt_slider is not None:
                qc_ctrl_items.extend([max_mt_slider, use_max_counts])
                if use_max_counts.value:
                    qc_ctrl_items.append(max_counts_number)

            qc_body = [
                mo.md(
                    "Filter out low-complexity barcodes, dying cells (high mitochondrial "
                    "fraction), and rarely detected genes before downstream analysis."
                ),
                mt_note,
                mo.hstack(qc_ctrl_items, justify="start", align="end", wrap=True, gap=1.5),
            ]
            if pipe_error:
                qc_body.append(mo.callout(mo.md(f"**Filtering error:** {pipe_error}"), kind="warn"))
            elif filter_res is not None and qc_pre is not None:
                qc_body.append(
                    mo.hstack(
                        [
                            mo.stat(
                                label="Cells before → after",
                                value=f"{active_dataset.n_obs:,} → {filter_res.dataset.n_obs:,}",
                            ),
                            mo.stat(
                                label="Cells removed",
                                value=f"{filter_res.n_cells_removed:,}",
                            ),
                            mo.stat(
                                label="Genes before → after",
                                value=f"{active_dataset.n_vars:,} → {filter_res.dataset.n_vars:,}",
                            ),
                            mo.stat(
                                label="Genes removed",
                                value=f"{filter_res.n_genes_removed:,}",
                            ),
                        ],
                        justify="start",
                        gap=2,
                    )
                )
                qc_fig = plots.plot_qc_summary(
                    qc_pre.cell,
                    min_genes=float(min_genes_slider.value),
                    max_pct_mt=active_max_mt,
                    max_total_counts=active_max_counts,
                )
                qc_body.append(mo.ui.plotly(qc_fig))
            tab_qc = mo.vstack(qc_body, gap=0.75)

            # ---- Tab 2: Normalization & HVGs ----------------------------------
            hvg_body = [
                mo.md(
                    "Scale each cell to the same library size and apply `log1p` so cells "
                    "are comparable, then select highly variable genes (Seurat dispersion "
                    "binning) to drive PCA."
                ),
                mo.hstack(
                    [target_sum_dropdown, n_top_genes_slider],
                    justify="start",
                    align="end",
                    wrap=True,
                    gap=1.5,
                ),
            ]
            if not is_raw_ui:
                hvg_body.append(
                    mo.md("*Normalization skipped because the file is already log-normalized.*")
                )
            if hvg_table is not None:
                hvg_fig = plots.plot_hvg_dispersion(hvg_table)
                top20 = (
                    hvg_table.loc[hvg_table["highly_variable"]]
                    .sort_values("highly_variable_rank", kind="stable")
                    .head(20)
                )
                top20_display = pd.DataFrame(
                    {
                        "rank": top20["highly_variable_rank"].astype(int).to_numpy(),
                        "gene": top20.index.astype(str).to_numpy(),
                        "means": np.round(top20["means"].to_numpy(dtype=float), 3),
                        "dispersions": np.round(
                            top20["dispersions"].to_numpy(dtype=float), 3
                        ),
                        "dispersions_norm": np.round(
                            top20["dispersions_norm"].to_numpy(dtype=float), 3
                        ),
                    }
                )
                hvg_body.extend(
                    [
                        mo.ui.plotly(hvg_fig),
                        mo.md("**Top 20 highly variable genes (by rank ascending)**"),
                        mo.ui.table(
                            top20_display,
                            selection=None,
                            pagination=False,
                            show_column_summaries=False,
                        ),
                    ]
                )
            elif pipe_error:
                hvg_body.append(mo.callout(mo.md(pipe_error), kind="warn"))
            tab_hvg = mo.vstack(hvg_body, gap=0.75)

            # ---- Tab 3: PCA, Clustering & Embedding ---------------------------
            emb_ctrls = [n_pcs_slider, n_neighbors_slider, leiden_res_slider, embed_dropdown]
            if embed_dropdown.value == "tsne":
                emb_ctrls.append(tsne_run_btn)
            emb_body = [
                mo.md(
                    "Compress the HVGs with randomized PCA, build a cosine kNN graph, "
                    "and partition cells into communities using Leiden modularity clustering."
                ),
                mo.hstack(emb_ctrls, justify="start", align="end", wrap=True, gap=1.5),
            ]
            if step3_error:
                emb_body.append(mo.callout(mo.md(step3_error), kind="warn"))
            elif pca_res is not None and leiden_labels is not None:
                n_clusters = len(leiden_labels.cat.categories)
                emb_body.append(
                    mo.hstack(
                        [
                            mo.stat(label="Active PCs", value=str(active_n_pcs)),
                            mo.stat(label="Leiden clusters", value=str(n_clusters)),
                            mo.stat(label="Cells / spots", value=f"{norm_ds.n_obs:,}"),
                        ],
                        justify="start",
                        gap=2,
                    )
                )
                elbow_fig = plots.plot_pca_elbow(
                    pca_res.explained_variance_ratio, n_pcs=active_n_pcs
                )
                if embed_dropdown.value == "precomputed_umap":
                    emb_body.append(
                        mo.callout(
                            mo.md(
                                "**Note:** `precomputed_umap` reflects the **original unfiltered "
                                "embedding** shipped with the dataset — it does **not** recompute "
                                "when you move Pipeline Lab sliders."
                            ),
                            kind="info",
                        )
                    )
                if embed_error:
                    emb_body.append(mo.callout(mo.md(embed_error), kind="warn"))
                elif tsne_pending:
                    emb_body.append(
                        mo.callout(
                            mo.md(
                                "Click **Compute t-SNE (~25–30s in browser)** above to run "
                                "Barnes-Hut t-SNE on the current PC space. (The PCA elbow plot "
                                "below updates instantly.)"
                            ),
                            kind="warn",
                        )
                    )
                    emb_body.append(mo.ui.plotly(elbow_fig))
                elif embed_2d is not None:
                    emb_fig = plots.plot_embedding(
                        embed_2d.coords,
                        norm_ds.obs.index.to_numpy().astype(str),
                        color=leiden_labels,
                        color_label="leiden",
                        axis_labels=embed_2d.axis_labels,
                        title=f"Leiden clusters ({embed_2d.method})",
                        caption=embed_2d.caption,
                    )
                    emb_fig.update_layout(height=460)
                    elbow_fig.update_layout(height=460)
                    emb_body.append(
                        mo.hstack([mo.ui.plotly(emb_fig), mo.ui.plotly(elbow_fig)],
                                  widths="equal", gap=1.0)
                    )
            tab_embed = mo.vstack(emb_body, gap=0.75)

            # ---- Tab 4: Marker Genes ------------------------------------------
            mk_body = [
                mo.md(
                    "Identify cluster-enriched genes with a one-vs-rest **Wilcoxon rank-sum "
                    "test** (tie-corrected, Benjamini-Hochberg FDR). Extreme `log2fc` bounds "
                    "indicate genes nearly absent outside the cluster."
                ),
            ]
            if marker_cluster_dropdown is not None:
                mk_body.append(
                    mo.hstack(
                        [marker_cluster_dropdown, n_dotplot_genes_slider],
                        justify="start",
                        align="end",
                        gap=1.5,
                    )
                )
            if marker_error:
                mk_body.append(mo.callout(mo.md(marker_error), kind="warn"))
            elif marker_df is not None and marker_cluster_dropdown is not None:
                skipped = marker_df.attrs.get("skipped_groups") or []
                if skipped:
                    mk_body.append(
                        mo.md(f"*Skipped tiny clusters (< 2 cells): {', '.join(skipped)}.*")
                    )
                sel_group = str(marker_cluster_dropdown.value)
                sub = (
                    marker_df.loc[marker_df["group"].astype(str) == sel_group]
                    .sort_values("rank", kind="stable")
                    .head(25)
                )
                mk_table = pd.DataFrame(
                    {
                        "gene": sub["gene"].astype(str).to_numpy(),
                        "rank": sub["rank"].astype(int).to_numpy(),
                        "score": np.round(sub["score"].to_numpy(dtype=float), 2),
                        "log2fc": [
                            plots.format_log2fc(float(v))
                            for v in sub["log2_fold_change"].to_numpy(dtype=float)
                        ],
                        "pct_in": [
                            f"{100.0 * float(v):.1f}%"
                            for v in sub["pct_in_cluster"].to_numpy(dtype=float)
                        ],
                        "pct_out": [
                            f"{100.0 * float(v):.1f}%"
                            for v in sub["pct_out_cluster"].to_numpy(dtype=float)
                        ],
                        "padj": [
                            f"{float(v):.2e}"
                            for v in sub["padj"].to_numpy(dtype=float)
                        ],
                    }
                )
                dot_fig = plots.plot_marker_dotplot(
                    marker_df, n_genes=int(n_dotplot_genes_slider.value)
                )
                mk_body.extend(
                    [
                        mo.md(f"**Top markers for Leiden cluster `{sel_group}`**"),
                        mo.ui.table(
                            mk_table,
                            selection=None,
                            pagination=True,
                            page_size=10,
                            show_column_summaries=False,
                        ),
                        mo.ui.plotly(dot_fig),
                    ]
                )
            tab_markers = mo.vstack(mk_body, gap=0.75)

            # ---- Tab 5: Spatial Analysis --------------------------------------
            if active_dataset.modality != "spatial" or not active_dataset.has_spatial:
                tab_spatial = mo.callout(
                    mo.md(
                        "Spatial Analysis requires spot coordinates (`obsm['spatial']`). "
                        "Switch to **Visium H&E: adult mouse brain** to explore Moran's I "
                        "spatial autocorrelation and neighborhood enrichment."
                    ),
                    kind="info",
                )
            else:
                sp_ctrls = [spatial_graph_dropdown]
                if spatial_graph_dropdown.value == "knn":
                    sp_ctrls.append(spatial_k_slider)
                elif spatial_graph_dropdown.value == "radius":
                    sp_ctrls.append(spatial_radius_num)
                sp_ctrls.extend([n_morans_slider, n_perms_slider])
                if nhood_key_dropdown is not None:
                    sp_ctrls.append(nhood_key_dropdown)
                if moran_gene_dropdown is not None:
                    sp_ctrls.append(moran_gene_dropdown)

                sp_body = [
                    mo.md(
                        "Test which top HVGs vary coherently across tissue using **Moran's I**, "
                        "and measure whether cell/spot labels co-occur next to each other more "
                        "or less than random (**neighborhood enrichment** permutation z-scores)."
                    ),
                    mo.hstack(sp_ctrls, justify="start", align="end", wrap=True, gap=1.5),
                ]
                if spatial_error:
                    sp_body.append(mo.callout(mo.md(spatial_error), kind="warn"))
                elif morans_df is not None and nhood_res is not None and norm_ds is not None:
                    moran_top = morans_df.head(30)
                    moran_table = pd.DataFrame(
                        {
                            "gene": moran_top.index.astype(str).to_numpy(),
                            "I": np.round(moran_top["I"].to_numpy(dtype=float), 4),
                            "z_score": np.round(
                                moran_top["z_score"].to_numpy(dtype=float), 2
                            ),
                            "pval_norm": [
                                f"{float(v):.2e}"
                                for v in moran_top["pval_norm"].to_numpy(dtype=float)
                            ],
                            "fdr_bh": [
                                f"{float(v):.2e}"
                                for v in moran_top["pval_norm_fdr_bh"].to_numpy(dtype=float)
                            ],
                        }
                    )
                    bar_fig = plots.plot_morans_bar(morans_df, n_top=20)
                    nhood_fig = plots.plot_nhood_enrichment_heatmap(nhood_res)

                    chosen_gene = (
                        moran_gene_dropdown.value
                        if moran_gene_dropdown is not None
                        else str(morans_df.index[0])
                    )
                    g_pos = norm_ds.var.index.get_loc(chosen_gene)
                    if isinstance(g_pos, slice):
                        g_pos = g_pos.start
                    elif isinstance(g_pos, np.ndarray):
                        g_pos = int(np.flatnonzero(g_pos)[0])
                    g_expr = norm_ds.x_expr[:, int(g_pos)].toarray().ravel()
                    sp_fig = plots.plot_spatial_overlay(
                        norm_ds.obsm["spatial"],
                        norm_ds.obs.index.to_numpy().astype(str),
                        spatial_image=norm_ds.spatial_image,
                        color=g_expr,
                        color_label=chosen_gene,
                        spot_size=5,
                        spot_opacity=0.85,
                        show_image=norm_ds.spatial_image is not None,
                        title=f"Spatial expression: {chosen_gene}",
                    )
                    sp_fig.update_layout(height=440)
                    bar_fig.update_layout(height=440)

                    sp_body.extend(
                        [
                            mo.hstack(
                                [mo.ui.plotly(bar_fig), mo.ui.plotly(sp_fig)],
                                widths="equal",
                                gap=1.0,
                            ),
                            mo.md("**Top 30 spatially variable genes (Moran's I on top HVGs)**"),
                            mo.ui.table(
                                moran_table,
                                selection=None,
                                pagination=True,
                                page_size=10,
                                show_column_summaries=False,
                            ),
                            mo.ui.plotly(nhood_fig),
                        ]
                    )
                tab_spatial = mo.vstack(sp_body, gap=0.75)

            tabs = mo.ui.tabs(
                {
                    "1. QC & Filtering": tab_qc,
                    "2. Normalization & HVGs": tab_hvg,
                    "3. PCA, Clustering & Embedding": tab_embed,
                    "4. Marker Genes": tab_markers,
                    "5. Spatial Analysis": tab_spatial,
                }
            )
            pipeline_output = mo.vstack(
                [
                    mo.md("## Pipeline Lab"),
                    *top_banners,
                    tabs,
                    *([mo.md("---"), export_drawer] if export_drawer is not None else []),
                ],
                gap=0.75,
            )
    mo.output.replace(pipeline_output)
    return


if __name__ == "__main__":
    app.run()
