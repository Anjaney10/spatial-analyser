"""Plotly figure builders (WebGL scatter, white template, colorblind-safe palettes).

Conventions enforced here (see CLAUDE.md):
* every scatter-like trace is ``go.Scattergl``; template ``plotly_white``;
* discrete palette = Okabe-Ito + Plotly "Safe" with their yellows removed (no
  yellow-on-white); beyond 18 categories colours repeat with a different marker symbol;
* continuous expression = Viridis truncated at 90% (drops the pale-yellow end);
  diverging z-scores = ``RdBu_r`` centred at 0;
* every cell/spot trace carries the barcodes in ``customdata`` (column 0) so Phase 4 can
  map plot selections back to cells; ``selected_barcodes`` dims everything else via
  plotly's native ``selectedpoints``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from spatial_analyser.markers import top_markers
from spatial_analyser.models import SpatialImage
from spatial_analyser.spatial import NhoodEnrichment

TEMPLATE = "plotly_white"
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
SAFE = ["#88CCEE", "#CC6677", "#117733", "#332288", "#AA4499", "#44AA99", "#999933",
        "#882255", "#661100", "#6699CC", "#888888"]
DISCRETE_PALETTE = OKABE_ITO + SAFE  # 18 colours, no yellows
OVERFLOW_SYMBOLS = ["circle", "square", "diamond", "cross", "triangle-up", "x"]
VIRIDIS_NO_YELLOW = [
    [i / 10, c] for i, c in enumerate(sample_colorscale("Viridis", np.linspace(0, 0.9, 11)))
]
DIVERGING = "RdBu_r"
MISSING_COLOR = "#BBBBBB"
HVG_COLOR = "#0072B2"
OTHER_COLOR = "#BBBBBB"
THRESHOLD_COLOR = "#D55E00"
UNSELECTED_OPACITY = 0.12
LOG2FC_DISPLAY_CAP = 10.0


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def discrete_color(i: int) -> str:
    return DISCRETE_PALETTE[i % len(DISCRETE_PALETTE)]


def discrete_symbol(i: int) -> str:
    return OVERFLOW_SYMBOLS[(i // len(DISCRETE_PALETTE)) % len(OVERFLOW_SYMBOLS)]


def format_log2fc(value: float, cap: float = LOG2FC_DISPLAY_CAP) -> str:
    """Human-readable log2FC; |values| > cap come from the 1e-9 pseudocount (gene ~absent
    on one side), so show them as a bound rather than a misleading number."""
    if value is None or not np.isfinite(value):
        return "n/a"
    if value > cap:
        return f"> {cap:g} (≈ absent outside)"
    if value < -cap:
        return f"< -{cap:g} (≈ absent inside)"
    return f"{value:.2f}"


def _base_layout(fig: go.Figure, title: str = "", height: int | None = None) -> go.Figure:
    fig.update_layout(
        template=TEMPLATE,
        title={"text": title, "x": 0.01, "xanchor": "left"} if title else None,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 50, "r": 20, "t": 50 if title else 20, "b": 45},
        legend={"itemsizing": "constant"},
        height=height,
    )
    return fig


def _is_categorical(values: pd.Series) -> bool:
    return (
        isinstance(values.dtype, pd.CategoricalDtype)
        or values.dtype == object
        or pd.api.types.is_string_dtype(values.dtype)
        or pd.api.types.is_bool_dtype(values.dtype)
    )


def _selected_positions(barcodes: np.ndarray, selected: set[str] | None) -> np.ndarray | None:
    if not selected:
        return None
    return np.flatnonzero(np.isin(barcodes, list(selected)))


def _point_traces(
    x: np.ndarray,
    y: np.ndarray,
    barcodes: np.ndarray,
    color: pd.Series | np.ndarray | Sequence | None,
    color_label: str,
    point_size: float,
    opacity: float,
    selected_barcodes: Iterable[str] | None,
) -> list[go.Scattergl]:
    """Scattergl traces for per-cell points: one per category, or one continuous trace."""
    barcodes = np.asarray(barcodes).astype(str)
    selected = set(map(str, selected_barcodes)) if selected_barcodes is not None else None
    unselected = {"marker": {"opacity": UNSELECTED_OPACITY}}
    traces: list[go.Scattergl] = []

    if color is None:
        sel = _selected_positions(barcodes, selected)
        traces.append(go.Scattergl(
            x=x, y=y, mode="markers", name="cells", customdata=barcodes[:, None],
            marker={"size": point_size, "color": OKABE_ITO[3], "opacity": opacity},
            hovertemplate="%{customdata[0]}<extra></extra>",
            selectedpoints=sel, unselected=unselected if sel is not None else None,
            showlegend=False,
        ))
        return traces

    values = color if isinstance(color, pd.Series) else pd.Series(np.asarray(color))
    values = values.reset_index(drop=True)
    if len(values) != barcodes.size:
        raise ValueError(f"color has {len(values)} values but there are {barcodes.size} points")
    if _is_categorical(values):
        # keeps existing category order; NaN/None -> code -1 ("NA" trace)
        cat = pd.Categorical(values)
        for i, label in enumerate(cat.categories):
            idx = np.flatnonzero(cat.codes == i)
            if idx.size == 0:
                continue
            traces.append(_category_trace(x, y, barcodes, idx, str(label), i, color_label,
                                          point_size, opacity, selected, unselected))
        missing = np.flatnonzero(cat.codes < 0)
        if missing.size:
            traces.append(_category_trace(x, y, barcodes, missing, "NA", -1, color_label,
                                          point_size, opacity, selected, unselected))
        return traces

    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(numeric)
    if (~finite).any():
        idx = np.flatnonzero(~finite)
        traces.append(_category_trace(x, y, barcodes, idx, "NA", -1, color_label,
                                      point_size, opacity, selected, unselected))
    idx = np.flatnonzero(finite)
    idx = idx[np.argsort(numeric[idx], kind="stable")]  # high values drawn on top
    sel = _selected_positions(barcodes[idx], selected)
    traces.append(go.Scattergl(
        x=x[idx], y=y[idx], mode="markers", name=color_label or "value",
        customdata=np.column_stack([barcodes[idx], numeric[idx]]),
        marker={
            "size": point_size, "opacity": opacity, "color": numeric[idx],
            "colorscale": VIRIDIS_NO_YELLOW, "showscale": True,
            "colorbar": {"title": {"text": color_label}, "thickness": 12},
        },
        hovertemplate=f"%{{customdata[0]}}<br>{color_label}: %{{customdata[1]:.3g}}<extra></extra>",
        selectedpoints=sel, unselected=unselected if sel is not None else None,
        showlegend=False,
    ))
    return traces


def _category_trace(x, y, barcodes, idx, label, i, color_label, point_size, opacity,
                    selected, unselected) -> go.Scattergl:
    sel = _selected_positions(barcodes[idx], selected)
    return go.Scattergl(
        x=x[idx], y=y[idx], mode="markers", name=label, legendgroup=label,
        customdata=np.column_stack([barcodes[idx], np.full(idx.size, label, dtype=object)]),
        marker={
            "size": point_size, "opacity": opacity,
            "color": MISSING_COLOR if i < 0 else discrete_color(i),
            "symbol": "circle" if i < 0 else discrete_symbol(i),
        },
        hovertemplate=f"%{{customdata[0]}}<br>{color_label}: %{{customdata[1]}}<extra></extra>",
        selectedpoints=sel, unselected=unselected if sel is not None else None,
    )


# --------------------------------------------------------------------------------------
# QC / HVG / PCA
# --------------------------------------------------------------------------------------
def plot_qc_summary(
    qc_cell: pd.DataFrame,
    min_genes: float | None = None,
    max_pct_mt: float | None = None,
    max_total_counts: float | None = None,
    title: str = "Quality control",
) -> go.Figure:
    """Two linked QC panels with the active thresholds.

    Left: total counts (log x) vs genes detected, coloured by % mitochondrial counts.
    Right: genes detected vs % mitochondrial. Without raw counts (count-based metrics
    are NaN) only a histogram of genes detected is shown, with an explanation.
    """
    barcodes = qc_cell.index.to_numpy().astype(str)
    n_genes = qc_cell["n_genes_by_counts"].to_numpy(dtype=np.float64)
    total = qc_cell["total_counts"].to_numpy(dtype=np.float64)
    pct_mt = qc_cell["pct_counts_mt"].to_numpy(dtype=np.float64)

    if not np.isfinite(total).any():
        fig = go.Figure(go.Histogram(x=n_genes, nbinsx=60, marker_color=OKABE_ITO[3],
                                     name="genes detected"))
        if min_genes is not None:
            fig.add_vline(x=min_genes, line={"color": THRESHOLD_COLOR, "dash": "dash"},
                          annotation_text=f"min genes = {min_genes:g}")
        fig.add_annotation(
            text="No raw counts: count-based QC (total counts, % MT) is unavailable.",
            xref="paper", yref="paper", x=0, y=1.08, showarrow=False, align="left")
        fig.update_xaxes(title="genes detected per cell")
        fig.update_yaxes(title="cells")
        return _base_layout(fig, title)

    fails = np.zeros(len(qc_cell), dtype=bool)
    if min_genes is not None:
        fails |= n_genes < min_genes
    if max_pct_mt is not None:
        fails |= pct_mt > max_pct_mt
    if max_total_counts is not None:
        fails |= total > max_total_counts
    status = np.where(fails, "removed", "kept")
    custom = np.column_stack([barcodes, total, n_genes, pct_mt, status])
    hover = ("%{customdata[0]}<br>total counts: %{customdata[1]:.0f}<br>genes: "
             "%{customdata[2]:.0f}<br>% MT: %{customdata[3]:.2f}<br>%{customdata[4]}"
             "<extra></extra>")
    marker = {"size": 4, "color": pct_mt, "colorscale": VIRIDIS_NO_YELLOW, "opacity": 0.8,
              "symbol": np.where(fails, "x", "circle"),
              "colorbar": {"title": {"text": "% MT"}, "thickness": 12}}

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
        "counts vs genes (colour = % MT)", "genes vs % MT"))
    fig.add_trace(go.Scattergl(x=total, y=n_genes, mode="markers", customdata=custom,
                               marker={**marker, "showscale": True}, hovertemplate=hover,
                               name="cells", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scattergl(x=n_genes, y=pct_mt, mode="markers", customdata=custom,
                               marker={**marker, "showscale": False}, hovertemplate=hover,
                               name="cells", showlegend=False), row=1, col=2)
    line = {"color": THRESHOLD_COLOR, "dash": "dash", "width": 1.5}
    if min_genes is not None:
        fig.add_hline(y=min_genes, line=line, row=1, col=1,
                      annotation_text=f"min genes {min_genes:g}")
        fig.add_vline(x=min_genes, line=line, row=1, col=2)
    if max_total_counts is not None:
        fig.add_vline(x=max_total_counts, line=line, row=1, col=1,
                      annotation_text=f"max counts {max_total_counts:g}")
    if max_pct_mt is not None:
        fig.add_hline(y=max_pct_mt, line=line, row=1, col=2,
                      annotation_text=f"max % MT {max_pct_mt:g}")
    fig.update_xaxes(title="total counts", type="log", row=1, col=1)
    fig.update_yaxes(title="genes detected", row=1, col=1)
    fig.update_xaxes(title="genes detected", row=1, col=2)
    fig.update_yaxes(title="% mitochondrial counts", row=1, col=2)
    n_removed = int(fails.sum())
    return _base_layout(fig, f"{title}: {len(fails) - n_removed:,} kept, "
                             f"{n_removed:,} removed (×)")


def plot_hvg_dispersion(hvg_table: pd.DataFrame, title: str = "Highly variable genes"
                        ) -> go.Figure:
    """Mean expression vs normalized dispersion; selected HVGs highlighted."""
    table = hvg_table[np.isfinite(hvg_table["dispersions_norm"].to_numpy(dtype=float))]
    fig = go.Figure()
    for is_hvg, name, colour in ((False, "other genes", OTHER_COLOR),
                                 (True, "highly variable", HVG_COLOR)):
        part = table[table["highly_variable"].to_numpy() == is_hvg]
        rank = part["highly_variable_rank"].to_numpy(dtype=float)
        fig.add_trace(go.Scattergl(
            x=part["means"], y=part["dispersions_norm"], mode="markers", name=name,
            customdata=np.column_stack([part.index.to_numpy().astype(str), rank]),
            marker={"size": 4 if is_hvg else 3, "color": colour,
                    "opacity": 0.9 if is_hvg else 0.5},
            hovertemplate="%{customdata[0]}<br>mean: %{x:.2f}<br>norm. dispersion: %{y:.2f}"
                          + ("<br>HVG rank: %{customdata[1]:.0f}" if is_hvg else "")
                          + "<extra></extra>",
        ))
    fig.update_xaxes(title="mean expression (log1p of mean)")
    fig.update_yaxes(title="normalized dispersion (z within mean bin)")
    n_hvg = int(hvg_table["highly_variable"].sum())
    return _base_layout(fig, f"{title}: {n_hvg:,} of {len(hvg_table):,} genes")


def plot_pca_elbow(variance_ratio: np.ndarray, n_pcs: int | None = None,
                   title: str = "PCA elbow plot") -> go.Figure:
    """Variance explained per PC, with a vertical line at the active ``n_pcs``."""
    ratio = np.asarray(variance_ratio, dtype=np.float64)
    pcs = np.arange(1, ratio.size + 1)
    cumulative = np.cumsum(ratio)
    fig = go.Figure(go.Scattergl(
        x=pcs, y=ratio * 100, mode="lines+markers", name="variance explained",
        customdata=np.column_stack([pcs, cumulative * 100]),
        marker={"size": 6, "color": OKABE_ITO[3]}, line={"color": OKABE_ITO[3]},
        hovertemplate="PC%{customdata[0]}: %{y:.2f}%<br>cumulative: %{customdata[1]:.1f}%"
                      "<extra></extra>",
    ))
    if n_pcs is not None:
        used = cumulative[min(n_pcs, ratio.size) - 1] * 100
        fig.add_vline(x=n_pcs, line={"color": THRESHOLD_COLOR, "dash": "dash"},
                      annotation_text=f"n_pcs = {n_pcs} ({used:.0f}% of variance)")
    fig.update_xaxes(title="principal component")
    fig.update_yaxes(title="% variance explained", rangemode="tozero")
    return _base_layout(fig, title)


# --------------------------------------------------------------------------------------
# embeddings and tissue
# --------------------------------------------------------------------------------------
def plot_embedding(
    coords: np.ndarray,
    barcodes: Sequence[str] | np.ndarray | pd.Index,
    color: pd.Series | np.ndarray | Sequence | None = None,
    color_label: str = "",
    axis_labels: tuple[str, str] = ("dim 1", "dim 2"),
    selected_barcodes: Iterable[str] | None = None,
    point_size: float = 4,
    opacity: float = 0.85,
    title: str = "",
    caption: str = "",
) -> go.Figure:
    """2D embedding coloured by a categorical label or a continuous value (e.g. a gene)."""
    xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2 or xy.shape[0] != len(barcodes):
        raise ValueError("coords must be (n_obs, 2) and match barcodes")
    fig = go.Figure(_point_traces(xy[:, 0], xy[:, 1], np.asarray(barcodes), color,
                                  color_label, point_size, opacity, selected_barcodes))
    fig.update_xaxes(title=axis_labels[0], showgrid=False, zeroline=False)
    fig.update_yaxes(title=axis_labels[1], showgrid=False, zeroline=False)
    if caption:
        fig.add_annotation(text=caption, xref="paper", yref="paper", x=0, y=-0.16,
                           showarrow=False, align="left", font={"size": 11})
    fig.update_layout(dragmode="lasso")
    return _base_layout(fig, title)


_IMAGE_URI_CACHE: dict[str, str] = {}


def image_to_data_uri(image_rgb: np.ndarray, quality: int = 85) -> str:
    """In-memory JPEG -> ``data:image/jpeg;base64,...`` (small LRU-ish cache)."""
    from PIL import Image

    arr = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    key = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest() + f"{arr.shape}{quality}"
    if key not in _IMAGE_URI_CACHE:
        buf = io.BytesIO()
        Image.fromarray(arr[..., :3]).save(buf, format="JPEG", quality=quality)
        if len(_IMAGE_URI_CACHE) >= 4:
            _IMAGE_URI_CACHE.pop(next(iter(_IMAGE_URI_CACHE)))
        _IMAGE_URI_CACHE[key] = ("data:image/jpeg;base64,"
                                 + base64.b64encode(buf.getvalue()).decode("ascii"))
    return _IMAGE_URI_CACHE[key]


def plot_spatial_overlay(
    spatial_coords: np.ndarray,
    barcodes: Sequence[str] | np.ndarray | pd.Index,
    spatial_image: SpatialImage | None = None,
    color: pd.Series | np.ndarray | Sequence | None = None,
    color_label: str = "",
    spot_size: float = 5,
    spot_opacity: float = 0.8,
    show_image: bool = True,
    selected_barcodes: Iterable[str] | None = None,
    title: str = "",
) -> go.Figure:
    """Spots over the H&E image (pixel = spatial * scale_factor), y reversed, 1:1 aspect.

    ``spot_size`` is in screen pixels (WebGL markers do not scale with zoom).
    """
    xy = np.asarray(spatial_coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2 or xy.shape[0] != len(barcodes):
        raise ValueError("spatial_coords must be (n_obs, 2) and match barcodes")
    scale = spatial_image.scale_factor if spatial_image is not None else 1.0
    px = xy[:, :2] * scale
    fig = go.Figure(_point_traces(px[:, 0], px[:, 1], np.asarray(barcodes), color,
                                  color_label, spot_size, spot_opacity, selected_barcodes))
    if spatial_image is not None and show_image:
        height, width = spatial_image.shape
        fig.add_layout_image(
            source=image_to_data_uri(spatial_image.image_rgb), xref="x", yref="y",
            x=0, y=0, sizex=width, sizey=height, xanchor="left", yanchor="top",
            sizing="stretch", layer="below", opacity=1.0,
        )
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, title=None)
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, showgrid=False,
                     zeroline=False, showticklabels=False, title=None)
    fig.update_layout(dragmode="lasso")
    return _base_layout(fig, title)


# --------------------------------------------------------------------------------------
# markers and spatial statistics
# --------------------------------------------------------------------------------------
def plot_marker_dotplot(
    markers: pd.DataFrame,
    n_genes: int = 3,
    max_padj: float | None = 0.05,
    title: str = "Top marker genes",
    max_dot_px: float = 18,
) -> go.Figure:
    """``sc.pl.dotplot`` convention: rows = groups, columns = top ``n_genes`` markers per
    group; dot size = fraction of cells expressing (``pct_in_cluster``), colour = mean
    log-normalized expression in the group (``mean_in``)."""
    top = top_markers(markers, n=n_genes, max_padj=max_padj, min_log2fc=0.0)
    genes = list(dict.fromkeys(top["gene"]))  # ordered by group, then rank; deduplicated
    groups = [str(g) for g in markers["group"].cat.categories] if isinstance(
        markers["group"].dtype, pd.CategoricalDtype) else sorted(markers["group"].unique())
    fig = go.Figure()
    if not genes:
        fig.add_annotation(text="No significant up-regulated markers at this threshold.",
                           x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return _base_layout(fig, title)

    sub = markers[markers["gene"].isin(genes)].copy()
    sub["group"] = sub["group"].astype(str)
    sub = sub.set_index(["group", "gene"])
    grid = pd.MultiIndex.from_product([groups, genes], names=["group", "gene"])
    sub = sub.reindex(grid).reset_index()
    pct = sub["pct_in_cluster"].fillna(0.0).to_numpy()
    mean = sub["mean_in"].fillna(0.0).to_numpy()
    lfc_text = [format_log2fc(v) for v in sub["log2_fold_change"].to_numpy(dtype=float)]
    fig.add_trace(go.Scattergl(
        x=sub["gene"], y=sub["group"], mode="markers", name="markers", showlegend=False,
        customdata=np.column_stack([sub["group"], sub["gene"], pct * 100, mean, lfc_text,
                                    sub["padj"].to_numpy(dtype=float)]),
        marker={"size": np.maximum(np.sqrt(pct) * max_dot_px, 1.0), "color": mean,
                "colorscale": VIRIDIS_NO_YELLOW, "line": {"width": 0.5, "color": "#444"},
                "colorbar": {"title": {"text": "mean expr."}, "thickness": 12},
                "showscale": True},
        hovertemplate="%{customdata[1]} in %{customdata[0]}<br>expressing: "
                      "%{customdata[2]:.0f}%<br>mean expr.: %{customdata[3]:.2f}<br>log2FC: "
                      "%{customdata[4]}<br>padj: %{customdata[5]:.2g}<extra></extra>",
    ))
    for frac in (0.25, 0.5, 0.75, 1.0):  # size legend
        fig.add_trace(go.Scattergl(
            x=[None], y=[None], mode="markers", name=f"{frac:.0%} expressing",
            marker={"size": math.sqrt(frac) * max_dot_px, "color": "#888888"},
            showlegend=True, hoverinfo="skip"))
    fig.update_xaxes(title=None, tickangle=-60, categoryorder="array", categoryarray=genes,
                     showgrid=True)
    fig.update_yaxes(title=None, categoryorder="array", categoryarray=groups[::-1],
                     showgrid=True)
    return _base_layout(fig, title, height=max(300, 28 * len(groups) + 160))


def plot_morans_bar(morans: pd.DataFrame, n_top: int = 20,
                    title: str = "Top spatially variable genes (Moran's I)") -> go.Figure:
    top = morans[np.isfinite(morans["I"].to_numpy(dtype=float))]
    top = top.sort_values("I", ascending=False, kind="stable").head(n_top).iloc[::-1]
    fdr = top["pval_norm_fdr_bh"].to_numpy(dtype=float) if "pval_norm_fdr_bh" in top else \
        np.full(len(top), np.nan)
    fig = go.Figure(go.Bar(
        x=top["I"], y=top.index.astype(str), orientation="h", marker_color=OKABE_ITO[3],
        customdata=np.column_stack([top.index.astype(str), fdr]),
        hovertemplate="%{customdata[0]}<br>Moran's I: %{x:.3f}<br>FDR: %{customdata[1]:.2g}"
                      "<extra></extra>",
    ))
    fig.update_xaxes(title="Moran's I", rangemode="tozero")
    fig.update_yaxes(title=None)
    return _base_layout(fig, title, height=max(300, 22 * len(top) + 120))


def plot_nhood_enrichment_heatmap(nhood: NhoodEnrichment,
                                  title: str = "Neighbourhood enrichment (z-score)"
                                  ) -> go.Figure:
    """K x K permutation z-scores; RdBu_r centred at 0 with a symmetric colour range."""
    z = np.asarray(nhood.zscore, dtype=np.float64)
    finite = z[np.isfinite(z)]
    bound = float(np.max(np.abs(finite))) if finite.size else 1.0
    labels = list(nhood.categories)
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, colorscale=DIVERGING, zmid=0, zmin=-bound, zmax=bound,
        customdata=nhood.counts, colorbar={"title": {"text": "z"}, "thickness": 12},
        hovertemplate="%{y} ↔ %{x}<br>z = %{z:.1f}<br>edges: %{customdata:.0f}"
                      "<extra></extra>",
        hoverongaps=False,
    ))
    fig.update_xaxes(tickangle=-60, title=None)
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, title=None)
    return _base_layout(fig, title, height=max(350, 28 * len(labels) + 160))
