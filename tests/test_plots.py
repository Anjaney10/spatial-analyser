from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest
from plotly.colors import get_colorscale

from spatial_analyser import markers as mk
from spatial_analyser import plots
from spatial_analyser import preprocess as pp
from spatial_analyser import spatial as spx


def assert_valid_figure(fig: go.Figure) -> dict:
    """Figure is valid, JSON-serializable, WebGL-only for points, white background."""
    assert isinstance(fig, go.Figure)
    payload = json.loads(fig.to_json())
    for trace in payload["data"]:
        assert trace["type"] != "scatter", "SVG scatter used; must be scattergl"
    assert fig.layout.plot_bgcolor == "white" and fig.layout.paper_bgcolor == "white"
    assert fig.layout.template == pio.templates["plotly_white"]
    return payload


def _sel(trace) -> list[int]:
    return [] if trace.selectedpoints is None else list(trace.selectedpoints)


def cell_traces(fig: go.Figure) -> list:
    return [t for t in fig.data if t.type == "scattergl" and t.customdata is not None]


def barcodes_in(fig: go.Figure) -> list[str]:
    return [str(row[0]) for t in cell_traces(fig) for row in t.customdata]


# --------------------------------------------------------------------------------------
# palettes
# --------------------------------------------------------------------------------------
def _is_yellowish(hex_color: str) -> bool:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return r > 180 and g > 180 and b < 140


def test_palettes_have_no_yellow():
    assert len(plots.DISCRETE_PALETTE) == 18
    assert not any(_is_yellowish(c) for c in plots.DISCRETE_PALETTE)
    top = plots.VIRIDIS_NO_YELLOW[-1][1]  # "rgb(r, g, b)"
    r, g, b = (int(v) for v in top[4:-1].split(","))
    assert not (r > 220 and g > 200 and b < 80)  # Viridis' pale-yellow end is excluded
    assert plots.VIRIDIS_NO_YELLOW[0][0] == 0 and plots.VIRIDIS_NO_YELLOW[-1][0] == 1


def test_format_log2fc_caps_pseudocount_artifacts():
    assert plots.format_log2fc(1.234) == "1.23"
    assert plots.format_log2fc(24.7).startswith("> 10")
    assert plots.format_log2fc(-25.0).startswith("< -10")
    assert plots.format_log2fc(float("nan")) == "n/a"


# --------------------------------------------------------------------------------------
# QC / HVG / PCA on both curated datasets
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["pbmc", "visium"])
def test_qc_summary_curated(name, request):
    run = request.getfixturevalue(name)
    p = run["params"]
    fig = plots.plot_qc_summary(run["qc"].cell, min_genes=p.min_genes,
                                max_pct_mt=p.max_pct_mt, max_total_counts=5000)
    assert_valid_figure(fig)
    traces = cell_traces(fig)
    assert len(traces) == 2
    assert set(barcodes_in(fig)) == set(run["raw"].obs.index)
    assert len(fig.layout.shapes) == 4  # min_genes x2, max_pct_mt, max_total_counts
    n_removed = int((traces[0].customdata[:, 4] == "removed").sum())
    expected = int(((run["qc"].cell["n_genes_by_counts"] < p.min_genes)
                    | (run["qc"].cell["pct_counts_mt"] > p.max_pct_mt)
                    | (run["qc"].cell["total_counts"] > 5000)).sum())
    assert n_removed == expected and f"{n_removed:,} removed" in fig.layout.title.text
    assert fig.layout.xaxis.type == "log"


def test_qc_summary_without_raw_counts_shows_histogram(pbmc):
    cell = pbmc["qc"].cell.assign(total_counts=np.nan, pct_counts_mt=np.nan)
    fig = plots.plot_qc_summary(cell, min_genes=200, max_pct_mt=5)
    assert_valid_figure(fig)
    assert [t.type for t in fig.data] == ["histogram"]
    assert any("No raw counts" in a.text for a in fig.layout.annotations)


def test_hvg_dispersion(pbmc):
    fig = plots.plot_hvg_dispersion(pbmc["hvg"])
    assert_valid_figure(fig)
    hvg_trace = next(t for t in fig.data if t.name == "highly variable")
    assert len(hvg_trace.x) == pbmc["params"].n_top_genes
    assert set(hvg_trace.customdata[:, 0]) == set(pp.top_hvg_names(pbmc["hvg"]))


def test_pca_elbow(pbmc):
    ratio = pbmc["pca"].explained_variance_ratio
    fig = plots.plot_pca_elbow(ratio, n_pcs=15)
    assert_valid_figure(fig)
    assert fig.data[0].type == "scattergl" and len(fig.data[0].x) == ratio.size
    assert fig.layout.shapes[0].x0 == 15


# --------------------------------------------------------------------------------------
# embeddings
# --------------------------------------------------------------------------------------
def test_embedding_categorical(pbmc):
    data = pbmc["data"]
    labels = data.obs["cell_type"]
    fig = plots.plot_embedding(pbmc["umap"].coords, data.obs.index, labels, "cell type",
                               pbmc["umap"].axis_labels, caption=pbmc["umap"].caption)
    assert_valid_figure(fig)
    traces = cell_traces(fig)
    assert [t.name for t in traces] == [c for c in labels.cat.categories
                                        if (labels == c).any()]
    assert sorted(barcodes_in(fig)) == sorted(data.obs.index)
    colours = [t.marker.color for t in traces]
    assert len(set(colours)) == len(colours)
    assert all(t.selectedpoints is None for t in traces)
    assert fig.layout.xaxis.title.text == "UMAP1"
    assert "does NOT change" in fig.layout.annotations[0].text


def test_embedding_continuous_gene(pbmc):
    data = pbmc["data"]
    j = list(data.var.index).index("LYZ")
    expr = data.x_expr[:, j].toarray().ravel()
    fig = plots.plot_embedding(pbmc["embedding"].coords, data.obs.index, expr, "LYZ")
    assert_valid_figure(fig)
    (trace,) = cell_traces(fig)
    assert trace.marker.showscale and len(trace.x) == data.n_obs
    np.testing.assert_array_equal(np.sort(expr), trace.marker.color)  # high on top
    by_barcode = dict(zip(data.obs.index, expr, strict=True))
    for barcode, value in trace.customdata[:50]:
        assert float(value) == pytest.approx(by_barcode[barcode])


def test_embedding_selected_barcodes_highlight(pbmc):
    data = pbmc["data"]
    selected = set(data.obs.index[::7])
    fig = plots.plot_embedding(pbmc["embedding"].coords, data.obs.index,
                               data.obs["cell_type"], selected_barcodes=selected)
    assert_valid_figure(fig)
    highlighted = set()
    for t in cell_traces(fig):
        assert t.unselected.marker.opacity == plots.UNSELECTED_OPACITY
        highlighted |= {t.customdata[i][0] for i in _sel(t)}
    assert highlighted == selected
    # continuous colouring keeps the mapping after sorting by value
    expr = np.arange(data.n_obs, dtype=float)[::-1]
    (t,) = cell_traces(plots.plot_embedding(pbmc["embedding"].coords, data.obs.index, expr,
                                            "x", selected_barcodes=selected))
    assert {t.customdata[i][0] for i in _sel(t)} == selected


def test_embedding_edge_cases():
    coords = np.random.default_rng(0).random((40, 2))
    barcodes = [f"b{i}" for i in range(40)]
    many = [f"c{i % 25}" for i in range(40)]  # > 18 categories -> symbols vary
    fig = plots.plot_embedding(coords, barcodes, many, "cluster")
    assert_valid_figure(fig)
    styles = {(t.marker.color, t.marker.symbol) for t in fig.data}
    assert len(styles) == 25
    with_nan = pd.Series(np.where(np.arange(40) % 5 == 0, np.nan, np.arange(40.0)))
    fig = plots.plot_embedding(coords, barcodes, with_nan, "value")
    na = next(t for t in fig.data if t.name == "NA")
    assert na.marker.color == plots.MISSING_COLOR and len(na.x) == 8
    fig = plots.plot_embedding(coords, barcodes)  # no colour
    assert_valid_figure(fig)
    assert barcodes_in(fig) == barcodes
    with pytest.raises(ValueError):
        plots.plot_embedding(coords, barcodes, [1, 2, 3])
    with pytest.raises(ValueError):
        plots.plot_embedding(coords[:5], barcodes)


# --------------------------------------------------------------------------------------
# spatial overlay
# --------------------------------------------------------------------------------------
def test_spatial_overlay_with_image(visium):
    data = visium["data"]
    image = data.spatial_image
    selected = set(data.obs.index[:100])
    fig = plots.plot_spatial_overlay(data.obsm["spatial"], data.obs.index, image,
                                     data.obs["cluster"], "region", spot_size=7,
                                     spot_opacity=0.6, selected_barcodes=selected)
    assert_valid_figure(fig)
    (layout_image,) = fig.layout.images
    assert layout_image.source.startswith("data:image/jpeg;base64,")
    h, w = image.shape
    assert (layout_image.sizex, layout_image.sizey) == (w, h)
    assert (layout_image.x, layout_image.y) == (0, 0) and layout_image.layer == "below"
    assert fig.layout.yaxis.autorange == "reversed" and fig.layout.yaxis.scaleanchor == "x"
    traces = cell_traces(fig)
    assert all(t.marker.size == 7 and t.marker.opacity == 0.6 for t in traces)
    # spot pixel positions = spatial * scale_factor, matched through the barcodes
    pos = dict(zip(data.obs.index, data.obsm["spatial"] * image.scale_factor, strict=True))
    t = traces[0]
    for k in range(0, len(t.x), 50):
        np.testing.assert_allclose([t.x[k], t.y[k]], pos[t.customdata[k][0]])
    assert {t.customdata[i][0] for t in traces for i in _sel(t)} == selected


def test_spatial_overlay_gene_and_no_image(visium):
    data = visium["data"]
    j = list(data.var.index).index("Ttr")
    expr = data.x_expr[:, j].toarray().ravel()
    fig = plots.plot_spatial_overlay(data.obsm["spatial"], data.obs.index, None, expr, "Ttr")
    assert_valid_figure(fig)
    assert len(fig.layout.images) == 0 and fig.layout.yaxis.autorange == "reversed"
    hidden = plots.plot_spatial_overlay(data.obsm["spatial"], data.obs.index,
                                        data.spatial_image, expr, "Ttr", show_image=False)
    assert len(hidden.layout.images) == 0


def test_image_data_uri_is_cached():
    img = np.zeros((10, 12, 3), dtype=np.uint8)
    assert plots.image_to_data_uri(img) is plots.image_to_data_uri(img.copy())


# --------------------------------------------------------------------------------------
# markers, Moran's I, neighbourhood enrichment
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pbmc_markers(pbmc):
    data = pbmc["data"]
    return mk.compute_marker_genes(data.x_expr, data.var.index, pbmc["leiden"])


def test_marker_dotplot(pbmc_markers):
    fig = plots.plot_marker_dotplot(pbmc_markers, n_genes=3)
    assert_valid_figure(fig)
    dots = fig.data[0]
    groups = list(pbmc_markers["group"].cat.categories)
    genes = list(fig.layout.xaxis.categoryarray)
    assert len(dots.x) == len(groups) * len(genes)  # full group x gene grid
    assert len(genes) <= 3 * len(groups) and len(set(genes)) == len(genes)
    table = pbmc_markers.set_index(["group", "gene"])
    for k in range(0, len(dots.x), 37):
        group, gene = dots.customdata[k][0], dots.customdata[k][1]
        row = table.loc[(group, gene)]
        assert float(dots.customdata[k][2]) == pytest.approx(row["pct_in_cluster"] * 100)
        assert dots.marker.color[k] == pytest.approx(row["mean_in"])
        assert dots.customdata[k][4] == plots.format_log2fc(row["log2_fold_change"])
    assert [t.name for t in fig.data[1:]] == [f"{p}% expressing" for p in (25, 50, 75, 100)]
    assert all(np.max(np.abs(np.asarray(t.marker.size))) <= 18 for t in fig.data)


def test_marker_dotplot_no_significant_markers(pbmc_markers):
    fig = plots.plot_marker_dotplot(pbmc_markers.assign(padj=1.0), max_padj=0.05)
    assert_valid_figure(fig)
    assert "No significant" in fig.layout.annotations[0].text


@pytest.fixture(scope="module")
def visium_spatial(visium):
    data = visium["data"]
    adj = spx.build_spatial_graph(data.obsm["spatial"], "grid")
    moran = spx.compute_morans_i(data.x_expr, data.var.index,
                                 pp.top_hvg_names(visium["hvg"], 100), adj)
    nhood = spx.compute_neighborhood_enrichment(adj, data.obs["cluster"], n_perms=30)
    return moran, nhood


def test_morans_bar(visium_spatial):
    moran, _ = visium_spatial
    fig = plots.plot_morans_bar(moran, n_top=20)
    assert_valid_figure(fig)
    bar = fig.data[0]
    assert bar.type == "bar" and len(bar.x) == 20
    assert list(bar.y)[::-1] == list(moran.index[:20])  # largest I at the top
    assert np.all(np.diff(bar.x) >= 0)


def test_nhood_heatmap(visium_spatial):
    _, nhood = visium_spatial
    fig = plots.plot_nhood_enrichment_heatmap(nhood)
    assert_valid_figure(fig)
    heat = fig.data[0]
    k = len(nhood.categories)
    assert np.asarray(heat.z).shape == (k, k)
    assert heat.zmid == 0 and heat.zmin == -heat.zmax and heat.zmax > 0
    np.testing.assert_allclose(np.asarray(heat.z, dtype=float),
                               np.asarray(heat.z, dtype=float).T, equal_nan=True)
    expected = get_colorscale("RdBu_r")  # blue (-) -> white (0) -> red (+)
    assert [c for _, c in heat.colorscale] == [c for _, c in expected]
    np.testing.assert_allclose([v for v, _ in heat.colorscale], [v for v, _ in expected])
