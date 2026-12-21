from __future__ import annotations

import ast
import dataclasses
import re
import shutil
import subprocess

import pytest

from spatial_analyser.code_export import ExportMeta, generate_scanpy_script
from spatial_analyser.models import PipelineParams

# deliberately non-default values so every constant is traceable to the params
PARAMS = PipelineParams(
    min_genes=123, min_cells=7, max_pct_mt=12.5, max_total_counts=40_000, target_sum=5e3,
    n_top_genes=1_500, n_pcs=17, n_neighbors=11, leiden_resolution=0.65,
    embedding_method="tsne", random_state=42, n_marker_genes=4, spatial_n_neighbors=6,
    n_morans_genes=77, n_permutations=250,
)
SINGLE = ExportMeta(filename="pbmc3k_workshop.h5ad", name="PBMC 3k", modality="single_cell",
                    annotation_key="cell_type")
SPATIAL = ExportMeta(filename="visium_hne_workshop.h5ad", name="Visium", modality="spatial",
                     annotation_key="cluster", nhood_key="cluster")
LOGNORM = ExportMeta(filename="my_upload.h5ad", modality="single_cell",
                     counts_status="log_normalized", counts_source="none")
CONFIGS = {"single_cell": SINGLE, "spatial": SPATIAL, "log_normalized": LOGNORM}


def code_lines(script: str) -> list[str]:
    """Executable (non-comment, non-blank) lines, stripped."""
    return [ln.strip() for ln in script.splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_script_parses_and_contains_every_parameter(config):
    meta = CONFIGS[config]
    script = generate_scanpy_script(PARAMS, meta)
    ast.parse(script)
    raw = meta.counts_status == "raw_counts"
    expected = {
        "DATA_PATH": repr(meta.filename), "MIN_GENES": "123", "MIN_CELLS": "7",
        "TARGET_SUM": "5000.0", "N_TOP_GENES": "1500", "N_PCS": "17", "N_NEIGHBORS": "11",
        "LEIDEN_RESOLUTION": "0.65", "EMBEDDING": "'tsne'", "RANDOM_STATE": "42",
        "N_MARKER_GENES": "4",
    }
    if raw:
        expected |= {"MAX_PCT_MT": "12.5", "MAX_TOTAL_COUNTS": "40000"}
    else:  # inactive thresholds are not emitted at all
        assert "MAX_PCT_MT" not in script and "MAX_TOTAL_COUNTS" not in script
    if meta.modality == "spatial":
        expected |= {"SPATIAL_N_NEIGHBORS": "6", "N_MORANS_GENES": "77",
                     "N_PERMUTATIONS": "250", "NHOOD_KEY": "'cluster'",
                     "SPATIAL_COORD_TYPE": "'grid'"}
    for name, value in expected.items():
        assert f"{name} = {value}" in script.splitlines(), f"{name} = {value} missing"
    # every constant is actually used after its definition
    for name in expected:
        assert len(re.findall(rf"\b{name}\b", script)) >= 2, f"{name} defined but unused"


def test_single_cell_vs_spatial_imports():
    single = code_lines(generate_scanpy_script(PARAMS, SINGLE))
    spatial = code_lines(generate_scanpy_script(PARAMS, SPATIAL))
    assert not any("squidpy" in ln for ln in single)
    assert "import squidpy as sq  # noqa: E402" in spatial
    for call in ("sq.gr.spatial_neighbors(", "sq.gr.spatial_autocorr(",
                 "sq.gr.nhood_enrichment("):
        assert any(ln.startswith(call) for ln in spatial)
    assert any("top_hvgs" in ln and "N_MORANS_GENES" in ln for ln in spatial)  # top HVGs
    assert "COLOR_KEYS = ['leiden', 'cell_type']" in single


def test_raw_counts_normalizes_but_log_normalized_does_not():
    raw = code_lines(generate_scanpy_script(PARAMS, SINGLE))
    assert "sc.pp.normalize_total(adata, target_sum=TARGET_SUM)" in raw
    assert "sc.pp.log1p(adata)" in raw
    script = generate_scanpy_script(PARAMS, LOGNORM)
    lines = code_lines(script)
    assert not any(ln.startswith(("sc.pp.normalize_total", "sc.pp.log1p")) for ln in lines)
    assert "# sc.pp.normalize_total(adata, target_sum=TARGET_SUM)" in script
    assert "already log-normalized" in script
    assert not any("pct_counts_mt" in ln for ln in lines)  # count-based filters skipped


@pytest.mark.parametrize(("source", "expected"), [
    ("layers/counts", 'adata.X = adata.layers["counts"].copy()'),
    ("raw/X", "adata = adata.raw.to_adata()"),
])
def test_counts_source_is_restored(source, expected):
    meta = ExportMeta(filename="x.h5ad", counts_source=source)
    assert any(ln.startswith(expected) for ln in code_lines(generate_scanpy_script(PARAMS,
                                                                                  meta)))


@pytest.mark.parametrize("method", ["pca", "tsne", "precomputed_umap"])
def test_embedding_methods(method):
    params = PipelineParams(embedding_method=method)
    script = generate_scanpy_script(params, SINGLE)
    ast.parse(script)
    assert f"EMBEDDING = {method!r}" in script


def test_scaled_data_is_refused():
    meta = ExportMeta(filename="x.h5ad", counts_status="scaled_or_negative")
    with pytest.raises(ValueError, match="Scaled"):
        generate_scanpy_script(PARAMS, meta)


def test_hostile_names_cannot_break_the_script():
    meta = {"filename": 'we"ird\\name\n.h5ad', "name": 'x"""\nimport os  # \\',
            "modality": "single_cell", "unknown_key": 1}
    script = generate_scanpy_script(PARAMS, meta)
    tree = ast.parse(script)
    imports = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for alias in node.names}
    assert imports == {"matplotlib", "matplotlib.pyplot", "scanpy"}  # no injected import
    assert f"DATA_PATH = {meta['filename']!r}" in script


def test_deterministic_and_meta_from_dataset(pbmc):
    assert generate_scanpy_script(PARAMS, SINGLE) == generate_scanpy_script(PARAMS, SINGLE)
    meta = ExportMeta.from_dataset(pbmc["raw"], "pbmc3k_workshop.h5ad", "cell_type")
    assert meta.counts_source == "X" and meta.modality == "single_cell"
    same = dataclasses.replace(SINGLE, name=pbmc["raw"].name)
    assert generate_scanpy_script(PARAMS, meta) == generate_scanpy_script(PARAMS, same)


@pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff not installed")
@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_script_is_pep8_clean(config, tmp_path):
    script = generate_scanpy_script(PARAMS, CONFIGS[config])
    result = subprocess.run(
        ["ruff", "check", "--isolated", "--select", "E,W,F", "--line-length", "88",
         "--stdin-filename", "exported.py", "-"],
        input=script, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
