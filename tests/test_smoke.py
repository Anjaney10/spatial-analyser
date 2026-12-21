"""Phase 0 smoke tests: the package imports and stays WASM-safe."""

import importlib
import sys

BANNED = (
    "scanpy",
    "squidpy",
    "anndata",
    "numba",
    "llvmlite",
    "umap",
    "pynndescent",
    "leidenalg",
    "vitessce",
    "streamlit",
)


def test_package_imports():
    import spatial_analyser

    assert spatial_analyser.__version__ == "0.1.0"


def test_models_import():
    models = importlib.import_module("spatial_analyser.models")
    assert hasattr(models, "SpatialDataset")
    assert hasattr(models, "SpatialImage")


def test_no_banned_modules_loaded():
    importlib.import_module("spatial_analyser")
    importlib.import_module("spatial_analyser.models")
    loaded = [m for m in BANNED if m in sys.modules]
    assert loaded == [], f"banned runtime modules imported: {loaded}"
