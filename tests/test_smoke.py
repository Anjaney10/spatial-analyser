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


def test_no_banned_imports_in_runtime_sources():
    """AST scan: src/ and apps/ never import banned (non-WASM) packages."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in [*root.glob("src/spatial_analyser/**/*.py"), *root.glob("apps/*.py")]:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            else:
                continue
            offenders += [f"{path.name}: {n}" for n in names if n.split(".")[0] in BANNED]
    assert offenders == []
