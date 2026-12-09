"""Each Docker image installs only some dependencies; importing anything else crashes the container."""

import json
import subprocess
import sys

TRAIN_AND_DEV_ONLY = {
    "albumentations",
    "dvc",
    "gradio",
    "httpx2",
    "IPython",
    "kagglehub",
    "matplotlib",
    "mlflow",
    "pandas",
    "pycocotools",
    "pytest",
    "torchmetrics",
}
MODEL_STACK = {"cv2", "torch", "torchvision"}


def _top_level_modules_after_import(module: str) -> set[str]:
    """Import `module` in a fresh interpreter and return every top-level package it pulled in."""
    code = (
        "import importlib, json, sys; "
        f"importlib.import_module({module!r}); "
        "print(json.dumps(sorted({name.split('.')[0] for name in sys.modules})))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return set(json.loads(result.stdout.strip().splitlines()[-1]))


def test_api_image_imports_only_runtime_dependencies() -> None:
    loaded = _top_level_modules_after_import("object_detection_with_fasterrcnn.api.server")
    assert not (loaded & TRAIN_AND_DEV_ONLY), f"API would crash in its image: {sorted(loaded & TRAIN_AND_DEV_ONLY)}"


def test_ui_image_never_loads_the_model_stack() -> None:
    loaded = _top_level_modules_after_import("object_detection_with_fasterrcnn.ui.app")
    assert not (loaded & MODEL_STACK), f"UI would need torch/opencv in its image: {sorted(loaded & MODEL_STACK)}"
