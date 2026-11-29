import pickle
from pathlib import Path
from typing import Any

import torch
from torchvision.models.detection import FasterRCNN

from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

REQUIRED_KEYS = ("model_state_dict", "backbone", "num_classes")


def load_model_for_inference(checkpoint_path: Path | str, device: torch.device) -> tuple[FasterRCNN, dict[str, Any]]:
    """Rebuild the trained model from a checkpoint, in eval mode on `device`.

    Returns (model, metadata) where metadata is everything in the checkpoint except the weights.
    weights_only=True: loading can never execute code stored in the file.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise CustomException(f"Model checkpoint not found: {path}. Run the training stage first.")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, pickle.UnpicklingError) as e:
        raise CustomException(f"Failed to load checkpoint {path}: {e}", e) from e

    missing = [key for key in REQUIRED_KEYS if key not in checkpoint]
    if missing:
        raise CustomException(f"Checkpoint {path} is missing keys: {missing}")

    # pretrained=False: no download; every weight comes from the checkpoint
    model = build_model(
        checkpoint["backbone"], checkpoint["num_classes"], pretrained=False, **checkpoint.get("model_kwargs", {})
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as e:
        raise CustomException(f"Checkpoint {path} does not match its declared architecture: {e}", e) from e

    model.to(device).eval()
    metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
    return model, metadata
