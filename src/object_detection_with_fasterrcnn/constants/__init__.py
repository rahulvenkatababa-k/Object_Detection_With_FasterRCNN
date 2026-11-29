from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent

CONFIG_FILE_PATH = ROOT_DIR / "config" / "config.yaml"
PARAMS_FILE_PATH = ROOT_DIR / "params.yaml"

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

# torchvision detection models reserve label 0 for background
BACKGROUND_LABEL: int = 0
GUN_LABEL: int = 1
NUM_CLASSES: int = 2  # background + gun

SUPPORTED_BACKBONES: tuple[str, ...] = ("resnet50_fpn", "mobilenet_v3_large_fpn")
DEVICE_CHOICES: tuple[str, ...] = ("auto", "cpu", "cuda")
