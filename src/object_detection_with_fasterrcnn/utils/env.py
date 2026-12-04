from pathlib import Path

from dotenv import load_dotenv

from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.logger.logger import get_logger

logger = get_logger(__name__)


def load_env_file(path: Path | str = ROOT_DIR / ".env") -> bool:
    target = Path(path)
    if not target.is_file():
        return False
    load_dotenv(dotenv_path=target, override=False)
    logger.info(f"Loaded environment variables from {target}")
    return True


"""Load .env if present. Never overrides variables already set (CI secrets win)."""
