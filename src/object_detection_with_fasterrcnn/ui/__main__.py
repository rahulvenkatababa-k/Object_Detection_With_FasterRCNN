import os

from object_detection_with_fasterrcnn.logger.logger import setup_logging
from object_detection_with_fasterrcnn.ui.app import build_ui
from object_detection_with_fasterrcnn.ui.client import DetectionClient


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"Environment variable '{name}' must be an integer, got {raw!r}") from None


def main() -> None:
    setup_logging()
    api_url = os.environ.get("API_URL", "http://127.0.0.1:8080")
    client = DetectionClient(api_url, timeout=float(_env_int("API_TIMEOUT_SECONDS", 30)))

    demo = build_ui(client)
    demo.queue(default_concurrency_limit=2)  # the API is CPU-bound (~2 s/image); don't flood it
    demo.launch(
        server_name=os.environ.get("UI_HOST", "127.0.0.1"),  # Docker will set 0.0.0.0
        server_port=_env_int("UI_PORT", 7860),
    )


if __name__ == "__main__":
    main()
