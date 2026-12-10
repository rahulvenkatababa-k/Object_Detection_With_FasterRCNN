"""Move the champion alias by hand, with a recorded reason.

For gate overrides ("the gate said no, a human says yes, here's why") and for rollbacks
(point the champion back at an older version). Every use leaves tags on the version,
so the registry always explains who moved the champion, when, and why.
"""

import argparse
import getpass
from datetime import UTC, datetime

from mlflow import MlflowClient

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.tracking.registry import CHAMPION_ALIAS, ModelRegistrar
from object_detection_with_fasterrcnn.tracking.run_context import require_tracking_uri
from object_detection_with_fasterrcnn.utils.env import load_env_file

logger = get_logger(__name__)


def promote_manually(
    model_name: str,
    version: str,
    reason: str,
    client: MlflowClient | None = None,
    user: str | None = None,
) -> str | None:
    """Point the champion at `version`. Returns the previous champion version (None if there was none)."""
    if not reason or not reason.strip():
        raise CustomException("A manual promotion needs a reason: it is the audit trail for overriding the gate")

    client = client or MlflowClient()
    version = str(version)
    client.get_model_version(model_name, version)  # fails loudly if the version doesn't exist

    previous = client.get_registered_model(model_name).aliases.get(CHAMPION_ALIAS)
    if previous is not None and str(previous) == version:
        raise CustomException(f"Version {version} is already '{CHAMPION_ALIAS}'; nothing to promote")

    # Record the decision BEFORE moving the alias: if the move then fails, the intent is still visible;
    # the reverse order could leave a champion change with no explanation.
    tags = {
        "promotion": "manual",
        "promotion_reason": reason.strip(),
        "promoted_by": user or getpass.getuser(),
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "previous_champion_version": "none" if previous is None else str(previous),
    }
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, value)

    ModelRegistrar(model_name, client).promote(version)
    logger.info(f"Manual promotion: '{model_name}' {CHAMPION_ALIAS} {previous} -> {version} | {reason.strip()}")
    return None if previous is None else str(previous)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="gun-detector")
    parser.add_argument("--version", required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args(argv)

    setup_logging()
    load_env_file()
    require_tracking_uri()
    promote_manually(args.model_name, args.version, args.reason)


if __name__ == "__main__":
    main()
