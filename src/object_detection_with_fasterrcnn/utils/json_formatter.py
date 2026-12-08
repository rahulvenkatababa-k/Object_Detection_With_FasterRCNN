import json
import logging
from datetime import UTC, datetime

_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(vars(logging.LogRecord("", 0, "", 0, "", (), None)))
_IGNORED_EXTRA_KEYS: frozenset[str] = frozenset(
    {"asctime", "message", "timestamp", "level", "logger", "location", "exception", "color_message"}
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "location": f"{record.filename}:{record.lineno}",
            "message": record.getMessage(),
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        for key, value in vars(record).items():
            if key not in _STANDARD_RECORD_ATTRS and key not in _IGNORED_EXTRA_KEYS:
                payload[key] = value

        return json.dumps(payload, default=str)
