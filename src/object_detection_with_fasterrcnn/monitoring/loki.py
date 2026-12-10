"""Read prediction_record lines back out of Loki: the "current" side of a drift check."""

import json
from datetime import datetime

import httpx2
import pandas as pd

from object_detection_with_fasterrcnn.monitoring.features import FEATURE_COLUMNS

QUERY_RANGE_PATH = "/loki/api/v1/query_range"
# Manual tests use these request-ID prefixes; keep them out of the production dataset.
DEFAULT_EXCLUDE_REQUEST_ID = "(loki-)?test-.*"
PAGE_LIMIT = 5000  # Loki's default maximum entries per query
RECORD_COLUMNS = ["ts_ns", "request_id", *FEATURE_COLUMNS]


def build_query(namespace: str, record_version: int, exclude_request_id: str | None) -> str:
    query = (
        f'{{namespace="{namespace}", app="api"}} | json '
        f'| message="prediction_record" | record_version="{record_version}"'
    )
    if exclude_request_id:
        query += f' | request_id!~"{exclude_request_id}"'
    return query


def _to_ns(moment: datetime) -> int:
    """Loki wants Unix nanoseconds. Integer maths avoids float rounding at this size."""
    return int(moment.timestamp()) * 1_000_000_000 + moment.microsecond * 1000


def parse_streams(payload: dict) -> list[dict]:
    """Turn a query_range response into one dict per log line. Unparseable lines are skipped."""
    if payload.get("status") != "success":
        raise RuntimeError(f"Loki query failed: {payload}")
    rows = []
    for stream in payload["data"]["result"]:
        for ts, line in stream["values"]:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(
                {
                    "ts_ns": int(ts),
                    "request_id": record.get("request_id"),
                    **{c: record.get(c) for c in FEATURE_COLUMNS},
                }
            )
    return rows


def fetch_prediction_records(
    base_url: str,
    start: datetime,
    end: datetime,
    *,
    namespace: str = "gun-detection",
    record_version: int = 1,
    exclude_request_id: str | None = DEFAULT_EXCLUDE_REQUEST_ID,
    page_limit: int = PAGE_LIMIT,
    max_records: int = 50_000,
    client: httpx2.Client | None = None,
) -> pd.DataFrame:
    """All prediction records in [start, end), oldest first, paging past Loki's per-query limit."""
    query = build_query(namespace, record_version, exclude_request_id)
    owns_client = client is None
    client = client or httpx2.Client(base_url=base_url, timeout=30.0)
    rows: list[dict] = []
    cursor, end_ns = _to_ns(start), _to_ns(end)
    try:
        while cursor < end_ns and len(rows) < max_records:
            response = client.get(
                QUERY_RANGE_PATH,
                params={"query": query, "start": cursor, "end": end_ns, "limit": page_limit, "direction": "forward"},
            )
            response.raise_for_status()
            page = parse_streams(response.json())
            rows.extend(page)
            if len(page) < page_limit:
                break  # last page
            cursor = max(row["ts_ns"] for row in page) + 1
    finally:
        if owns_client:
            client.close()

    frame = pd.DataFrame(rows, columns=RECORD_COLUMNS).dropna(subset=list(FEATURE_COLUMNS))
    frame[list(FEATURE_COLUMNS)] = frame[list(FEATURE_COLUMNS)].astype(float)
    return frame.sort_values("ts_ns").reset_index(drop=True)
