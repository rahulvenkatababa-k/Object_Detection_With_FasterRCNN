import json
from datetime import UTC, datetime, timedelta

import httpx2
import pytest

from object_detection_with_fasterrcnn.monitoring.features import FEATURE_COLUMNS
from object_detection_with_fasterrcnn.monitoring.loki import (
    QUERY_RANGE_PATH,
    build_query,
    fetch_prediction_records,
    parse_streams,
)

START = datetime(2026, 12, 10, 0, 0, tzinfo=UTC)
END = START + timedelta(hours=1)


def _record(i: int, request_id: str = "abc") -> str:
    fields = {c: float(i) for c in FEATURE_COLUMNS}
    return json.dumps({"message": "prediction_record", "request_id": f"{request_id}{i}", **fields})


def _payload(entries: list[tuple[int, str]]) -> dict:
    return {
        "status": "success",
        "data": {
            "resultType": "streams",
            "result": [{"stream": {"app": "api"}, "values": [[str(ts), lines] for ts, lines in entries]}],
        },
    }


def _client(handler) -> httpx2.Client:
    return httpx2.Client(transport=httpx2.MockTransport(handler), base_url="http://loki")


def test_query_filters_records_version_and_test_traffic():
    query = build_query("gun-detection", 1, "(loki-)?test-.*")
    assert '{namespace="gun-detection", app="api"}' in query
    assert 'message="prediction_record"' in query
    assert 'record_version="1"' in query
    assert 'request_id!~"(loki-)?test-.*"' in query


def test_query_without_exclusion():
    assert "request_id" not in build_query("ns", 1, None)


def test_parse_streams_reads_raw_lines_and_skips_garbage():
    payload = _payload([(1, _record(1)), (2, "not json"), (3, _record(3))])
    rows = parse_streams(payload)
    assert [r["ts_ns"] for r in rows] == [1, 3]
    assert rows[0]["brightness"] == 1.0
    assert rows[0]["request_id"] == "abc1"


def test_failed_status_raises():
    with pytest.raises(RuntimeError, match="Loki query failed"):
        parse_streams({"status": "error", "error": "bad query"})


def test_fetch_returns_a_float_frame_sorted_by_time():
    def handler(request):
        assert request.url.path == QUERY_RANGE_PATH
        return httpx2.Response(200, json=_payload([(20, _record(2)), (10, _record(1))]))

    with _client(handler) as client:
        df = fetch_prediction_records("http://loki", START, END, client=client)

    assert list(df["ts_ns"]) == [10, 20]
    assert df[list(FEATURE_COLUMNS)].dtypes.unique().tolist() == [float]


def test_fetch_pages_past_the_limit():
    pages = [
        _payload([(10, _record(1)), (20, _record(2))]),  # full page (limit=2)
        _payload([(30, _record(3))]),  # short page: last one
    ]
    starts = []

    def handler(request):
        starts.append(int(request.url.params["start"]))
        return httpx2.Response(200, json=pages[len(starts) - 1])

    with _client(handler) as client:
        df = fetch_prediction_records("http://loki", START, END, page_limit=2, client=client)

    assert len(df) == 3
    assert len(starts) == 2
    assert starts[1] == 21  # next page starts just after the newest timestamp seen


def test_records_missing_a_feature_are_dropped():
    incomplete = json.dumps({"message": "prediction_record", "brightness": 1.0})

    def handler(request):
        return httpx2.Response(200, json=_payload([(1, _record(1)), (2, incomplete)]))

    with _client(handler) as client:
        df = fetch_prediction_records("http://loki", START, END, client=client)

    assert len(df) == 1


def test_http_errors_are_not_swallowed():
    def handler(request):
        return httpx2.Response(500, text="loki down")

    with _client(handler) as client, pytest.raises(httpx2.HTTPStatusError):
        fetch_prediction_records("http://loki", START, END, client=client)
