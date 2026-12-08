from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.predictions = Counter("gun_api_predictions", "Images that received a prediction", registry=self.registry)
        self.detections = Counter("gun_api_detections", "Detections returned to clients", registry=self.registry)
        self.requests = Counter(
            "gun_api_requests",
            "HTTP requests by method, path and status",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "gun_api_request_duration_seconds",
            "Request latency in seconds",
            ["method", "path"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )

    def observe_request(self, method: str, path: str, status: int, seconds: float) -> None:
        self.requests.labels(method=method, path=path, status=str(status)).inc()
        self.request_duration.labels(method=method, path=path).observe(seconds)

    def render(self) -> bytes:
        return generate_latest(registry=self.registry)


__all__ = ["CONTENT_TYPE_LATEST", "LATENCY_BUCKETS", "ApiMetrics"]
