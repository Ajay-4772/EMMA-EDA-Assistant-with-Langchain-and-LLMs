"""Lightweight zero-cost observability: request counters, latency tracking, and auth rate limiting."""

import threading
import time
from collections import defaultdict, deque


class TelemetryStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._requests_total = 0
        self._errors_total = 0
        self._status_counts: dict[str, int] = defaultdict(int)
        self._latencies_ms: deque[float] = deque(maxlen=500)

    def record(self, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self._requests_total += 1
            if status_code >= 500:
                self._errors_total += 1
            bucket = f"{status_code // 100}xx"
            self._status_counts[bucket] += 1
            self._latencies_ms.append(round(duration_ms, 2))

    def snapshot(self) -> dict:
        with self._lock:
            samples = sorted(self._latencies_ms)
            count = len(samples)
            avg_ms = round(sum(samples) / count, 2) if count else 0.0
            p95_ms = samples[int(count * 0.95) - 1] if count >= 2 else (samples[-1] if count else 0.0)
            return {
                "uptime_seconds": round(time.time() - self._started_at, 1),
                "requests_total": self._requests_total,
                "errors_5xx": self._errors_total,
                "status_buckets": dict(self._status_counts),
                "latency_avg_ms": avg_ms,
                "latency_p95_ms": p95_ms,
            }


class SlidingWindowRateLimiter:
    """In-memory per-IP rate limiter for sensitive auth endpoints (no Redis needed)."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self._max = max_requests
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self._window
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self._max:
                return False
            q.append(now)
            return True


telemetry = TelemetryStore()
auth_rate_limiter = SlidingWindowRateLimiter(max_requests=25, window_seconds=60)
