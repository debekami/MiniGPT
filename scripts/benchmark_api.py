"""Measure a small number of sequential MiniGPT API chat requests.

Example (with the API already running):
    python scripts/benchmark_api.py --url http://127.0.0.1:8000/api/chat --requests 5

This is a timing aid, not a load test. It uses only Python's standard library.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def measure_request(url: str, timeout: float) -> tuple[float, int]:
    payload = {
        "messages": [{"role": "user", "content": "Odpowiedz jednym krótkim zdaniem: cześć."}],
        "generation": {"max_new_tokens": 8, "temperature": 0.0, "top_k": 1},
    }
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = response.status
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API returned HTTP {error.code}: {body}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach API: {error.reason}") from error
    elapsed = time.perf_counter() - started
    if status >= 400:
        raise RuntimeError(f"API returned HTTP {status}: {body}")
    return elapsed, status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000/api/chat",
        help="POST /api/chat URL",
    )
    parser.add_argument(
        "--requests", type=int, default=5,
        help="number of sequential requests (default: 5)",
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    if args.requests <= 0:
        parser.error("--requests must be greater than zero")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")

    timings = []
    try:
        for index in range(args.requests):
            elapsed, status = measure_request(args.url, args.timeout)
            timings.append(elapsed)
            print(f"Request {index + 1}: {elapsed:.3f} s (HTTP {status})")
    except RuntimeError as error:
        parser.exit(1, f"Benchmark failed: {error}\n")

    print(f"Requests: {len(timings)}")
    print(f"Average: {statistics.mean(timings):.3f} s")
    print(f"Total: {sum(timings):.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
