"""Reproducible BM25 smoke benchmark (not a production-scale performance claim).

Run: python benchmarks/benchmark_bm25.py --documents 10000 --queries 100
Reports measured wall-clock timings and Python-traced peak allocation for this
specific synthetic workload. It does not measure total RSS or external services.
"""
import argparse
import platform
import statistics
import tempfile
import time
import tracemalloc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcag.core import Chunk
from rcag.sparse import BM25Index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=50)
    args = parser.parse_args()
    if args.documents < 1 or args.queries < 1:
        parser.error("documents and queries must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        chunks = [Chunk(f"chunk-{i}", f"doc-{i}",
                        f"document {i} contains token-{i % 97} retrieval corpus group-{i % 13}",
                        0, 1, {"source": f"synthetic/{i}.txt"}) for i in range(args.documents)]
        tracemalloc.start()
        index = BM25Index(str(Path(tmp) / "bm25.sqlite3"))
        started = time.perf_counter()
        index.replace_all(chunks)
        indexing_seconds = time.perf_counter() - started
        latencies = []
        for i in range(args.queries):
            query = f"token-{i % 97} group-{i % 13}"
            started = time.perf_counter()
            index.search(query, top_k=10)
            latencies.append(time.perf_counter() - started)
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        index.close()
        print({
            "python": platform.python_version(),
            "platform": platform.platform(),
            "documents": args.documents,
            "queries": args.queries,
            "indexing_seconds": round(indexing_seconds, 6),
            "query_latency_ms_median": round(statistics.median(latencies) * 1000, 4),
            "query_latency_ms_p95_observed": round(sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * .95))] * 1000, 4),
            "python_traced_peak_bytes": peak_traced_bytes,
            "note": "synthetic workload; traced allocations are not process RSS and are not a production benchmark",
        })


if __name__ == "__main__":
    main()
