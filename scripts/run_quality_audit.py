"""
Empirical performance, concurrency, database query, and memory benchmark runner (Phase 14).
Executes against an isolated temporary SQLite DB and writes observed results to JSON.
"""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.wintypes
import json
import os
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _process_rss_mb() -> float | None:
    """Return current process RSS memory in MiB cleanly on Windows or POSIX."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            return None
        fn.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
        fn.restype = ctypes.wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS(cb=ctypes.sizeof(PROCESS_MEMORY_COUNTERS))
        if fn(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
        return None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / 1024.0, 2)
    except Exception:
        return None


def _summarize_ms(samples: list[float]) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "n": len(samples),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.quantile(arr, 0.50)), 2),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


async def run_benchmarks() -> dict[str, Any]:
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from ml.config import MLConfig
    from ml.inference.risk_engine import FraudInferenceEngine

    tracemalloc.start()
    rss_before_mb = _process_rss_mb()

    # 1. ML Inference Latency & Bundle Memory Footprint
    cfg = MLConfig()
    engine = FraudInferenceEngine(cfg.bundle_path, cfg)
    t_load0 = time.perf_counter()
    engine.load()
    bundle_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    rss_after_load_mb = _process_rss_mb()

    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    # Warmup call
    engine.predict_transaction(
        {
            "transaction_id": "BENCH-WARMUP",
            "customer_id": "CUST-BENCH",
            "amount": 55.0,
            "timestamp": now,
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro",
            "location": "New York, US",
            "ip_address": "198.51.10.22",
        }
    )

    inf_times: list[float] = []
    t_inf_wall0 = time.perf_counter()
    for i in range(25):
        out = engine.predict_transaction(
            {
                "transaction_id": f"BENCH-ML-{i}",
                "customer_id": "CUST-BENCH",
                "amount": 60.0 + i * 2.0,
                "timestamp": now + timedelta(minutes=i),
                "merchant_id": "MRC-GROC-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            }
        )
        inf_times.append(float(out["inference_latency_ms"]))
    inf_wall_sec = time.perf_counter() - t_inf_wall0

    # 2. Isolated FastAPI + SQLite + Repository Benchmarks
    with tempfile.TemporaryDirectory(prefix="sentinel_bench_") as tmp_dir:
        test_db_url = f"sqlite+aiosqlite:///{(Path(tmp_dir) / 'bench.db').as_posix()}"
        os.environ["DATABASE_URL"] = test_db_url
        os.environ["ENVIRONMENT"] = "test"
        os.environ["RATE_LIMIT_REQUESTS"] = "5000"

        import backend.app.database.init_db as init_db
        import backend.app.database.session as db_session
        from backend.app.core.config import get_settings
        from backend.app.database.repositories import TransactionRepository

        get_settings.cache_clear()
        db_session.engine = db_session.build_async_engine(test_db_url)
        db_session.AsyncSessionLocal = async_sessionmaker(
            bind=db_session.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        init_db.engine = db_session.engine
        init_db.AsyncSessionLocal = db_session.AsyncSessionLocal

        from backend.app.main import app

        await init_db.bootstrap_all()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://bench") as client:
            login_res = await client.post(
                "/api/v1/auth/login",
                json={"email": "analyst@sentinelai.dev", "password": "SentinelAnalyst!2026"},
            )
            hdr = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

            # Health latency
            health_ms: list[float] = []
            for _ in range(20):
                t0 = time.perf_counter()
                r = await client.get("/api/v1/health")
                assert r.status_code == 200
                health_ms.append((time.perf_counter() - t0) * 1000.0)

            # Sequential analyze latency
            analyze_ms: list[float] = []
            for i in range(20):
                t0 = time.perf_counter()
                r = await client.post(
                    "/api/v1/transactions/analyze",
                    headers=hdr,
                    json={
                        "transaction_id": f"BENCH-API-{i}",
                        "customer_id": f"CUST-B-{i % 4}",
                        "amount": 75.0 + i * 3.5,
                        "timestamp": (now + timedelta(minutes=i)).isoformat(),
                        "merchant_id": "MRC-RET-01",
                        "payment_method": "credit_card",
                        "device_info": "iPhone 15 Pro",
                        "location": "New York, US",
                        "ip_address": "198.51.10.22",
                    },
                )
                assert r.status_code == 200
                analyze_ms.append((time.perf_counter() - t0) * 1000.0)

            # Sequential paginated list latency
            list_ms: list[float] = []
            for _ in range(20):
                t0 = time.perf_counter()
                r = await client.get("/api/v1/transactions?limit=50", headers=hdr)
                assert r.status_code == 200
                list_ms.append((time.perf_counter() - t0) * 1000.0)

            # Concurrent GET burst (25 parallel)
            t_cr0 = time.perf_counter()
            conc_reads = await asyncio.gather(
                *[client.get("/api/v1/transactions?limit=25", headers=hdr) for _ in range(25)]
            )
            conc_read_total_ms = (time.perf_counter() - t_cr0) * 1000.0
            assert all(r.status_code == 200 for r in conc_reads)

            # Concurrent POST analyze burst (12 parallel)
            t_cw0 = time.perf_counter()
            conc_writes = await asyncio.gather(
                *[
                    client.post(
                        "/api/v1/transactions/analyze",
                        headers=hdr,
                        json={
                            "transaction_id": f"BENCH-CONC-{i}",
                            "customer_id": f"CUST-CB-{i}",
                            "amount": 110.0 + i,
                            "timestamp": (now + timedelta(hours=1, seconds=i)).isoformat(),
                            "merchant_id": "MRC-DIN-01",
                            "payment_method": "debit_card",
                            "device_info": "MacBook Pro / Safari",
                            "location": "Chicago, US",
                            "ip_address": "198.51.15.44",
                        },
                    )
                    for i in range(12)
                ]
            )
            conc_write_total_ms = (time.perf_counter() - t_cw0) * 1000.0
            assert all(r.status_code == 200 for r in conc_writes)

        # Direct DB repository query latencies
        db_prior_ms: list[float] = []
        db_page_ms: list[float] = []
        db_detail_ms: list[float] = []
        async with db_session.AsyncSessionLocal() as session:
            repo = TransactionRepository(session)
            for _ in range(20):
                t0 = time.perf_counter()
                await repo.list_prior_for_customer("CUST-B-0", now + timedelta(days=1))
                db_prior_ms.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                await repo.list_paginated(limit=25, offset=0)
                db_page_ms.append((time.perf_counter() - t1) * 1000.0)

                t2 = time.perf_counter()
                await repo.get_by_transaction_id("BENCH-API-5")
                db_detail_ms.append((time.perf_counter() - t2) * 1000.0)

        await db_session.engine.dispose()
        get_settings.cache_clear()

    _, peak_tracemalloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_bench_mb = _process_rss_mb()

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": "local_python_3.12_cpu_only_sqlite_aiosqlite_inmemory_redis",
        "model_inference": {
            "bundle_load_ms": bundle_load_ms,
            "throughput_tx_per_sec": round(25 / max(inf_wall_sec, 1e-6), 2),
            "single_tx_latency": _summarize_ms(inf_times),
        },
        "api_latency": {
            "get_health": _summarize_ms(health_ms),
            "post_transactions_analyze": _summarize_ms(analyze_ms),
            "get_transactions_list": _summarize_ms(list_ms),
        },
        "concurrency": {
            "concurrent_25_reads": {
                "requests": 25,
                "success_count": sum(1 for r in conc_reads if r.status_code == 200),
                "wall_time_ms": round(conc_read_total_ms, 2),
                "throughput_req_per_sec": round(25 / max(conc_read_total_ms / 1000.0, 1e-6), 2),
            },
            "concurrent_12_analyze": {
                "requests": 12,
                "success_count": sum(1 for r in conc_writes if r.status_code == 200),
                "wall_time_ms": round(conc_write_total_ms, 2),
                "throughput_req_per_sec": round(12 / max(conc_write_total_ms / 1000.0, 1e-6), 2),
            },
        },
        "database_queries": {
            "list_prior_for_customer": _summarize_ms(db_prior_ms),
            "list_paginated_25": _summarize_ms(db_page_ms),
            "get_by_transaction_id_detail": _summarize_ms(db_detail_ms),
        },
        "memory_usage": {
            "rss_before_model_mb": rss_before_mb,
            "rss_after_model_load_mb": rss_after_load_mb,
            "rss_after_benchmarks_mb": rss_after_bench_mb,
            "tracemalloc_peak_python_heap_mb": round(peak_tracemalloc / (1024 * 1024), 2),
        },
    }

    out_path = ROOT_DIR / "reports" / "quality_audit_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    data = asyncio.run(run_benchmarks())
    print(json.dumps(data, indent=2))
