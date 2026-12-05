"""Latency / throughput benchmarking (model-level and real HTTP API-level).

Usage:  python -m src.benchmark            (starts its own uvicorn server on port 8765)
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from src import config as C
from src.data_pipeline import clean, load_raw

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"


def pct(a_ms):
    a = np.asarray(a_ms)
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max()), "n": int(a.size)}


def payloads(n):
    df = clean(load_raw()).sample(n, random_state=1, replace=True)
    out = []
    for r in df[["customerID"] + C.FEATURES].to_dict(orient="records"):
        r = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        r["SeniorCitizen"] = int(r["SeniorCitizen"]); r["tenure"] = int(r["tenure"])
        out.append(r)
    return out


def bench_model(n=1000):
    bundle = joblib.load(C.MODEL_PATH); pipe = bundle["pipeline"]
    df = clean(load_raw())[C.FEATURES]
    single = [df.iloc[[i % len(df)]] for i in range(n)]
    for x in single[:50]: pipe.predict_proba(x)                      # warm-up
    lat = []
    for x in single:
        t = time.perf_counter(); pipe.predict_proba(x); lat.append((time.perf_counter() - t) * 1000)
    res = {"single_row": pct(lat), "batch": {}}
    for bs in (10, 100, 1000, 5000):
        x = df.sample(bs, replace=True, random_state=0); times = []
        for _ in range(15):
            t = time.perf_counter(); pipe.predict_proba(x); times.append(time.perf_counter() - t)
        med = statistics.median(times)
        res["batch"][bs] = {"median_ms": med * 1000, "rows_per_sec": bs / med}
    return res


def start_server():
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(PORT),
                          "--log-level", "warning"], cwd=C.ROOT, env=env)
    for _ in range(60):
        try:
            if requests.get(f"{URL}/health", timeout=1).status_code == 200: return p
        except requests.RequestException:
            time.sleep(0.5)
    p.kill(); raise RuntimeError("server did not start")


def bench_api(n_seq=1000, n_conc=3000, workers=(1, 4, 8, 16)):
    data = payloads(max(n_seq, 500))
    res = {}
    proc = start_server()
    try:
        s = requests.Session()
        for d in data[:100]: s.post(f"{URL}/predict", json=d)         # warm-up
        lat = []
        for d in data[:n_seq]:
            t = time.perf_counter(); r = s.post(f"{URL}/predict", json=d); r.raise_for_status()
            lat.append((time.perf_counter() - t) * 1000)
        res["sequential_predict"] = pct(lat)
        hl = []
        for _ in range(300):
            t = time.perf_counter(); s.get(f"{URL}/health"); hl.append((time.perf_counter() - t) * 1000)
        res["health"] = pct(hl)

        res["concurrent_predict"] = {}
        for w in workers:
            sessions = [requests.Session() for _ in range(w)]
            lats, errors = [], 0

            def work(i):
                t = time.perf_counter()
                try:
                    r = sessions[i % w].post(f"{URL}/predict", json=data[i % len(data)], timeout=30)
                    ok = r.status_code == 200
                except requests.RequestException:
                    ok = False
                return (time.perf_counter() - t) * 1000, ok

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=w) as ex:
                for ms, ok in ex.map(work, range(n_conc)):
                    lats.append(ms); errors += (not ok)
            wall = time.perf_counter() - t0
            res["concurrent_predict"][w] = {**pct(lats), "requests_per_sec": n_conc / wall, "errors": errors}

        batch = {"customers": data[:100]}
        bl = []
        for _ in range(50):
            t = time.perf_counter(); r = s.post(f"{URL}/predict_batch", json=batch); r.raise_for_status()
            bl.append((time.perf_counter() - t) * 1000)
        res["predict_batch_100"] = {**pct(bl), "rows_per_sec": 100 / (np.median(bl) / 1000)}
    finally:
        proc.terminate(); proc.wait(timeout=10)
    return res


def main():
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "omp_threads": os.environ.get("OMP_NUM_THREADS", "1")}
    print("Hardware:", info)
    out = {"environment": info, "model": bench_model(), "api": bench_api()}
    (C.REPORT_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    s = out["api"]["sequential_predict"]
    ax[0].bar(["p50", "p95", "p99"], [s["p50_ms"], s["p95_ms"], s["p99_ms"]], color=["#55a868", "#dd8452", "#c44e52"])
    ax[0].set_ylabel("ms"); ax[0].set_title("API /predict latency (sequential)")
    cc = out["api"]["concurrent_predict"]
    ax[1].plot(list(cc), [v["requests_per_sec"] for v in cc.values()], "o-", color="#4c72b0")
    ax[1].set_xlabel("concurrent clients"); ax[1].set_ylabel("requests / sec"); ax[1].set_title("API throughput")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "benchmark.png", dpi=160); plt.close(fig)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
