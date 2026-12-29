"""Step 4: MEASURE real task runtimes with 1, 2 and 3 OpenMP threads.

Uses no credits. Needs gcc. Run:  python benchmark.py   (add --quick for a short check)
"""
import argparse
import csv
import ctypes
import json
import os
import platform
import random
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED, THREADS = 7, (1, 2, 3)
SIZES = {  # smallest and largest input size for each task
    "matrix": (120, 640),
    "sort": (100_000, 4_000_000),
    "integrate": (5_000_000, 200_000_000),
    "memory": (1_000_000, 20_000_000),
}


def build():
    subprocess.run(["gcc", "-O2", "-fopenmp", "-shared", "-fPIC", "tasks.c",
                    "-o", "libtasks.so", "-lm"], check=True)
    lib = ctypes.CDLL(str(Path("libtasks.so").resolve()))
    for name in SIZES:
        f = getattr(lib, f"task_{name}")
        f.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        f.restype = ctypes.c_double
    return lib


def run(lib, task, n, threads):
    check = ctypes.c_double()
    seconds = getattr(lib, f"task_{task}")(n, threads, ctypes.byref(check))
    if seconds < 0:
        raise MemoryError(f"{task} n={n}")
    return seconds, check.value


def machine():
    info = {"python": platform.python_version(), "visible_cpus": os.cpu_count(),
            "gcc": subprocess.run(["gcc", "--version"], capture_output=True,
                                  text=True).stdout.splitlines()[0]}
    for key, path in (("cpu_limit", "/sys/fs/cgroup/cpu.max"),):
        info[key] = Path(path).read_text().strip() if Path(path).exists() else "unknown"
    cpu = Path("/proc/cpuinfo")
    if cpu.exists():
        info["cpu_model"] = next((line.split(":")[1].strip() for line in
                                  cpu.read_text().splitlines() if line.startswith("model name")),
                                 "unknown")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3 sizes and 2 repeats")
    quick = parser.parse_args().quick
    n_sizes, repeats = (3, 2) if quick else (16, 5)
    lib = build()

    configs = [(task, int(n)) for task, (lo, hi) in SIZES.items()
               for n in np.geomspace(lo, hi, n_sizes)]
    expected = {}
    for task, n in configs:  # untimed warm-up, also stores the 1-thread answer
        expected[task, n] = run(lib, task, n, 1)[1]

    # Random order, so that a busy period on the server does not hit one setting only.
    jobs = [(t, n, p, r) for t, n in configs for p in THREADS for r in range(repeats)]
    random.Random(SEED).shuffle(jobs)
    times = {}
    for done, (task, n, threads, rep) in enumerate(jobs, 1):
        seconds, check = run(lib, task, n, threads)
        if not np.isclose(check, expected[task, n], rtol=1e-9):
            raise RuntimeError(f"wrong answer: {task} n={n} threads={threads}")
        times.setdefault((task, n, threads), []).append(seconds)
        if done % 100 == 0 or done == len(jobs):
            print(f"  {done}/{len(jobs)} runs", flush=True)

    out = Path("results/raw")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"benchmark_{'quick_' if quick else ''}{stamp}"
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "n", "threads", "median_s", "min_s", "max_s", "repeats"])
        for (task, n, threads), v in sorted(times.items()):
            w.writerow([task, n, threads, statistics.median(v), min(v), max(v), len(v)])
    (out / f"{name}.json").write_text(json.dumps(
        {"data_type": "measured runtimes", "seed": SEED, "machine": machine(),
         "all_times": [{"task": t, "n": n, "threads": p, "seconds": v}
                       for (t, n, p), v in sorted(times.items())]}, indent=2))

    med = {k: statistics.median(v) for k, v in times.items()}
    print("\nMEASURED on this machine (median)")
    print(f"{'task':10}{'size':>12}{'1 thread':>11}{'2 threads':>11}{'speedup':>9}{'3 threads':>11}{'speedup':>9}")
    for task in SIZES:
        sizes = [n for t, n in configs if t == task]
        for n in (sizes[0], sizes[-1]):
            t1, t2, t3 = (med[task, n, p] for p in THREADS)
            print(f"{task:10}{n:12d}{t1*1000:9.1f}ms{t2*1000:9.1f}ms{t1/t2:8.2f}x{t3*1000:9.1f}ms{t1/t3:8.2f}x")
    spread = statistics.median((max(v) - min(v)) / statistics.median(v) for v in times.values())
    print(f"\nTypical spread between repeats: {spread:.0%}")
    print(f"All answers correct. Saved to {out}/{name}.csv and .json")


if __name__ == "__main__":
    main()
