"""Runs the full experiment grid (main comparison + ablations) in parallel across CPU cores.

Usage:
    .venv/bin/python scripts/run_experiments.py [--workers N] [--only main|ablation]
"""

import argparse
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from experiments_grid import all_experiments, ablation_experiments, main_experiments  # noqa: E402

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "raw")


def _worker(args):
    group, env_id, method_name, seed, config = args
    from beder import train  # imported inside worker for clean spawn semantics

    out_dir = os.path.join(RESULTS_ROOT, group, env_id, method_name, f"seed_{seed}")
    if os.path.exists(os.path.join(out_dir, "meta.json")):
        return f"SKIP  {group}/{env_id}/{method_name}/seed_{seed} (already done)"
    t0 = time.time()
    train.run(config, out_dir)
    return f"DONE  {group}/{env_id}/{method_name}/seed_{seed}  ({time.time() - t0:.1f}s)"


def build_job_list(only: str):
    jobs = []
    if only in ("main", "all"):
        for env_id, method_name, seed, config in main_experiments():
            jobs.append(("main", env_id, method_name, seed, config))
    if only in ("ablation", "all"):
        for env_id, method_name, seed, config in ablation_experiments():
            jobs.append(("ablation", env_id, method_name, seed, config))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--only", choices=["main", "ablation", "all"], default="all")
    args = parser.parse_args()

    jobs = build_job_list(args.only)
    print(f"Running {len(jobs)} experiments with {args.workers} workers...")

    t_start = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(_worker, jobs), 1):
            elapsed = time.time() - t_start
            print(f"[{i}/{len(jobs)}] ({elapsed:.0f}s) {result}", flush=True)

    print(f"All done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
