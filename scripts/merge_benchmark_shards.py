"""Merge sharded eval_benchmark JSON outputs into one summary (full-set benchmark run on several GPUs).

  uv run python scripts/merge_benchmark_shards.py --shards logs/e8/benchmark_full_shard_*.json --out logs/e8/benchmark_full.json
"""

from __future__ import annotations

import json
from pathlib import Path

import tyro

from supermimic.eval.benchmark import ClipResult, save_results, summarize


def main(shards: list[Path], out: Path | None = None) -> None:
    results: list[ClipResult] = []
    timings = set()
    for p in shards:
        payload = json.loads(p.read_text())
        if "clips" not in payload and p.name.endswith(".manifest.json"):
            continue
        timings.add(payload.get("reference_timing", "legacy"))
        results += [ClipResult(**c) for c in payload["clips"]]
    if len(timings) != 1:
        raise ValueError("Benchmark shards must share a single reference timing")
    s = summarize(results)
    print(f"{s['clips']} clips | failed {s['failed']} ({100*s['failed']/max(s['clips'],1):.3f}%) | mean norm return {s['mean_norm_return']:.4f} | step-weighted {s['step_weighted_norm_return']:.4f}")
    if "terms" in s:
        for k, v in s["terms"].items():
            print(f"  {k:28s} {v:.4f}")
    failed = sorted([r for r in results if r.failed], key=lambda r: r.name)
    print(f"failed clips ({len(failed)}):")
    for r in failed:
        print(f"  {r.name:40s} failed at step {r.fail_step}, reference frames {r.frames}")
    if out:
        save_results(results, out, reference_timing=timings.pop())
        print("saved", out)


if __name__ == "__main__":
    tyro.cli(main)
