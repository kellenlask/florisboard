#!/usr/bin/env python3
"""
Analyze KBoard JSONL telemetry exported from Inference Lab or pulled via ADB:
  adb exec-out run-as com.kellenlask.kboard.debug cat files/logs/perf.jsonl > perf.jsonl
  python3 utils/analyze_perf.py perf.jsonl
"""

import json
import sys
from collections import defaultdict


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((len(s) - 1) * p)))
    return s[idx]


def avg(vals):
    return sum(vals) / len(vals) if vals else 0.0


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 utils/analyze_perf.py <perf.jsonl>")
        sys.exit(1)

    events = []
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(events)} telemetry events from {sys.argv[1]}\n")

    # 1. Swipes grouped by (mode, model)
    swipes = defaultdict(list)
    evals = defaultdict(list)
    mems = defaultdict(list)
    ab_outcomes = defaultdict(lambda: defaultdict(int))
    ab_agreed = defaultdict(lambda: [0, 0])
    benchmarks = []

    for e in events:
        key = (e.get("mode", "?"), e.get("model", "?"))
        ev = e.get("event")
        if ev == "swipe":
            swipes[key].append(e)
        elif ev == "llm_eval":
            evals[key].append(e)
        elif ev in ("mem_sample", "model_load"):
            mems[e.get("model", "?")].append(e)
        elif ev == "shadow_ab":
            ab_agreed[e.get("model", "?")][1] += 1
            if e.get("agreed"):
                ab_agreed[e.get("model", "?")][0] += 1
        elif ev == "ab_outcome":
            ab_outcomes[e.get("model", "?")][e.get("outcome", "UNKNOWN")] += 1
        elif ev == "benchmark":
            benchmarks.append(e)

    if swipes:
        print("=== Swipe Latency by Mode / Model ===")
        print(f"{'MODE':12s} {'MODEL':26s} {'N':>5s} {'AVG ms':>8s} {'P50 ms':>8s} {'P95 ms':>8s}")
        for (mode, model), items in sorted(swipes.items()):
            ms = [x["glide_ms"] for x in items if "glide_ms" in x]
            print(f"{mode:12s} {model[:26]:26s} {len(ms):5d} {avg(ms):8.2f} {pct(ms, 0.5):8.2f} {pct(ms, 0.95):8.2f}")
        print()

    if evals:
        print("=== LLM Eval Latency & KV-Cache Reuse ===")
        print(f"{'MODEL':28s} {'N':>5s} {'INC AVG':>8s} {'INC P95':>8s} {'PREFILL':>8s} {'KV REUSE':>9s} {'CPU/ev':>8s}")
        for (_, model), items in sorted(evals.items()):
            inc = [x["eval_ms"] for x in items if not x.get("is_prefill")]
            pre = [x["eval_ms"] for x in items if x.get("is_prefill")]
            cpu = [x["cpu_ms"] for x in items if "cpu_ms" in x]
            tot_tok = sum(x.get("total_toks", 0) for x in items)
            reuse_tok = sum(x.get("reused_toks", 0) for x in items)
            kv_pct = (100.0 * reuse_tok / tot_tok) if tot_tok > 0 else 0.0
            print(
                f"{model[:28]:28s} {len(items):5d} {avg(inc):7.1f}ms {pct(inc, 0.95):7.1f}ms "
                f"{avg(pre):7.1f}ms {kv_pct:8.1f}% {avg(cpu):7.1f}ms"
            )
        print()

    if mems:
        print("=== Memory Footprint (MB) by Model ===")
        print(f"{'MODEL':28s} {'SAMPLES':>7s} {'PSS max':>8s} {'RSS max':>8s} {'ANON max':>9s} {'FILE max':>9s}")
        for model, items in sorted(mems.items()):
            pss = max((x.get("pss_mb", 0.0) for x in items), default=0.0)
            rss = max((x.get("vm_rss_mb", 0.0) for x in items), default=0.0)
            anon = max((x.get("rss_anon_mb", 0.0) for x in items), default=0.0)
            file_mb = max((x.get("rss_file_mb", 0.0) for x in items), default=0.0)
            print(f"{model[:28]:28s} {len(items):7d} {pss:8.1f} {rss:8.1f} {anon:9.1f} {file_mb:9.1f}")
        print()

    if ab_agreed or ab_outcomes:
        print("=== Shadow A/B Agreement & Disagreement Outcomes ===")
        for model in sorted(set(ab_agreed.keys()) | set(ab_outcomes.keys())):
            ag, tot = ab_agreed[model]
            ag_pct = (100.0 * ag / tot) if tot else 0.0
            o = ab_outcomes[model]
            print(
                f"  {model}: agreement={ag_pct:.1f}% ({ag}/{tot}) | "
                f"LLM_WIN={o['LLM_WIN']}  NGRAM_KEPT={o['NGRAM_KEPT']}  BOTH_WRONG={o['BOTH_WRONG']}"
            )
        print()

    if benchmarks:
        print("=== On-Device Benchmark Runs ===")
        print(
            f"{'MODEL':28s} {'T':>2s} {'LOAD':>7s} {'PREFILL':>8s} {'INC AVG':>8s} {'INC P95':>8s} "
            f"{'KV%':>5s} {'CPU/w':>7s} {'PSS':>6s} {'ANON':>6s}"
        )
        for b in benchmarks:
            print(
                f"{b.get('model', '?')[:28]:28s} {b.get('threads', 0):2d} "
                f"{b.get('load_ms', 0):6.0f}ms {b.get('prefill_avg_ms', 0):7.1f}ms "
                f"{b.get('inc_avg_ms', 0):7.1f}ms {b.get('inc_p95_ms', 0):7.1f}ms "
                f"{b.get('kv_reuse_pct', 0):4.0f}% {b.get('cpu_ms_per_word', 0):6.1f}ms "
                f"{b.get('pss_mb', 0):5.0f}M {b.get('rss_anon_mb', 0):5.0f}M"
            )


if __name__ == "__main__":
    main()
