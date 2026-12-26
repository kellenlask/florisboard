#!/usr/bin/env python3
"""
Analyze KBoard JSONL telemetry exported from Inference Lab or pulled via ADB:
  adb exec-out run-as com.kellenlask.kboard.debug cat files/logs/perf.jsonl > perf.jsonl
  python3 utils/analyze_perf.py perf.jsonl
"""

import json
import math
import sys
from collections import defaultdict


def two_prop_z(k1, n1, k2, n2):
    """Two-proportion z-score for (k2/n2 - k1/n1). Returns (z, p_approx)."""
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    z = (p2 - p1) / se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return z, p_val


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
    ab_trials = defaultdict(lambda: defaultdict(list))
    nw_ab_shown = defaultdict(lambda: defaultdict(int))
    nw_ab_acc = defaultdict(lambda: defaultdict(int))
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
        elif ev == "ab_trial":
            ab_trials[e.get("model", "?")][e.get("arm", "?")].append(e)
        elif ev == "next_word_ab_shown":
            nw_ab_shown[e.get("model", "?")][e.get("arm", "?")] += 1
        elif ev == "next_word_ab_accepted":
            nw_ab_acc[e.get("model", "?")][e.get("arm", "?")] += 1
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

    if ab_trials or nw_ab_shown:
        print("=== Blind Randomized A/B (50/50) Per-Model Scorecard ===")
        all_models = sorted(set(ab_trials.keys()) | set(nw_ab_shown.keys()))
        for model in all_models:
            ng = ab_trials[model]["NGRAM"]
            llm = ab_trials[model]["LLM"]
            cold = len(ab_trials[model]["COLD_FALLBACK"])
            ng_kept = sum(1 for x in ng if x.get("outcome") == "KEPT")
            llm_kept = sum(1 for x in llm if x.get("outcome") == "KEPT")
            ng_dis = [x for x in ng if x.get("disagreed")]
            llm_dis = [x for x in llm if x.get("disagreed")]
            ng_dis_kept = sum(1 for x in ng_dis if x.get("outcome") == "KEPT")
            llm_dis_kept = sum(1 for x in llm_dis if x.get("outcome") == "KEPT")

            def fmt_pct(k, n):
                return f"{100.0 * k / n:5.1f}% (n={n})" if n > 0 else "  —   (n=0)"

            _, p_all = two_prop_z(ng_kept, len(ng), llm_kept, len(llm))
            _, p_dis = two_prop_z(ng_dis_kept, len(ng_dis), llm_dis_kept, len(llm_dis))
            sig_dis = " *SIGNIFICANT*" if (len(ng_dis) >= 10 and len(llm_dis) >= 10 and p_dis < 0.05) else ""

            print(f"  Model: {model}  (cold_fallbacks={cold})")
            print(f"    Overall retention : N-gram {fmt_pct(ng_kept, len(ng))}  vs  LLM {fmt_pct(llm_kept, len(llm))}  (p={p_all:.3f})")
            print(f"    Disagreed only    : N-gram {fmt_pct(ng_dis_kept, len(ng_dis))}  vs  LLM {fmt_pct(llm_dis_kept, len(llm_dis))}  (p={p_dis:.3f}){sig_dis}")
            if nw_ab_shown[model]:
                ng_s, llm_s = nw_ab_shown[model]["NGRAM"], nw_ab_shown[model]["LLM"]
                ng_a, llm_a = nw_ab_acc[model]["NGRAM"], nw_ab_acc[model]["LLM"]
                print(f"    Next-word accept  : N-gram {fmt_pct(ng_a, ng_s)}  vs  LLM {fmt_pct(llm_a, llm_s)}")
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
