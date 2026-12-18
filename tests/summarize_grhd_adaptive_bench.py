#!/usr/bin/env python3
"""Summarize identical-batch diagnostic kernel timings; no solver extrapolation."""

import statistics
import sys


def load(path):
    rows=[]
    for line in open(path,encoding="utf-8"):
        if line.startswith("adaptive_bench "):
            rows.append(dict(token.split("=",1) for token in line.split()[1:]))
    if len(rows)!=60:
        raise ValueError(f"expected 60 trials, got {len(rows)} in {path}")
    return rows


def report(backend,path):
    rows=load(path)
    for fraction in (0,1,10,50,100):
        methods=("production","dd","filter","state")
        selections={method:[r for r in rows
                            if int(r["difficult_percent"])==fraction
                            and r["method"]==method] for method in methods}
        medians={method:statistics.median(float(r["seconds"]) for r in selections[method])
                 for method in methods}
        for method in methods:
            chosen=selections[method]
            if sorted(int(r["trial"]) for r in chosen)!=[0,1,2]:
                raise ValueError(f"missing trial {backend} {fraction} {method}")
            seconds=[float(r["seconds"]) for r in chosen]
            median=statistics.median(seconds)
            first=chosen[0]
            decisions=int(first["fp64_signs"])+int(first["dd_signs"])
            dd_fraction=int(first["dd_signs"])/decisions if decisions else 0.0
            escalated_fraction=int(first["escalated_states"])/2048
            dd_state_fraction=int(first["dd_states"])/2048
            print(f"M7 adaptive_performance backend={backend} difficult_percent={fraction} "
                  f"method={method} min_s={min(seconds):.9g} median_s={median:.9g} "
                  f"difficult_count={first['difficult_count']} "
                  f"max_s={max(seconds):.9g} "
                  f"median_recovery_per_s={2048*4/median:.9g} "
                  f"mean_iterations={first['mean_iterations']} "
                  f"max_iterations={first['max_iterations']} "
                  f"fp64_signs={first['fp64_signs']} dd_signs={first['dd_signs']} "
                  f"final_dd_checks={first['final_dd_checks']} "
                  f"dd_evaluation_fraction={dd_fraction:.9g} "
                  f"state_escalation_fraction={escalated_fraction:.9g} "
                  f"dd_state_fraction={dd_state_fraction:.9g} "
                  f"uncertain={first['uncertain']} failures={first['failures']} "
                  f"relative_production={median/medians['production']:.6g} "
                  f"relative_unconditional_dd={median/medians['dd']:.6g}")


def main():
    if len(sys.argv)!=3:
        raise SystemExit("usage: summarize_grhd_adaptive_bench.py CPU_BENCH CUDA_BENCH")
    report("cpu",sys.argv[1])
    report("cuda",sys.argv[2])


if __name__=="__main__":
    main()
