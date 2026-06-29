"""evalci command-line interface.

    # summarize a single run with a confidence interval
    evalci summarize run.jsonl --method bootstrap

    # the headline: is a regression real, or is the eval underpowered?
    evalci is-this-regression-real baseline.jsonl candidate.jsonl

    # how many samples to detect a 1.5pp change?
    evalci power baseline.jsonl --effect 0.015

The `is-this-regression-real` command returns an exit code suitable for a CI gate:
  0  no significant regression (IMPROVEMENT or NO SIGNIFICANT DIFFERENCE)
  1  a statistically significant REGRESSION
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from . import __version__
from .compare import compare
from .io import align_pairs, load_samples
from .power import min_detectable_effect, sample_size_for
from .stats import summarize


def cmd_summarize(args: argparse.Namespace) -> int:
    run = load_samples(args.file)
    s = summarize(run.scores, clusters=run.clusters, method=args.method,
                  ci_level=args.ci, n_resamples=args.resamples)
    print(s)
    if run.clusters:
        print(f"(clustered over {len(set(run.clusters))} clusters)")
    return 0


def cmd_regression(args: argparse.Namespace) -> int:
    a_run, b_run = load_samples(args.baseline), load_samples(args.candidate)
    a, b, ids = align_pairs(a_run, b_run)
    cmp = compare(a, b, ci_level=args.ci, n_resamples=args.resamples)
    print(cmp.explain())
    print(f"(paired on {len(ids)} common items)")

    if cmp.verdict == "NO SIGNIFICANT DIFFERENCE":
        sd = float(np.std(b - a, ddof=1)) if len(a) > 1 else 0.0
        mde = min_detectable_effect(sd, len(a))
        print(f"\nThis eval can detect an effect of ~{mde:.4f} at 80% power. "
              f"If you expect a smaller change, add samples.")

    # exit code: 1 only on a real regression (for CI gating)
    return 1 if cmp.verdict == "REGRESSION" else 0


def cmd_power(args: argparse.Namespace) -> int:
    run = load_samples(args.file)
    # use the run's own variance as a proxy for the difference SD if not given
    sd = args.sd if args.sd is not None else float(np.std(run.scores, ddof=1))
    if args.effect:
        n = sample_size_for(args.effect, sd, power=args.power)
        print(f"To detect an effect of {args.effect} at {int(args.power*100)}% power, "
              f"you need n ≈ {n} samples (sd={sd:.4f}).")
    else:
        mde = min_detectable_effect(sd, len(run), power=args.power)
        print(f"With n={len(run)} (sd={sd:.4f}), the minimum detectable effect at "
              f"{int(args.power*100)}% power is ~{mde:.4f}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalci", description="Statistically rigorous LLM evaluation.")
    p.add_argument("--version", action="version", version=f"evalci {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("summarize", help="mean + confidence interval for one run")
    ps.add_argument("file")
    ps.add_argument("--method", choices=["clt", "bootstrap"], default="clt")
    ps.add_argument("--ci", type=float, default=0.95)
    ps.add_argument("--resamples", type=int, default=10_000)
    ps.set_defaults(func=cmd_summarize)

    pr = sub.add_parser("is-this-regression-real", help="paired A-vs-B significance (CI gate)")
    pr.add_argument("baseline")
    pr.add_argument("candidate")
    pr.add_argument("--ci", type=float, default=0.95)
    pr.add_argument("--resamples", type=int, default=10_000)
    pr.set_defaults(func=cmd_regression)

    pp = sub.add_parser("power", help="minimum detectable effect / sample size")
    pp.add_argument("file")
    pp.add_argument("--effect", type=float, default=None, help="target effect size")
    pp.add_argument("--sd", type=float, default=None, help="sd of differences (default: run sd)")
    pp.add_argument("--power", type=float, default=0.80)
    pp.set_defaults(func=cmd_power)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
