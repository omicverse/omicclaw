"""``python -m omicos_oss`` — run one request, or report the capability surface.

    omicos-oss ask "cluster this and name the clusters" --adata pbmc.h5ad
    omicos-oss capabilities
    omicos-oss capabilities --category genetics

The ``ask`` form is the whole point: one command, one workspace, a readable
``history.jsonl`` when it finishes. No server, no gateway, no key file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(
        prog="omicos-oss",
        description="OmicOS-OSS — the open-source OmicOS agent distribution.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="run one request in a workspace")
    a.add_argument("request")
    a.add_argument("--adata", help="h5ad to load and pass to the agent")
    a.add_argument("--workspace", default=".", help="directory to work in")
    a.add_argument("--model", default="gpt-5.2")
    a.add_argument("--endpoint", default=None)
    a.add_argument("--api-key", default=None)
    a.add_argument("--no-record", action="store_true",
                   help="do not write history.jsonl")
    a.add_argument("--json", action="store_true",
                   help="print the run record as JSON instead of prose")

    c = sub.add_parser("capabilities", help="count what the agent can call")
    c.add_argument("--category", default=None)
    c.add_argument("--list", action="store_true",
                   help="print every entry point, not just the counts")

    args = ap.parse_args(argv)

    if args.cmd == "capabilities":
        from .capabilities import available_capabilities, capability_summary

        if args.list:
            for e in available_capabilities(args.category):
                print(f"{e['category']:22s} {e['name']:40s} {e['module']}")
            return 0
        s = capability_summary()
        if args.category:
            n = s["by_category"].get(args.category)
            if n is None:
                print(f"no category {args.category!r}; "
                      f"known: {', '.join(sorted(s['by_category']))}",
                      file=sys.stderr)
                return 2
            print(f"{args.category}: {n} registered entry points")
            return 0
        print(json.dumps(
            {k: v for k, v in s.items() if k != "by_category"},
            indent=2))
        return 0

    from .agent import Agent

    adata = None
    if args.adata:
        import anndata as ad

        adata = ad.read_h5ad(args.adata)

    agent = Agent(
        model=args.model, api_key=args.api_key, endpoint=args.endpoint,
        workspace=args.workspace, record=not args.no_record,
    )
    rec = agent.ask(args.request, adata)

    if args.json:
        print(json.dumps(rec.as_dict(), indent=2, ensure_ascii=False))
    else:
        if rec.error:
            print(f"error: {rec.error}", file=sys.stderr)
        if rec.final_text:
            print(rec.final_text)
        print(f"\n[{rec.steps} steps, {rec.elapsed_s}s"
              + (f", history at {Path(rec.history_path).name}"
                 if rec.history_path else "") + "]", file=sys.stderr)
    return 1 if rec.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
