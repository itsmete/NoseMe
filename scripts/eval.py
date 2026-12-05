#!/usr/bin/env python3
"""Score a fitter on synthetic scenes of real FLAME heads (landmark level) and log it in docs/EVAL.md.

    uv run python scripts/eval.py --set synth --tag NAME [--n 50] [--seed 0] [--with-profiles]
        [--fitter auto|mean|fitter] [--device cpu|cuda] [--no-table]

Writes runs/eval/<tag>/report.json (numbers only, gitignored) and one row in docs/EVAL.md (the row of the
same tag is replaced). ``auto`` is the Fitter of #7 when it exists, else the FLAME mean head. Needs the FLAME
assets (NOSEME_ASSETS). ``--set dev`` (leave one view out on real photos) is not built yet.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", dest="data", choices=["synth", "dev"], required=True)
    ap.add_argument("--tag", required=True, help="run name: letters, digits, dot, dash, underscore")
    ap.add_argument("--n", type=int, default=50, help="number of heads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-profiles", action="store_true", help="add right90 and left90 to the three views")
    ap.add_argument("--fitter", default="auto", help="auto, mean or fitter (see noseme_ml.eval.fitters)")
    ap.add_argument("--device", default=None, help="device of the Fitter (default: cuda if there is one)")
    ap.add_argument("--no-table", action="store_true", help="do not touch docs/EVAL.md")
    args = ap.parse_args(argv)
    if args.data == "dev":
        print("not available yet: needs data/dev photos and the profile outline (later PR)", file=sys.stderr)
        return 2
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.tag):
        ap.error(
            "--tag may only hold letters, digits, dot, dash and underscore, and starts with a letter or digit"
        )

    from noseme_ml.eval.fitters import make_fit, release
    from noseme_ml.eval.harness import BASE_VIEWS, PROFILE_VIEWS, evaluate, load_world, make_scenes
    from noseme_ml.eval.report import report, table_row, update_table

    views = BASE_VIEWS + (PROFILE_VIEWS if args.with_profiles else ())
    world = load_world("cpu")
    try:
        try:
            fitter, fit = make_fit(args.fitter, world, args.device)
        except (ValueError, LookupError) as err:
            ap.error(str(err))
        result = evaluate(fit, make_scenes(world, args.n, args.seed, views), world)
    finally:
        release()  # the GPU back, whatever happened
    out = ROOT / "runs" / "eval" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report(result, args.tag, fitter, args.seed, views), indent=2))
    row = table_row(result, args.tag, fitter, args.seed, views)
    if not args.no_table:
        update_table(ROOT / "docs" / "EVAL.md", args.tag, row)
    print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
