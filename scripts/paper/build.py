"""Rebuilds the paper tables and figures from the tracked result files.

Usage: `python scripts/paper/build.py [--root ROOT] [--out OUT]`. The
default output is `reports/paper/` under the root, which git excludes. The
script reads only files that `git ls-files results` lists and writes only
under the output directory.
"""

import argparse
from collections.abc import Sequence
import pathlib

import paper_figures
import paper_tables

DEFAULT_OUT = pathlib.Path("reports", "paper")


def main(argv: Sequence[str] | None = None) -> int:
    """Builds every table and figure and prints the derived labels.

    Args:
        argv: The command-line arguments, without the program name.

    Returns:
        The exit status, 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
        help="repository root (default: the checkout holding this script)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=f"output directory (default: ROOT/{DEFAULT_OUT.as_posix()})",
    )
    args = parser.parse_args(argv)
    root: pathlib.Path = args.root
    out: pathlib.Path = args.out or root / DEFAULT_OUT
    tables = paper_tables.build_tables(root)
    written = paper_tables.write_tables(tables, out)
    written += paper_figures.write_figures(root, out)
    labels = next(t for t in tables if t.name == "secondary_labels")
    for row in labels.rows:
        rule, benchmark, label, inputs = row
        name = label.removeprefix(f"{paper_tables.SECONDARY}: ")
        print(f"{paper_tables.SECONDARY} {rule} {benchmark}: {name} ({inputs})")
    print(paper_tables.A33)
    print(f"Wrote {len(written)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
