"""The command line.

Every subcommand is a thin wrapper over something already tested elsewhere,
which is the point: a CLI that contains logic is a CLI whose logic has no
tests. This one parses arguments, calls one function, and prints.

`--store` decides everything about persistence. Given a path it uses Delta
and the data survives; given nothing it runs in memory, which is right for
`demo` and `benchmark` and wrong for anything else — so the commands that
write say so when they are about to write nowhere.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from signallake.core.erasure import ErasureRequest, Scope, SuppressionList
from signallake.eval.run import demonstrate_erasure, evaluate
from signallake.io.store import Tables, open_store
from signallake.resolve.pipeline import Pipeline
from signallake.serve.snapshot import DEFAULT_PATH as SNAPSHOT_DEFAULT

SALT_ENV = "SIGNALLAKE_ERASURE_SALT"
DEFAULT_SALT = "signallake-local-development-salt"


def _pipeline(args: argparse.Namespace) -> Pipeline:
    salt = os.environ.get(SALT_ENV) or DEFAULT_SALT
    return Pipeline(
        store=open_store(args.store),
        suppression=SuppressionList(salt=salt),
    )


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a batch from JSON, JSON Lines or CSV.

    The format is taken from the extension rather than sniffed. A sniffer
    that guesses wrong on one file in a thousand produces a silent partial
    load, and a silent partial load in bronze is permanent.
    """
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            loaded = loaded.get("rows", [])
        if not isinstance(loaded, list):
            raise SystemExit(f"{path} should hold a list of rows")
        return [dict(row) for row in loaded]
    if suffix in (".jsonl", ".ndjson"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        return list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    raise SystemExit(
        f"unsupported format {suffix!r}; use .json, .jsonl, .csv or .tsv"
    )


def _warn_if_ephemeral(args: argparse.Namespace) -> None:
    if args.store is None:
        print(
            "note: no --store given, so this runs in memory and nothing is "
            "kept. Pass --store ./lake to persist.",
            file=sys.stderr,
        )


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_ingest(args: argparse.Namespace) -> int:
    _warn_if_ephemeral(args)
    rows = _read_rows(Path(args.path))
    report = _pipeline(args).run(
        rows, source=args.source, batch_id=args.batch_id
    )
    print(report.summary())
    return 0 if report.completed else 1


def cmd_resolve(args: argparse.Namespace) -> int:
    """Re-resolve and re-publish from stored silver, without re-ingesting.

    The reason this is a command: changing a threshold or a survivorship
    weight should not require re-crawling anything.
    """
    pipeline = _pipeline(args)
    if not pipeline.store.exists(Tables.SILVER):
        print("nothing conformed yet — run `ingest` first", file=sys.stderr)
        return 1
    resolution, published = pipeline.resolve_only()
    print(resolution.summary())
    print(published.summary())
    return 0 if published.passed else 1


def cmd_forget(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    if not pipeline.store.exists(Tables.SILVER):
        print("nothing to erase — the lake is empty", file=sys.stderr)
        return 1
    report = pipeline.forget(ErasureRequest(
        args.subject,
        datetime.now(timezone.utc),
        scope=Scope(args.scope),
        reference=args.reference,
    ))
    print(report.summary())
    return 0 if report.is_complete else 1


def cmd_demo(args: argparse.Namespace) -> int:
    """Resolve the seeded dataset and show what it did, end to end."""
    result = evaluate()
    print(result.summary())
    print()
    print("Entities as resolved (by seed label):")
    for group in result.entity_groups:
        print(("* " if len(group) > 1 else "  ") + ", ".join(group))
    if result.unresolved:
        print()
        print("Quarantined before matching: " + ", ".join(result.unresolved))
    print()
    print("Erasure of the planted bridge record:")
    demo = demonstrate_erasure(result)
    print(demo.get("summary", demo.get("skipped", "")))
    return 0 if result.passed else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Score the resolver against the labelled set. Non-zero if it regressed.

    The CI gate. A matcher that quietly gets worse is the failure this whole
    project is arranged to prevent, so the build fails on it.
    """
    result = evaluate()
    if args.json:
        print(json.dumps({
            **result.benchmark.as_row(),
            "passed": result.passed,
            "mistakes": result.benchmark.mistake_rows(),
        }, indent=2))
    else:
        print(result.summary())
    return 0 if result.passed else 1


def cmd_snapshot(args: argparse.Namespace) -> int:
    """Emit a resolved run as JSON for the console to embed.

    This replaced a command that generated a whole HTML page. The page is
    now a Vite application under `frontend/`, which imports the file this
    writes; `npm run build` turns the pair into a static site.
    """
    from signallake.serve.snapshot import write

    target = write(args.output, indent=args.indent)
    print(f"wrote {target} ({target.stat().st_size:,} bytes)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:  # pragma: no cover - server
    try:
        import uvicorn
    except ImportError:
        print(
            "uvicorn is not installed; pip install 'signallake[serve]'",
            file=sys.stderr,
        )
        return 1
    if args.store:
        os.environ.setdefault("SIGNALLAKE_STORE", args.store)
    uvicorn.run(
        "signallake.serve.api:app", host=args.host, port=args.port,
        reload=args.reload,
    )
    return 0


def cmd_tables(args: argparse.Namespace) -> int:
    """What is in the lake, and how it got there."""
    store = open_store(args.store)
    names = store.tables()
    if not names:
        print("the lake is empty")
        return 0
    width = max(len(name) for name in names)
    print(f"{'table'.ljust(width)}  {'rows':>7}  {'version':>7}  history")
    for name in names:
        rows = len(store.read(name))
        history = store.history(name)
        recent = ", ".join(
            f"v{c.version} {c.operation.lower()} {c.rows_written}"
            for c in history[:3]
        )
        print(f"{name.ljust(width)}  {rows:>7}  {store.version(name):>7}  {recent}")
    return 0


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signallake",
        description=(
            "Entity resolution with provenance, bitemporal history and "
            "propagated erasure."
        ),
    )
    parser.add_argument(
        "--store",
        default=os.environ.get("SIGNALLAKE_STORE"),
        help="path to the Delta lake. Omit to run in memory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="load a batch and resolve it")
    ingest.add_argument("path", help=".json, .jsonl, .csv or .tsv")
    ingest.add_argument("--source", required=True,
                        help="the feed these rows came from")
    ingest.add_argument("--batch-id", default=None)
    ingest.set_defaults(func=cmd_ingest)

    resolve = sub.add_parser(
        "resolve", help="re-resolve from stored silver without re-ingesting"
    )
    resolve.set_defaults(func=cmd_resolve)

    forget = sub.add_parser("forget", help="carry out an erasure request")
    forget.add_argument("subject", help="an email or phone number")
    forget.add_argument(
        "--scope", default=Scope.FULL.value,
        choices=[scope.value for scope in Scope],
    )
    forget.add_argument("--reference", default="",
                        help="your own ticket reference")
    forget.set_defaults(func=cmd_forget)

    demo = sub.add_parser("demo", help="resolve the seeded dataset end to end")
    demo.set_defaults(func=cmd_demo)

    benchmark = sub.add_parser(
        "benchmark", help="score against the labelled set; non-zero if it regressed"
    )
    benchmark.add_argument("--json", action="store_true")
    benchmark.set_defaults(func=cmd_benchmark)

    snapshot = sub.add_parser(
        "snapshot", help="emit a resolved run as JSON for the console"
    )
    snapshot.add_argument(
        "output", nargs="?", default=str(SNAPSHOT_DEFAULT),
        help="where to write it; the console imports this path",
    )
    snapshot.add_argument(
        "--indent", type=int, default=None,
        help="pretty-print with this indent; omit for the compact build artefact",
    )
    snapshot.set_defaults(func=cmd_snapshot)

    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    tables = sub.add_parser("tables", help="what is in the lake")
    tables.set_defaults(func=cmd_tables)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
