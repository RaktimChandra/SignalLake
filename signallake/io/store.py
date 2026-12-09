"""The storage port: one narrow interface, two implementations.

The architecture's position is that the resolution logic, the temporal model
and the trust model are the hard parts, and the engine is not. This module
is where that position is enforced: nothing under `core/` imports a storage
library, and everything an engine must provide is listed here in about a
dozen methods.

That is worth the indirection for three reasons that each cost real time
when they are missing.

**Tests run without a cluster.** `MemoryStore` is a complete implementation,
so the pipeline is exercised end to end in milliseconds. A test suite that
needs object storage gets run once a day instead of once a minute, and a
suite run once a day stops being a test suite.

**The engine is a decision that can be revisited.** This project runs on
delta-rs because it gives ACID commits and time travel without a JVM. That
is the right call for a single-node resolver and the wrong one at a scale
where Spark's shuffle earns its keep. Swapping it should be a new class, not
a migration.

**Time travel is part of the model, not a feature of the vendor.** The
bitemporal design needs to read a table as it stood at a past version. By
putting `read_version` in the port, the pipeline depends on the *capability*
rather than on Delta's spelling of it, and `MemoryStore` has to implement it
too — which is how you find out whether the capability is really being used
or just admired.

The port is deliberately append-and-overwrite only. No row-level update, no
upsert, no delete-by-predicate — because the layers above do not need them:
bronze appends, silver and gold rewrite a partition. Adding a method for
every operation an engine happens to offer is how a port stops being one.
Erasure is the single exception that needs rows gone, and it takes the
rewrite path rather than a mutation, so the commit history still shows what
happened.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

Record = Mapping[str, Any]


class StoreError(RuntimeError):
    """Raised for a storage failure the caller can act on."""


@dataclass(frozen=True)
class Commit:
    """One version of one table."""

    version: int
    timestamp: datetime
    operation: str
    rows_written: int

    def as_row(self) -> dict[str, Any]:
        return {
            "Version": self.version,
            "At": self.timestamp.isoformat(timespec="seconds"),
            "Operation": self.operation,
            "Rows written": self.rows_written,
        }


@runtime_checkable
class Store(Protocol):
    """Everything the pipeline needs from storage, and nothing more."""

    def exists(self, table: str) -> bool: ...

    def append(self, table: str, rows: Sequence[Record]) -> Commit: ...

    def overwrite(self, table: str, rows: Sequence[Record]) -> Commit: ...

    def read(self, table: str) -> list[dict[str, Any]]: ...

    def read_version(self, table: str, version: int) -> list[dict[str, Any]]: ...

    def version(self, table: str) -> int: ...

    def history(self, table: str) -> list[Commit]: ...

    def tables(self) -> list[str]: ...

    def drop(self, table: str) -> None: ...


# --------------------------------------------------------------------------
# In memory
# --------------------------------------------------------------------------


@dataclass
class _MemoryTable:
    versions: list[list[dict[str, Any]]] = field(default_factory=list)
    commits: list[Commit] = field(default_factory=list)


@dataclass
class MemoryStore:
    """A full implementation that keeps every version in memory.

    Not a mock. Mocks assert that a call was made; this keeps the data, so a
    test can check what the pipeline actually wrote and read it back at an
    old version. The difference matters most for the bitemporal tests, where
    the thing under test *is* the history.
    """

    _tables: dict[str, _MemoryTable] = field(default_factory=dict)

    def exists(self, table: str) -> bool:
        return table in self._tables and bool(self._tables[table].versions)

    def _commit(
        self,
        table: str,
        rows: Sequence[Record],
        operation: str,
        rows_written: int,
    ) -> Commit:
        """Store a new version.

        `rows_written` is passed in rather than derived from `rows`, which
        holds the whole table after the write. An append must report what it
        added, not the size it produced — otherwise every append reads as a
        full rewrite in the history, which is the one distinction the history
        exists to make.
        """
        held = self._tables.setdefault(table, _MemoryTable())
        # Copy each row: callers routinely keep mutating the list they just
        # wrote, and a store sharing structure with them would silently
        # rewrite its own history after the fact.
        held.versions.append([dict(row) for row in rows])
        commit = Commit(
            version=len(held.versions) - 1,
            timestamp=datetime.now(timezone.utc),
            operation=operation,
            rows_written=rows_written,
        )
        held.commits.append(commit)
        return commit

    def append(self, table: str, rows: Sequence[Record]) -> Commit:
        existing = self.read(table) if self.exists(table) else []
        return self._commit(
            table, existing + [dict(r) for r in rows], "APPEND", len(rows)
        )

    def overwrite(self, table: str, rows: Sequence[Record]) -> Commit:
        return self._commit(table, rows, "OVERWRITE", len(rows))

    def read(self, table: str) -> list[dict[str, Any]]:
        if not self.exists(table):
            raise StoreError(f"table {table!r} does not exist")
        return [dict(row) for row in self._tables[table].versions[-1]]

    def read_version(self, table: str, version: int) -> list[dict[str, Any]]:
        if not self.exists(table):
            raise StoreError(f"table {table!r} does not exist")
        versions = self._tables[table].versions
        if not 0 <= version < len(versions):
            raise StoreError(
                f"table {table!r} has versions 0..{len(versions) - 1}, "
                f"not {version}"
            )
        return [dict(row) for row in versions[version]]

    def version(self, table: str) -> int:
        if not self.exists(table):
            raise StoreError(f"table {table!r} does not exist")
        return len(self._tables[table].versions) - 1

    def history(self, table: str) -> list[Commit]:
        if not self.exists(table):
            raise StoreError(f"table {table!r} does not exist")
        # Newest first, matching Delta's own ordering, so a caller reading
        # history does not have to know which store it is talking to. A port
        # whose implementations disagree on ordering is a port that leaks.
        return list(reversed(self._tables[table].commits))

    def tables(self) -> list[str]:
        return sorted(name for name in self._tables if self.exists(name))

    def drop(self, table: str) -> None:
        self._tables.pop(table, None)


# --------------------------------------------------------------------------
# Delta Lake
# --------------------------------------------------------------------------


class DeltaStore:
    """Delta Lake through delta-rs — ACID commits and time travel, no JVM.

    delta-rs rather than PySpark deliberately. The resolution work here is
    single-node: blocking caps every comparison set, and the whole candidate
    graph fits in memory by design. Spark would add a cluster, a shuffle and
    a JVM to a workload that needs none of them, and in exchange for that it
    would give a transaction log this already has.

    Rows are written through pyarrow. Schema evolution is allowed on
    append-only tables, because a source adding a column is the case the
    contracts deliberately pass through, and a store that rejected it would
    override that decision from underneath.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            import pyarrow  # noqa: F401
            from deltalake import DeltaTable, write_deltalake  # noqa: F401
        except ImportError as error:   # pragma: no cover - environment guard
            raise StoreError(
                "DeltaStore needs deltalake and pyarrow installed; "
                "MemoryStore is a complete alternative for tests"
            ) from error

    def _path(self, table: str) -> Path:
        if not table or "/" in table or table.startswith("."):
            raise StoreError(f"invalid table name {table!r}")
        return self.root / table

    def exists(self, table: str) -> bool:
        from deltalake import DeltaTable

        return DeltaTable.is_deltatable(str(self._path(table)))

    def _to_arrow(
        self, rows: Sequence[Record], table: str,
        mode: Literal["append", "overwrite"],
    ):
        import pyarrow as pa

        if not rows:
            # Emptying a table that exists is a legitimate state — erasing
            # the last record held must be possible, and MemoryStore has
            # always allowed it. Writing zero rows under the table's own
            # schema keeps the two implementations honest.
            #
            # Creating one is still refused: with no rows there is no schema
            # to infer, Delta would commit a schema-less table, and every
            # later append would then fail for a reason pointing at the
            # wrong commit.
            if mode == "overwrite" and self.exists(table):
                from deltalake import DeltaTable

                # delta-rs returns an arro3 schema; pa.schema imports it
                # through the Arrow C data interface rather than by
                # conversion, so no type mapping is written by hand here.
                stored = DeltaTable(str(self._path(table))).schema().to_arrow()
                return pa.Table.from_pylist([], schema=pa.schema(stored))
            raise StoreError(
                f"refusing to create {table!r} from an empty batch: there is "
                f"no schema to infer"
            )
        # Union of keys across the batch, so a row missing a field becomes a
        # null rather than shifting the schema between commits.
        columns: list[str] = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        return pa.table({
            name: [_arrow_safe(row.get(name)) for row in rows]
            for name in columns
        })

    def _write(
        self, table: str, rows: Sequence[Record],
        mode: Literal["append", "overwrite"],
    ) -> Commit:
        from deltalake import write_deltalake

        write_deltalake(
            str(self._path(table)),
            self._to_arrow(rows, table, mode),
            mode=mode,
            schema_mode="merge" if mode == "append" else "overwrite",
        )
        return Commit(
            version=self.version(table),
            timestamp=datetime.now(timezone.utc),
            operation=mode.upper(),
            rows_written=len(rows),
        )

    def append(self, table: str, rows: Sequence[Record]) -> Commit:
        return self._write(table, rows, "append")

    def overwrite(self, table: str, rows: Sequence[Record]) -> Commit:
        return self._write(table, rows, "overwrite")

    def _table(self, table: str, version: int | None = None):
        from deltalake import DeltaTable

        if not self.exists(table):
            raise StoreError(f"table {table!r} does not exist")
        loaded = DeltaTable(str(self._path(table)))
        if version is not None:
            try:
                loaded.load_as_version(version)
            except Exception as error:
                raise StoreError(
                    f"table {table!r} has no version {version}"
                ) from error
        return loaded

    @staticmethod
    def _rows(loaded) -> list[dict[str, Any]]:
        """Read through Arrow rather than pandas, so a null stays a null.

        pandas turns a missing string into `nan`, and `nan` is a float that
        is not equal to itself — so a caller checking `if value is None`
        passes it straight through into a contract check, a hash, or a
        golden value. MemoryStore returns None, and a port whose two
        implementations disagree about absence leaks at exactly the place
        nobody tests.
        """
        return loaded.to_pyarrow_table(engine="datafusion").to_pylist()

    def read(self, table: str) -> list[dict[str, Any]]:
        return self._rows(self._table(table))

    def read_version(self, table: str, version: int) -> list[dict[str, Any]]:
        return self._rows(self._table(table, version))

    def version(self, table: str) -> int:
        # Via _table, not DeltaTable directly: constructing one on a missing
        # path raises delta-rs's own TableNotFoundError, and a caller would
        # then need a different `except` depending on which store it was
        # handed. Every failure in the port surfaces as StoreError.
        return self._table(table).version()

    def history(self, table: str) -> list[Commit]:
        """Delta's commit log, translated into the port's own vocabulary.

        Delta records both an append and an overwrite as operation "WRITE"
        and puts the distinction in operationParameters["mode"]. The port
        promises APPEND and OVERWRITE, so the translation happens here —
        letting the engine's spelling reach callers is how an abstraction
        ends up with two meanings for one field.
        """
        commits: list[Commit] = []
        for entry in self._table(table).history():
            metrics = entry.get("operationMetrics") or {}
            parameters = entry.get("operationParameters") or {}
            mode = str(parameters.get("mode", "")).upper()
            commits.append(Commit(
                version=int(entry.get("version", -1)),
                timestamp=datetime.fromtimestamp(
                    int(entry.get("timestamp", 0)) / 1000, tz=timezone.utc
                ),
                operation=mode or str(entry.get("operation", "")),
                rows_written=int(metrics.get("num_added_rows", 0) or 0),
            ))
        return commits

    def tables(self) -> list[str]:
        return sorted(
            path.name for path in self.root.iterdir()
            if path.is_dir() and self.exists(path.name)
        )

    def drop(self, table: str) -> None:
        shutil.rmtree(self._path(table), ignore_errors=True)


def _arrow_safe(value: Any) -> Any:
    """Coerce a value pyarrow would refuse into one it accepts.

    Resolution produces nested explanations and enum members. Rather than
    flattening those at every call site, anything that is not a scalar is
    stored as JSON — readable, queryable with DuckDB's JSON functions, and
    lossless for the audit payloads that need it.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=str)
    return str(value)


# --------------------------------------------------------------------------
# Table names
# --------------------------------------------------------------------------


class Tables:
    """Every table the pipeline writes, named in one place.

    String literals scattered through layer code is how a typo becomes a
    second, empty table that nothing reads and nobody notices.
    """

    BRONZE = "bronze_contacts"
    BRONZE_QUARANTINE = "bronze_quarantine"
    SILVER = "silver_contacts"
    SILVER_QUARANTINE = "silver_quarantine"
    GOLD = "gold_entities"
    GOLD_FIELDS = "gold_entity_fields"
    GOLD_QUARANTINE = "gold_quarantine"
    REVIEW = "review_queue"
    REFRESH = "refresh_queue"
    ERASURE_CERTIFICATES = "erasure_certificates"
    TOMBSTONES = "tombstones"

    @classmethod
    def all(cls) -> list[str]:
        return sorted(
            value for name, value in vars(cls).items()
            if name.isupper() and isinstance(value, str)
        )


def open_store(root: str | Path | None = None) -> Store:
    """Return a Delta store when given a path, an in-memory one otherwise.

    One function so that the CLI, the tests and the API all choose the same
    way, and so that "no path given" has a working meaning rather than being
    an error — a first run with no configuration should still do something.
    """
    if root is None:
        return MemoryStore()
    return DeltaStore(root)


def copy_table(source: Store, target: Store, table: str) -> Commit:
    """Move one table's current state between stores.

    The reason the port exists, demonstrated: promoting a local Memory run
    into Delta, or pulling a Delta table into memory to debug it, is a
    function rather than a project.
    """
    return target.overwrite(table, source.read(table))
