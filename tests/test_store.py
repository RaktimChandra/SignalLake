"""Tests for the storage port.

Both implementations are driven through the same test body, because a port
whose implementations disagree is not a port — it is two APIs that happen to
share a name, and the disagreement surfaces in production rather than here.
"""

from __future__ import annotations

import pytest

from signallake.io.store import (
    Commit,
    DeltaStore,
    MemoryStore,
    Store,
    StoreError,
    Tables,
    copy_table,
    open_store,
)

ROWS = [
    {"record_id": "r1", "email": "priya@acme.com", "confidence": 0.9},
    {"record_id": "r2", "email": "sam@globex.com", "confidence": 0.4},
]


@pytest.fixture(params=["memory", "delta"])
def store(request, tmp_path) -> Store:
    """Every behavioural test runs against both implementations."""
    if request.param == "memory":
        return MemoryStore()
    return DeltaStore(tmp_path / "lake")


# --------------------------------------------------------------------------
# The contract both implementations must honour
# --------------------------------------------------------------------------


class TestPortContract:
    def test_a_fresh_store_has_no_tables(self, store: Store) -> None:
        assert store.tables() == []
        assert not store.exists(Tables.BRONZE)

    def test_append_creates_the_table_and_reads_back(self, store: Store) -> None:
        commit = store.append(Tables.BRONZE, ROWS)
        assert commit.rows_written == 2
        assert store.exists(Tables.BRONZE)
        read = store.read(Tables.BRONZE)
        assert sorted(r["record_id"] for r in read) == ["r1", "r2"]

    def test_append_adds_rather_than_replaces(self, store: Store) -> None:
        store.append(Tables.BRONZE, ROWS)
        store.append(Tables.BRONZE, [{"record_id": "r3", "email": "a@b.com",
                                      "confidence": 0.5}])
        assert len(store.read(Tables.BRONZE)) == 3

    def test_an_append_reports_what_it_added_not_the_total(
        self, store: Store
    ) -> None:
        # Otherwise every append reads as a full rewrite in the history,
        # which is the one distinction the history exists to make.
        store.append(Tables.BRONZE, ROWS)
        second = store.append(
            Tables.BRONZE, [{"record_id": "r3", "email": "a@b.com",
                             "confidence": 0.5}]
        )
        assert second.rows_written == 1
        assert store.history(Tables.BRONZE)[0].rows_written == 1

    def test_overwrite_replaces_everything(self, store: Store) -> None:
        store.append(Tables.SILVER, ROWS)
        store.overwrite(Tables.SILVER, [{"record_id": "r9", "email": "z@z.com",
                                         "confidence": 0.1}])
        read = store.read(Tables.SILVER)
        assert [r["record_id"] for r in read] == ["r9"]

    def test_versions_advance_with_each_commit(self, store: Store) -> None:
        store.append(Tables.BRONZE, ROWS)
        assert store.version(Tables.BRONZE) == 0
        store.append(Tables.BRONZE, ROWS)
        assert store.version(Tables.BRONZE) == 1

    def test_an_old_version_is_still_readable(self, store: Store) -> None:
        # Time travel is part of the bitemporal model, so it belongs in the
        # port rather than being reached for through one engine's API.
        store.append(Tables.GOLD, ROWS)
        store.overwrite(Tables.GOLD, [{"record_id": "r9", "email": "z@z.com",
                                       "confidence": 0.1}])
        assert len(store.read_version(Tables.GOLD, 0)) == 2
        assert len(store.read(Tables.GOLD)) == 1

    def test_history_is_newest_first_in_both_stores(self, store: Store) -> None:
        store.append(Tables.BRONZE, ROWS)
        store.overwrite(Tables.BRONZE, ROWS)
        history = store.history(Tables.BRONZE)
        assert [c.version for c in history] == [1, 0]

    def test_both_stores_name_the_operation_the_same_way(
        self, store: Store
    ) -> None:
        # Delta logs both as "WRITE" and hides the distinction in its
        # operationParameters. The port promises APPEND and OVERWRITE, so the
        # adapter translates rather than letting the engine's spelling leak.
        store.append(Tables.BRONZE, ROWS)
        store.overwrite(Tables.BRONZE, ROWS)
        assert [c.operation for c in store.history(Tables.BRONZE)] == [
            "OVERWRITE", "APPEND"
        ]

    def test_tables_lists_only_what_was_written(self, store: Store) -> None:
        store.append(Tables.BRONZE, ROWS)
        store.append(Tables.SILVER, ROWS)
        assert store.tables() == sorted([Tables.BRONZE, Tables.SILVER])

    def test_drop_removes_a_table(self, store: Store) -> None:
        store.append(Tables.BRONZE, ROWS)
        store.drop(Tables.BRONZE)
        assert not store.exists(Tables.BRONZE)

    def test_dropping_an_absent_table_is_harmless(self, store: Store) -> None:
        store.drop("never_existed")

    def test_reading_an_absent_table_raises_a_usable_error(
        self, store: Store
    ) -> None:
        with pytest.raises(StoreError, match="does not exist"):
            store.read("never_existed")

    def test_reading_an_absent_version_raises(self, store: Store) -> None:
        store.append(Tables.BRONZE, ROWS)
        with pytest.raises(StoreError):
            store.read_version(Tables.BRONZE, 7)

    def test_every_read_path_rejects_an_absent_table_the_same_way(
        self, store: Store
    ) -> None:
        for call in (
            lambda: store.read("never_existed"),
            lambda: store.read_version("never_existed", 0),
            lambda: store.version("never_existed"),
            lambda: store.history("never_existed"),
        ):
            with pytest.raises(StoreError):
                call()

    def test_a_row_missing_a_field_becomes_a_null_not_a_shift(
        self, store: Store
    ) -> None:
        # Writing a ragged batch must not silently reassign values to the
        # wrong columns, which is what a positional writer would do.
        store.append(Tables.SILVER, [
            {"record_id": "r1", "email": "a@b.com", "title": "CFO"},
            {"record_id": "r2", "email": "c@d.com"},
        ])
        read = {r["record_id"]: r for r in store.read(Tables.SILVER)}
        assert read["r1"]["title"] == "CFO"
        # Both stores must report absence the same way. pandas would hand
        # back nan here, which is a float that fails `is None` and then flows
        # into a contract check or a hash unnoticed.
        assert read["r2"].get("title") is None

    def test_both_stores_satisfy_the_protocol(self, store: Store) -> None:
        assert isinstance(store, Store)


# --------------------------------------------------------------------------
# MemoryStore specifics
# --------------------------------------------------------------------------


class TestMemoryStore:
    def test_it_does_not_share_structure_with_the_caller(self) -> None:
        # A store that holds the caller's list rewrites its own history the
        # next time the caller touches that list.
        store = MemoryStore()
        rows = [{"record_id": "r1", "title": "CFO"}]
        store.append(Tables.BRONZE, rows)
        rows[0]["title"] = "TAMPERED"
        assert store.read(Tables.BRONZE)[0]["title"] == "CFO"

    def test_reading_does_not_hand_out_the_stored_rows(self) -> None:
        store = MemoryStore()
        store.append(Tables.BRONZE, [{"record_id": "r1", "title": "CFO"}])
        read = store.read(Tables.BRONZE)
        read[0]["title"] = "TAMPERED"
        assert store.read(Tables.BRONZE)[0]["title"] == "CFO"

    def test_it_keeps_every_version_not_just_the_last(self) -> None:
        store = MemoryStore()
        for index in range(5):
            store.overwrite(Tables.GOLD, [{"n": index}])
        assert [store.read_version(Tables.GOLD, v)[0]["n"] for v in range(5)] == [
            0, 1, 2, 3, 4
        ]

    def test_a_dropped_table_stops_existing_without_erroring_on_read(
        self
    ) -> None:
        store = MemoryStore()
        store.append(Tables.BRONZE, ROWS)
        store.drop(Tables.BRONZE)
        assert not store.exists(Tables.BRONZE)
        assert Tables.BRONZE not in store.tables()
        with pytest.raises(StoreError):
            store.version(Tables.BRONZE)


# --------------------------------------------------------------------------
# DeltaStore specifics
# --------------------------------------------------------------------------


class TestDeltaStore:
    def test_it_refuses_an_empty_batch(self, tmp_path) -> None:
        # Delta would create a schema-less table, which then fails every
        # later append for a reason that points at the wrong commit.
        store = DeltaStore(tmp_path / "lake")
        with pytest.raises(StoreError, match="empty batch"):
            store.append(Tables.BRONZE, [])

    @pytest.mark.parametrize("name", ["", "a/b", ".hidden"])
    def test_it_refuses_a_table_name_that_escapes_the_root(
        self, tmp_path, name
    ) -> None:
        store = DeltaStore(tmp_path / "lake")
        with pytest.raises(StoreError, match="invalid table name"):
            store.exists(name)

    def test_a_new_column_on_append_is_accepted(self, tmp_path) -> None:
        # The contracts deliberately pass a new field through, so a store
        # that rejected it would override that decision from underneath.
        store = DeltaStore(tmp_path / "lake")
        store.append(Tables.BRONZE, [{"record_id": "r1", "email": "a@b.com"}])
        store.append(
            Tables.BRONZE,
            [{"record_id": "r2", "email": "c@d.com", "linkedin": "x"}],
        )
        read = {r["record_id"]: r for r in store.read(Tables.BRONZE)}
        assert read["r2"]["linkedin"] == "x"

    def test_nested_values_survive_a_round_trip_as_json(self, tmp_path) -> None:
        # Resolution produces nested explanations. Flattening them at every
        # call site is worse than storing them as queryable JSON.
        store = DeltaStore(tmp_path / "lake")
        store.append(Tables.GOLD, [{
            "entity_id": "e1",
            "evidence": ["surname exact", "employer exact"],
            "signals": {"recency": 1.0},
        }])
        row = store.read(Tables.GOLD)[0]
        assert "surname exact" in row["evidence"]
        assert "recency" in row["signals"]

    def test_values_arrow_cannot_hold_are_stored_without_being_lost(
        self, tmp_path
    ) -> None:
        # Resolution hands over enums, timestamps and dataclasses. Each needs
        # a defined landing rather than an exception three layers down.
        from datetime import datetime, timezone

        from signallake.core.confidence import Band

        store = DeltaStore(tmp_path / "lake")
        store.append(Tables.GOLD, [{
            "entity_id": "e1",
            "recorded_from": datetime(2026, 4, 2, tzinfo=timezone.utc),
            "band": Band.FRESH,
            "note": None,
        }])
        row = store.read(Tables.GOLD)[0]
        assert row["recorded_from"].startswith("2026-04-02")
        assert "fresh" in row["band"]
        assert row["note"] is None

    def test_an_unanticipated_type_lands_as_text_rather_than_erroring(
        self, tmp_path
    ) -> None:
        # The fallback matters more than it looks: a write failing three
        # layers down on an unexpected type loses the whole batch, whereas a
        # value stored as its own repr is recoverable from the table.
        from decimal import Decimal

        store = DeltaStore(tmp_path / "lake")
        store.append(Tables.GOLD, [{
            "entity_id": "e1",
            "odd": Decimal("1.25"),
            "also_odd": {"a", "b"},
        }])
        row = store.read(Tables.GOLD)[0]
        assert row["odd"] == "1.25"
        assert "a" in row["also_odd"]

    def test_the_commit_log_is_real_delta_history(self, tmp_path) -> None:
        store = DeltaStore(tmp_path / "lake")
        store.append(Tables.BRONZE, ROWS)
        store.overwrite(Tables.BRONZE, ROWS)
        history = store.history(Tables.BRONZE)
        assert len(history) == 2
        assert all(isinstance(c, Commit) for c in history)
        assert history[0].timestamp.tzinfo is not None


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


class TestHelpers:
    def test_open_store_without_a_path_gives_a_working_store(self) -> None:
        # A first run with no configuration should still do something rather
        # than fail on a missing setting.
        store = open_store()
        assert isinstance(store, MemoryStore)
        store.append(Tables.BRONZE, ROWS)
        assert len(store.read(Tables.BRONZE)) == 2

    def test_open_store_with_a_path_gives_delta(self, tmp_path) -> None:
        assert isinstance(open_store(tmp_path / "lake"), DeltaStore)

    def test_a_table_can_be_promoted_from_memory_into_delta(
        self, tmp_path
    ) -> None:
        # The reason the port exists, exercised: promoting a local run into
        # Delta is a function, not a project.
        memory = MemoryStore()
        memory.append(Tables.GOLD, ROWS)
        delta = DeltaStore(tmp_path / "lake")
        copy_table(memory, delta, Tables.GOLD)
        assert sorted(r["record_id"] for r in delta.read(Tables.GOLD)) == [
            "r1", "r2"
        ]

    def test_a_delta_table_can_be_pulled_back_into_memory(
        self, tmp_path
    ) -> None:
        delta = DeltaStore(tmp_path / "lake")
        delta.append(Tables.GOLD, ROWS)
        memory = MemoryStore()
        copy_table(delta, memory, Tables.GOLD)
        assert len(memory.read(Tables.GOLD)) == 2

    def test_every_table_name_is_listed_in_one_place(self) -> None:
        names = Tables.all()
        assert Tables.BRONZE in names
        assert Tables.ERASURE_CERTIFICATES in names
        assert len(names) == len(set(names))      # no duplicate literals

    def test_the_commit_row_is_readable(self) -> None:
        store = MemoryStore()
        row = store.append(Tables.BRONZE, ROWS).as_row()
        assert row["Operation"] == "APPEND"
        assert row["Rows written"] == 2
