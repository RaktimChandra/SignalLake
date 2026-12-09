"""Tests for state that has to outlive the process.

Every test here guards a bug found by running the CLI twice rather than by
reasoning about the code. They share one shape: the in-process tests passed
because the object under test was still in memory, and the failure only
appeared when a second process had to rebuild it from storage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from signallake.cli import main
from signallake.core.erasure import (
    CertificateChain,
    ErasureRequest,
    Scope,
    SuppressionList,
)
from signallake.io.store import DeltaStore, MemoryStore, Store, StoreError, Tables
from signallake.resolve.pipeline import Pipeline

SALT = "persistence-test-salt"
NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)

BATCH = [
    {"name": "Priyanka Raghunathan", "email": "Priya@Acme.com",
     "job_title": "VP Finance", "company": "Acme Corp. Inc.",
     "observed_at": "2024-06-01"},
    {"name": "P. Raghunathan", "work_email": "priya@acme.com",
     "position": "CFO", "employer": "Acme Corporation",
     "observed_at": "2026-11-01"},
    {"name": "Sam Okafor", "direct_dial": "+1 (415) 555-0199",
     "company": "Globex", "observed_at": "2026-10-01"},
]


def fresh_pipeline(store: Store) -> Pipeline:
    """A pipeline as a new process would build it: empty in-memory state."""
    return Pipeline(store=store, suppression=SuppressionList(salt=SALT))


# --------------------------------------------------------------------------
# Round-tripping the records themselves
# --------------------------------------------------------------------------


class TestTombstoneRecords:
    def test_the_stored_record_keeps_the_full_digest(self) -> None:
        # The display row truncates it, and a truncated digest can never be
        # matched against an incoming value — so a tombstone persisted from
        # as_row() is not a tombstone.
        held = SuppressionList(salt=SALT)
        stone = held.add("priya@acme.com", at=NOW)
        assert stone.as_record()["digest"] == stone.digest
        assert len(stone.as_record()["digest"]) == 64
        assert stone.as_row()["Digest"].endswith("…")

    def test_a_list_round_trips_and_still_suppresses(self) -> None:
        held = SuppressionList(salt=SALT)
        held.add("priya@acme.com", at=NOW)
        restored = SuppressionList(salt=SALT)
        assert restored.load(held.as_records()) == 1
        assert restored.is_suppressed("PRIYA@ACME.COM")

    def test_loading_keeps_the_earlier_date_on_a_clash(self) -> None:
        # The first date is the one an audit asks about.
        earlier = datetime(2026, 1, 1, tzinfo=timezone.utc)
        held = SuppressionList(salt=SALT)
        held.add("a@b.com", at=NOW)
        held.load([{"digest": held.as_records()[0]["digest"],
                    "created_at": earlier.isoformat(), "reason": "x"}])
        assert next(iter(held.tombstones.values())).created_at == earlier

    def test_rows_without_a_digest_are_skipped(self) -> None:
        held = SuppressionList(salt=SALT)
        held.load([{"created_at": NOW.isoformat()}, {"digest": ""}])
        assert len(held) == 0


class TestCertificateRecords:
    @staticmethod
    def _chain() -> CertificateChain:
        chain = CertificateChain()
        for index in range(3):
            chain.append(
                subject_digest=f"{index:064d}",
                scope=Scope.FULL,
                requested_at=NOW, completed_at=NOW,
                records_removed=index, fields_rewritten=0,
                history_rows_removed=0, clusters_split=0,
            )
        return chain

    def test_a_round_tripped_chain_still_verifies(self) -> None:
        # A chain persisted from the display rows cannot be verified: the
        # digests are abbreviated and the payload fields reformatted, so
        # recomputing gives a different answer and every certificate reads
        # as tampered with.
        restored = CertificateChain()
        assert restored.load(self._chain().as_records()) == 3
        assert restored.is_intact
        assert [c.sequence for c in restored.certificates] == [1, 2, 3]

    def test_loading_restores_order_regardless_of_row_order(self) -> None:
        records = list(reversed(self._chain().as_records()))
        restored = CertificateChain()
        restored.load(records)
        assert [c.sequence for c in restored.certificates] == [1, 2, 3]
        assert restored.is_intact

    def test_loading_replaces_rather_than_appends(self) -> None:
        # A chain is an ordered whole; merging into a partly-built one would
        # renumber certificates and break every link after the join.
        chain = self._chain()
        chain.load(self._chain().as_records())
        assert len(chain.certificates) == 3
        assert chain.is_intact

    def test_a_restored_chain_continues_from_its_head(self) -> None:
        restored = CertificateChain()
        restored.load(self._chain().as_records())
        fourth = restored.append(
            subject_digest="z" * 64,
            scope=Scope.FULL,
            requested_at=NOW, completed_at=NOW,
            records_removed=1, fields_rewritten=0,
            history_rows_removed=0, clusters_split=0,
        )
        assert fourth.sequence == 4
        assert restored.is_intact


# --------------------------------------------------------------------------
# Emptying a table
# --------------------------------------------------------------------------


@pytest.fixture(params=["memory", "delta"])
def store(request, tmp_path) -> Store:
    if request.param == "memory":
        return MemoryStore()
    return DeltaStore(tmp_path / "lake")


class TestEmptyingATable:
    def test_a_table_that_exists_can_be_emptied(self, store: Store) -> None:
        # Erasing the last record held must be possible. DeltaStore refused
        # it while MemoryStore allowed it — a divergence the shared test
        # body should have caught, and now does.
        store.append("t", [{"a": "x", "b": 1}])
        store.overwrite("t", [])
        assert store.read("t") == []
        assert store.version("t") == 1

    def test_the_table_still_works_afterwards(self, store: Store) -> None:
        store.append("t", [{"a": "x", "b": 1}])
        store.overwrite("t", [])
        store.append("t", [{"a": "y", "b": 2}])
        assert store.read("t") == [{"a": "y", "b": 2}]

    def test_creating_a_table_from_nothing_is_still_refused(
        self, tmp_path
    ) -> None:
        # With no rows there is no schema to infer; Delta would commit a
        # schema-less table and every later append would fail for a reason
        # pointing at the wrong commit.
        delta = DeltaStore(tmp_path / "lake")
        with pytest.raises(StoreError, match="no schema to infer"):
            delta.overwrite("never_existed", [])


# --------------------------------------------------------------------------
# Across processes
# --------------------------------------------------------------------------


class TestAcrossProcesses:
    """Each test rebuilds the pipeline from the store, as a new process would."""

    @staticmethod
    def _lake(tmp_path) -> Store:
        store = DeltaStore(tmp_path / "lake")
        fresh_pipeline(store).run(
            BATCH, source="crm", batch_id="b1", now=NOW
        )
        return store

    def test_an_erasure_survives_a_restart(self, tmp_path) -> None:
        # The bug this guards: the tombstone reached the table, the next
        # invocation built an empty suppression list, and the subject was
        # re-ingested on the following crawl. In-process tests never saw it.
        store = self._lake(tmp_path)
        fresh_pipeline(store).forget(
            ErasureRequest("priya@acme.com", NOW), now=NOW
        )

        second_run = fresh_pipeline(store).run(
            BATCH, source="crm", batch_id="b2", now=NOW
        )
        assert second_run.bronze.suppressed == 2
        assert all(
            "Raghunathan" not in str(row)
            for row in store.read(Tables.GOLD)
        )

    def test_the_certificate_chain_continues_rather_than_restarting(
        self, tmp_path
    ) -> None:
        store = self._lake(tmp_path)
        first = fresh_pipeline(store).forget(
            ErasureRequest("priya@acme.com", NOW), now=NOW
        )
        assert first.certificate.sequence == 1

        later = fresh_pipeline(store)
        second = later.forget(
            ErasureRequest("+14155550199", NOW), now=NOW
        )
        assert second.certificate.sequence == 2
        assert later.certificates.is_intact
        assert len(later.certificates.certificates) == 2

    def test_erasing_everyone_empties_the_derived_tables(
        self, tmp_path
    ) -> None:
        # Guarding the write with `if rows:` left the last published entity
        # visible after everybody had been erased. A derived table has to
        # track its source down to zero.
        store = self._lake(tmp_path)
        for subject in ("priya@acme.com", "+14155550199"):
            fresh_pipeline(store).forget(
                ErasureRequest(subject, NOW), now=NOW
            )
        assert store.read(Tables.GOLD) == []
        assert store.read(Tables.GOLD_FIELDS) == []
        assert store.read(Tables.SILVER) == []

    def test_the_tombstones_outlive_the_entities(self, tmp_path) -> None:
        store = self._lake(tmp_path)
        for subject in ("priya@acme.com", "+14155550199"):
            fresh_pipeline(store).forget(
                ErasureRequest(subject, NOW), now=NOW
            )
        assert len(store.read(Tables.TOMBSTONES)) == 2
        assert len(store.read(Tables.ERASURE_CERTIFICATES)) == 2

    def test_load_is_idempotent_and_cheap_on_an_empty_lake(self) -> None:
        pipeline = fresh_pipeline(MemoryStore())
        assert pipeline.load() is pipeline.load()
        assert len(pipeline.suppression) == 0


# --------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------


class TestCli:
    def test_ingest_resolve_and_forget_across_invocations(
        self, tmp_path, capsys
    ) -> None:
        lake = str(tmp_path / "lake")
        batch = tmp_path / "batch.json"
        batch.write_text(json.dumps(BATCH), encoding="utf-8")

        assert main(["--store", lake, "ingest", str(batch), "--source", "crm"]) == 0
        assert "2 entities" in capsys.readouterr().out

        assert main(["--store", lake, "resolve"]) == 0
        assert main(["--store", lake, "forget", "priya@acme.com"]) == 0
        assert "certificate #1" in capsys.readouterr().out

        assert main(["--store", lake, "ingest", str(batch), "--source", "crm"]) == 0
        assert "2 suppressed" in capsys.readouterr().out

    def test_tables_reports_what_is_in_the_lake(self, tmp_path, capsys) -> None:
        lake = str(tmp_path / "lake")
        batch = tmp_path / "batch.json"
        batch.write_text(json.dumps(BATCH), encoding="utf-8")
        main(["--store", lake, "ingest", str(batch), "--source", "crm"])
        capsys.readouterr()
        assert main(["--store", lake, "tables"]) == 0
        printed = capsys.readouterr().out
        assert Tables.GOLD in printed
        assert "append" in printed

    def test_tables_on_an_empty_lake(self, capsys) -> None:
        assert main(["tables"]) == 0
        assert "empty" in capsys.readouterr().out

    def test_resolve_before_any_ingest_fails_cleanly(self, capsys) -> None:
        assert main(["resolve"]) == 1
        assert "run `ingest` first" in capsys.readouterr().err

    def test_forget_on_an_empty_lake_fails_cleanly(self, capsys) -> None:
        assert main(["forget", "a@b.com"]) == 1
        assert "lake is empty" in capsys.readouterr().err

    def test_benchmark_passes_and_can_emit_json(self, capsys) -> None:
        assert main(["benchmark", "--json"]) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert parsed["Precision"] == 1.0
        assert parsed["passed"] is True

    def test_demo_runs_end_to_end(self, capsys) -> None:
        assert main(["demo"]) == 0
        printed = capsys.readouterr().out
        assert "Thresholds: MET" in printed
        assert "Erasure of the planted bridge record" in printed

    def test_snapshot_writes_json_the_console_can_import(
        self, tmp_path, capsys
    ) -> None:
        target = tmp_path / "out" / "snapshot.json"
        assert main(["snapshot", str(target)]) == 0
        parsed = json.loads(target.read_text(encoding="utf-8"))
        # The console destructures these at module scope; a missing key is a
        # white screen, not a caught error, so assert the shape here.
        for key in (
            "built_at", "benchmark", "coverage", "entities", "fields",
            "pairs", "review", "refresh", "cases", "erasure", "run", "bands",
        ):
            assert key in parsed, key
        assert parsed["entities"], "a snapshot with no entities renders nothing"

    def test_running_in_memory_warns_that_nothing_is_kept(
        self, tmp_path, capsys
    ) -> None:
        batch = tmp_path / "batch.json"
        batch.write_text(json.dumps(BATCH), encoding="utf-8")
        main(["ingest", str(batch), "--source", "crm"])
        assert "nothing is kept" in capsys.readouterr().err

    @pytest.mark.parametrize("name,content", [
        ("rows.jsonl", '{"name":"A B","email":"a@b.com"}\n'
                       '{"name":"C D","email":"c@d.com"}\n'),
        ("rows.csv", "name,email\nA B,a@b.com\nC D,c@d.com\n"),
        ("rows.tsv", "name\temail\nA B\ta@b.com\nC D\tc@d.com\n"),
    ])
    def test_it_reads_the_common_batch_formats(
        self, tmp_path, capsys, name, content
    ) -> None:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        assert main(["ingest", str(path), "--source", "crm"]) == 0
        assert "2 received" in capsys.readouterr().out

    def test_a_json_object_with_a_rows_key_is_accepted(
        self, tmp_path, capsys
    ) -> None:
        path = tmp_path / "wrapped.json"
        path.write_text(json.dumps({"rows": BATCH}), encoding="utf-8")
        assert main(["ingest", str(path), "--source", "crm"]) == 0

    def test_an_unknown_extension_is_refused_rather_than_sniffed(
        self, tmp_path
    ) -> None:
        # A sniffer that guesses wrong on one file in a thousand produces a
        # silent partial load, and a silent partial load in bronze is
        # permanent.
        path = tmp_path / "rows.parquet"
        path.write_text("not really parquet", encoding="utf-8")
        with pytest.raises(SystemExit, match="unsupported format"):
            main(["ingest", str(path), "--source", "crm"])

    def test_a_json_file_holding_the_wrong_shape_is_refused(
        self, tmp_path
    ) -> None:
        path = tmp_path / "rows.json"
        path.write_text('"just a string"', encoding="utf-8")
        with pytest.raises(SystemExit, match="list of rows"):
            main(["ingest", str(path), "--source", "crm"])

    def test_a_stopped_run_exits_non_zero(self, tmp_path, capsys) -> None:
        path = tmp_path / "rows.json"
        path.write_text(json.dumps([{"job_title": "Analyst"}]), encoding="utf-8")
        assert main(["ingest", str(path), "--source", "crm"]) == 1
