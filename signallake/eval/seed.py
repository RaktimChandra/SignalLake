"""A small, dense, labelled dataset — every row planted for a reason.

Sixty-odd records instead of six million, because the point is not scale.
Scale tests throughput; this tests *judgement*. Each group below is a case
where a plausible matcher gets the wrong answer, and the comment says which
guard is supposed to catch it. A dataset of a million clean rows would score
beautifully and prove nothing, because the only hard records in real B2B
data are these shapes.

Ground truth is declared alongside the rows, so precision and recall are
measured rather than asserted. "Our matcher is accurate" is not a claim a
data platform gets to make without a labelled set and a number.

The traps, in order:

  A. Same person, name regression          — must merge, name must not regress
  B. Same surname, same employer, different people — must NOT merge
  C. Father and son, same name, same firm  — must NOT merge
  D. Job change across employers           — must merge, employer follows recency
  E. Shared role mailbox                   — must NOT merge on the mailbox
  F. Shared free-provider domain           — must NOT merge on the domain
  G. VP against President                  — must NOT conflate seniority
  H. Switchboard number shared widely      — hub guard must refuse it
  I. Contradictory chain A–B–C             — contradiction guard must split
  J. Stale record                          — must reach the refresh queue
  K. Contested title                       — must reach the review queue
  L. Bridge record for the erasure demo    — removing it must split the entity
  M. Rebrand against a typo                — consensus must prefer the many
  N. Unidentifiable rows                   — must be quarantined, not merged

Every record carries a `case` letter so a failure can be read back to the
trap it broke, rather than to a row id nobody recognises.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

SOURCES = ("sec_filing", "careers_page", "newsroom", "crm", "web_crawl",
           "signature_parse", "pattern_guess")


@dataclass(frozen=True)
class SeedRecord:
    """One planted row, with the case it exercises."""

    key: str
    """A readable handle, used as the ground-truth identity when records
       belong together. Not fed to the matcher."""
    case: str
    person: str
    """Which real person this row is about. Rows sharing a person must merge;
       rows differing must not. This is the ground truth."""
    fields: dict[str, Any] = field(default_factory=dict)

    def as_source_row(self) -> dict[str, Any]:
        """The row as a source would hand it over — no labels attached.

        The case and person labels are deliberately not included. A matcher
        that can see the answer is not being tested.
        """
        return dict(self.fields)


def _r(
    key: str, case: str, person: str, **fields: Any
) -> SeedRecord:
    return SeedRecord(key=key, case=case, person=person, fields=fields)


# --------------------------------------------------------------------------
# A. The same person, seen twice, the second time worse
# --------------------------------------------------------------------------

CASE_A = [
    _r("a1", "A", "priyanka",
       name="Priyanka Raghunathan", email="Priya.Raghunathan@acme.com",
       job_title="VP Finance", company="Acme Corp. Inc.",
       source="sec_filing", observed_at="2024-06-01"),
    # A later, sloppier crawl. Recency would overwrite the full given name
    # with an initial and degrade the record on every refresh.
    _r("a2", "A", "priyanka",
       name="P. Raghunathan", work_email="priya.raghunathan@acme.com",
       position="CFO", employer="Acme Corporation",
       source="web_crawl", observed_at="2026-11-01"),
]

# --------------------------------------------------------------------------
# B. Two different people who share a surname and an employer
# --------------------------------------------------------------------------

CASE_B = [
    _r("b1", "B", "dev_patel",
       name="Dev Patel", email="dev.patel@globex.com",
       job_title="Engineering Manager", company="Globex",
       source="crm", observed_at="2026-09-01"),
    # Same surname, same company, same domain — three agreements, and still
    # a different person. The common-surname discount and the given-name
    # disagreement have to outweigh the rest.
    _r("b2", "B", "meera_patel",
       name="Meera Patel", email="meera.patel@globex.com",
       job_title="Financial Controller", company="Globex",
       source="crm", observed_at="2026-09-01"),
]

# --------------------------------------------------------------------------
# C. Father and son: same full name, same firm
# --------------------------------------------------------------------------

CASE_C = [
    _r("c1", "C", "eli_senior",
       name="Eli Okonkwo Sr.", email="eokonkwo@northwind.co.uk",
       job_title="Chairman", company="Northwind Trading Ltd",
       source="sec_filing", observed_at="2026-03-01"),
    # The hardest honest case in the set. Every identifying field agrees
    # except the generational suffix and the seniority.
    _r("c2", "C", "eli_junior",
       name="Eli Okonkwo Jr.", email="eli.okonkwo@northwind.co.uk",
       job_title="Analyst", company="Northwind Trading Ltd",
       source="careers_page", observed_at="2026-04-01"),
]

# --------------------------------------------------------------------------
# D. A job change: the same person at two employers
# --------------------------------------------------------------------------

CASE_D = [
    _r("d1", "D", "lena",
       name="Lena Fischer", email="lena.fischer@acme.com",
       job_title="Head of Data", company="Acme Corporation",
       phone="+1 415 555 0144",
       source="crm", observed_at="2025-02-01"),
    # New employer, new work email, same direct line. The phone is the only
    # thing carrying identity across the move.
    _r("d2", "D", "lena",
       name="Lena Fischer", email="l.fischer@globex.com",
       job_title="VP Data Platform", company="Globex",
       phone="+1 (415) 555-0144",
       source="newsroom", observed_at="2026-10-15"),
]

# --------------------------------------------------------------------------
# E. A shared role mailbox
# --------------------------------------------------------------------------

CASE_E = [
    _r("e1", "E", "role_tomas",
       name="Tomas Nowak", email="sales@brightfold.io",
       job_title="Account Executive", company="Brightfold",
       source="web_crawl", observed_at="2026-08-01"),
    # Identical mailbox, different person. An exact-email rule merges these
    # two instantly, which is why role accounts are detected rather than
    # treated as identifiers.
    _r("e2", "E", "role_ayesha",
       name="Ayesha Siddiqui", email="sales@brightfold.io",
       job_title="Sales Director", company="Brightfold",
       source="web_crawl", observed_at="2026-08-01"),
]

# --------------------------------------------------------------------------
# F. Two strangers on the same free provider
# --------------------------------------------------------------------------

CASE_F = [
    _r("f1", "F", "gmail_one",
       name="Harold Byrne", email="hbyrne1987@gmail.com",
       job_title="Consultant", company="Independent",
       source="web_crawl", observed_at="2026-07-01"),
    # gmail.com says nothing about where anybody works. Treating it as an
    # employer domain blocks every Gmail user into one comparison set.
    _r("f2", "F", "gmail_two",
       name="Nadia Haddad", email="nadia.haddad.pro@gmail.com",
       job_title="Consultant", company="Independent",
       source="web_crawl", observed_at="2026-07-01"),
]

# --------------------------------------------------------------------------
# G. A Vice President is not a President
# --------------------------------------------------------------------------

CASE_G = [
    _r("g1", "G", "marcus",
       name="Marcus Lindqvist", email="m.lindqvist@helios-group.com",
       job_title="Vice President, Operations", company="Helios Group",
       source="careers_page", observed_at="2026-05-01"),
    _r("g2", "G", "ingrid",
       name="Ingrid Lindqvist", email="i.lindqvist@helios-group.com",
       job_title="President", company="Helios Group",
       source="sec_filing", observed_at="2026-05-01"),
]

# --------------------------------------------------------------------------
# H. A switchboard number on every record
# --------------------------------------------------------------------------

CASE_H = [
    _r(f"h{index}", "H", f"switchboard_{index}",
       name=name, email=f"{email}@verdant-labs.com",
       job_title=title, company="Verdant Labs",
       phone="+1 212 555 0100",
       source="web_crawl", observed_at="2026-06-01")
    for index, (name, email, title) in enumerate([
        ("Owen Brady", "o.brady", "Technician"),
        ("Rosa Mendes", "r.mendes", "Lab Manager"),
        ("Kofi Mensah", "k.mensah", "Researcher"),
        ("Hana Suzuki", "h.suzuki", "Researcher"),
        ("Pavel Novak", "p.novak", "Technician"),
        ("Greta Olsen", "g.olsen", "Office Manager"),
        ("Yusuf Kaya", "y.kaya", "Researcher"),
        ("Clara Ruiz", "c.ruiz", "Technician"),
    ], start=1)
]
"""Eight colleagues behind one switchboard.

A phone key alone would pair all 28 combinations and union-find would fuse
them into one entity. The hub-degree cap exists for exactly this, and real
data is full of it — main lines, reception numbers, shared fax entries.
"""

# --------------------------------------------------------------------------
# I. A chain whose ends contradict each other
# --------------------------------------------------------------------------

CASE_I = [
    # i1 and i2 are one person: the same exact mailbox, seen twice.
    _r("i1", "I", "elena_castellanos",
       name="Elena Castellanos", email="e.castellanos@summit-foods.com",
       job_title="Plant Manager", company="Summit Foods",
       source="crm", observed_at="2026-04-01"),
    _r("i2", "I", "elena_castellanos",
       name="E. Castellanos", email="e.castellanos@summit-foods.com",
       job_title="Operations Lead", company="Summit Foods",
       phone="+1 503 555 0171",
       source="signature_parse", observed_at="2026-04-01"),
    # A colleague on the same desk phone, with the same surname and employer.
    # Nothing links him to i1 at all — but union-find would pull him into the
    # entity through i2, on a path nobody ever scored. Three agreements and
    # a contradicting first initial is the shape that makes transitivity
    # dangerous in practice.
    _r("i3", "I", "mateo_castellanos",
       name="Mateo Castellanos", email="m.castellanos@summit-foods.com",
       job_title="Operations Lead", company="Summit Foods",
       phone="+1 503 555 0171",
       source="crm", observed_at="2026-04-01"),
]
"""Rewritten after the first benchmark run.

The original version labelled "Jon Alvarez" and "Jonathan Alvarez" at one
company as two different people, and the matcher merged them — correctly.
Two records agreeing on a diminutive, a surname and an employer almost
certainly are one person, so the label was wrong, not the resolver.

Left here as a note rather than quietly corrected, because a benchmark whose
ground truth is adjusted whenever the system disagrees with it measures
nothing. The fix was to build a trap whose answer is not arguable: an exact
shared mailbox joins i1 and i2, and a shared desk phone is the only thing
connecting i3.
"""

# --------------------------------------------------------------------------
# J. A record nobody has looked at since 2019
# --------------------------------------------------------------------------

CASE_J = [
    _r("j1", "J", "stale_person",
       name="Beatriz Carvalho", email="b.carvalho@orchid-health.com",
       job_title="Director of Nursing", company="Orchid Health",
       source="crm", observed_at="2019-02-01"),
]

# --------------------------------------------------------------------------
# K. Two equally credible sources disagreeing about a title
# --------------------------------------------------------------------------

CASE_K = [
    _r("k1", "K", "contested_person",
       name="Theo Vasquez", email="theo.vasquez@lumenworks.com",
       job_title="VP Finance", company="Lumenworks",
       source="crm", observed_at="2026-10-01"),
    # Same source trust, same date, different answer. Picking one silently
    # ships the wrong title with the confidence of a sure one.
    _r("k2", "K", "contested_person",
       name="Theo Vasquez", email="theo.vasquez@lumenworks.com",
       job_title="VP Operations", company="Lumenworks",
       source="crm", observed_at="2026-10-01"),
]

# --------------------------------------------------------------------------
# L. A bridge record, for the erasure demonstration
# --------------------------------------------------------------------------

CASE_L = [
    # One person on three systems, and only the middle row touches both ends.
    _r("l1", "L", "bridge_person",
       name="Amara Diallo", email="amara.diallo@kestrel-bank.com",
       job_title="Risk Analyst", company="Kestrel Bank",
       source="crm", observed_at="2026-09-01"),
    # The bridge. Its own mailbox is distinct from l1's, so it can be erased
    # on its own — which is the point: erasing it must split the entity,
    # because nothing else connects l1 to l3. An erasure that deleted the
    # rows and left the entity merged would assert a person for whom no
    # evidence remains.
    #
    # Each identifier is unique to this row on purpose. The first version of
    # this case gave l1 and l2 the same address, so an erasure by email took
    # both and the split never happened — the demonstration quietly measured
    # nothing.
    _r("l2", "L", "bridge_person",
       name="A. Diallo", email="a.diallo@kestrel-bank.com",
       job_title="Senior Risk Analyst", company="Kestrel Bank",
       phone="+1 646 555 0188",
       source="signature_parse", observed_at="2026-10-01"),
    # Reached only through the shared desk line on l2.
    _r("l3", "L", "bridge_person",
       name="Amara Diallo", phone="+1 646 555 0188",
       job_title="Senior Risk Analyst",
       source="web_crawl", observed_at="2026-10-20"),
]

# --------------------------------------------------------------------------
# M. A rebrand, and a typo that looks like one
# --------------------------------------------------------------------------

CASE_M = [
    _r("m1", "M", "rebrand_person",
       name="Soren Vikander", email="s.vikander@northstar.io",
       job_title="CTO", company="Northstar", company_domain="northstar.io",
       source="sec_filing", observed_at="2026-05-01"),
    _r("m2", "M", "rebrand_person",
       name="Soren Vikander", email="s.vikander@northstar.io",
       job_title="CTO", company="Northstar", company_domain="northstar.io",
       source="careers_page", observed_at="2026-05-15"),
    # One fresher source says something different. Could be a rebrand, could
    # be a typo. Consensus prefers the many; the margin flags it anyway.
    _r("m3", "M", "rebrand_person",
       name="Soren Vikander", email="s.vikander@northstar.io",
       job_title="CTO", company="Northstar",
       company_domain="northstarr.io",
       source="web_crawl", observed_at="2026-11-20"),
]

# --------------------------------------------------------------------------
# N. Rows carrying nothing to identify anyone by
# --------------------------------------------------------------------------

CASE_N = [
    _r("n1", "N", "unidentifiable_1",
       job_title="Analyst", company="Unknown Co",
       source="pattern_guess", observed_at="2026-01-01"),
    _r("n2", "N", "unidentifiable_2",
       name="   ", company="Unknown Co",
       source="pattern_guess", observed_at="2026-01-01"),
]
"""No email, no phone, no usable surname.

These cannot be matched to anything, so silver quarantines them rather than
letting them sit in the lake forever as clusters of one. Keeping them in the
seed set means the quarantine path is exercised on every run instead of only
when a source misbehaves.
"""


ALL_CASES: dict[str, list[SeedRecord]] = {
    "A": CASE_A, "B": CASE_B, "C": CASE_C, "D": CASE_D, "E": CASE_E,
    "F": CASE_F, "G": CASE_G, "H": CASE_H, "I": CASE_I, "J": CASE_J,
    "K": CASE_K, "L": CASE_L, "M": CASE_M, "N": CASE_N,
}

CASE_DESCRIPTIONS: dict[str, str] = {
    "A": "same person, later source reports a worse name",
    "B": "same surname and employer, different people",
    "C": "father and son, same name, same firm",
    "D": "job change across employers, linked by a direct line",
    "E": "two people behind one role mailbox",
    "F": "two strangers on the same free email provider",
    "G": "a Vice President and a President, same surname",
    "H": "eight colleagues behind one switchboard number",
    "I": "a shared desk phone pulling a colleague into another entity",
    "J": "a record nobody has verified since 2019",
    "K": "two equally credible sources disagreeing on a title",
    "L": "a bridge record holding two others together",
    "M": "a rebrand against what may be a typo",
    "N": "rows carrying nothing to identify anyone by",
}


def records() -> list[SeedRecord]:
    """Every seeded record, in case order."""
    return [record for case in ALL_CASES.values() for record in case]


def source_rows() -> list[dict[str, Any]]:
    """The dataset as a source would deliver it, labels stripped."""
    return [record.as_source_row() for record in records()]


def truth() -> dict[str, str]:
    """Record key → the person it is really about.

    The labels. Two keys mapping to one person must end in one entity; two
    keys mapping to different people must not.
    """
    return {record.key: record.person for record in records()}


def expected_entities() -> int:
    """How many distinct people the set contains.

    Counting the unmatchable rows, which are distinct people even though the
    pipeline cannot know it — so this is the number a perfect matcher with
    perfect information would find, not the number this pipeline should
    publish. The gap is the quarantine, and it is meant to be visible.
    """
    return len(set(truth().values()))


def case_of(key: str) -> str:
    for record in records():
        if record.key == key:
            return record.case
    return "?"


def summary_rows() -> list[dict[str, Any]]:
    """The dataset described, for the README and the dashboard."""
    rows = []
    for case, members in ALL_CASES.items():
        people = len({record.person for record in members})
        rows.append({
            "Case": case,
            "What it plants": CASE_DESCRIPTIONS[case],
            "Records": len(members),
            "Real people": people,
            "Must merge": "yes" if people < len(members) else "no",
        })
    return rows
