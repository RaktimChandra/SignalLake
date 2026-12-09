"""Candidate generation.

Comparing every record to every other is quadratic: ten million contacts is
fifty trillion pairs, which is not a tuning problem, it is an impossible one.
Blocking cuts the comparison set down by only pairing records that agree on
some cheap key.

Two properties decide whether a blocking scheme is any good.

**Recall is a property of the union.** No single key has to be good. A key on
email domain plus surname misses everyone using a personal address; a key on
name tokens plus company domain misses everyone who changed employer. Run both
and the holes do not line up. So keys are deliberately cheap and narrow, and
there are several.

**Block size is the real cost.** A block is compared pairwise inside itself, so
one block of 10,000 records is 50 million comparisons — more than the rest of
the dataset combined. Oversized blocks come from keys that are accidentally
generic: every contact at a company sharing `info@acme.com`, every record whose
surname is missing hashing to the same empty value. Those are not rare edge
cases, they are the normal state of real data, and a blocking implementation
that does not defend against them will appear to work on a sample and fall over
in production.

So this module does three things that a naive one does not: it refuses to emit
a key built from a value that carries no identity, it caps block size and
reports what it dropped, and it names every key so a missed match can be traced
to the key that should have caught it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import jellyfish

from .normalise import (
    Email,
    PersonName,
    normalise_company,
    normalise_domain,
    normalise_email,
    normalise_person,
    normalise_phone,
)

# A block larger than this is almost certainly a generic key rather than a
# genuine cluster of duplicates, and comparing it pairwise costs more than the
# matches inside it are worth. Overridable per run.
DEFAULT_MAX_BLOCK_SIZE = 200


@dataclass(frozen=True)
class ContactRecord:
    """The fields blocking and scoring read, already normalised once.

    Normalising on construction rather than inside every key function means a
    record is parsed once however many strategies look at it, which on a
    multi-key scheme is the difference between one pass and six.
    """

    record_id: str
    source: str = ""
    full_name: str = ""
    email: str = ""
    phone: str = ""
    company_name: str = ""
    company_domain: str = ""
    title: str = ""

    # Derived once, cached on the instance.
    name: PersonName = field(default_factory=PersonName, compare=False)
    email_parts: Email = field(default_factory=Email, compare=False)
    domain: str = field(default="", compare=False)
    company_key: str = field(default="", compare=False)
    phone_e164: str = field(default="", compare=False)

    @classmethod
    def build(cls, record_id: str, **fields: str) -> ContactRecord:
        """Construct with every derived field computed."""
        raw = {k: (v or "") for k, v in fields.items()}
        email_parts = normalise_email(raw.get("email"))

        # The employer domain comes from the explicit field when present, and
        # otherwise from the email — but only when the email is corporate. A
        # gmail.com address says nothing about where someone works, and
        # treating it as an employer domain blocks every Gmail user together.
        domain = normalise_domain(raw.get("company_domain"))
        if not domain and email_parts.carries_employer:
            domain = email_parts.domain

        return cls(
            record_id=record_id,
            source=raw.get("source", ""),
            full_name=raw.get("full_name", ""),
            email=raw.get("email", ""),
            phone=raw.get("phone", ""),
            company_name=raw.get("company_name", ""),
            company_domain=raw.get("company_domain", ""),
            title=raw.get("title", ""),
            name=normalise_person(raw.get("full_name")),
            email_parts=email_parts,
            domain=domain,
            company_key=normalise_company(raw.get("company_name")),
            phone_e164=normalise_phone(raw.get("phone")).e164,
        )


# ---------------------------------------------------------------------------
# Key strategies
# ---------------------------------------------------------------------------

KeyFn = Callable[[ContactRecord], str | None]


def key_email_exact(record: ContactRecord) -> str | None:
    """The whole address — the strongest key there is, when it is personal.

    Role accounts are excluded deliberately. `info@acme.com` appearing on
    forty records does not mean they are one person; blocking on it produces
    exactly the mega-block this module exists to prevent.
    """
    if not record.email_parts.is_personal_identity:
        return None
    return f"email:{record.email_parts.address}"


def key_domain_surname(record: ContactRecord) -> str | None:
    """Employer domain plus family name — the workhorse for corporate contacts."""
    if not record.domain or not record.name.family:
        return None
    return f"dom-sur:{record.domain}|{record.name.family_key}"


def key_company_name_tokens(record: ContactRecord) -> str | None:
    """Company name plus family name, for records with no usable domain."""
    if not record.company_key or not record.name.family:
        return None
    return f"co-sur:{record.company_key}|{record.name.family_key}"


def key_phonetic_surname(record: ContactRecord) -> str | None:
    """Metaphone of the family name plus given initial plus employer domain.

    Catches transliteration and spelling variants — Raman and Rahman,
    Shaikh and Sheikh — that an exact key on the family name misses.
    The domain stays in the key because phonetic codes alone are far too
    coarse: RMN would block together every Raman, Rahman and Romano on earth.
    """
    if not record.name.family or not record.domain:
        return None
    code = jellyfish.metaphone(record.name.family_key)
    if not code:
        return None
    initial = record.name.given_initial or "_"
    return f"phon:{code}|{initial}|{record.domain}"


def key_given_family_formal(record: ContactRecord) -> str | None:
    """Formal given name plus family name, across employers.

    This is the key that catches a person who changed jobs: nothing about the
    employer appears in it. It is also the loosest, which is why the scoring
    stage still has to separate two different Priya Ramans.
    """
    if not record.name.family or not record.name.given:
        return None
    return f"name:{record.name.given_formal}|{record.name.family_key}"


def key_phone(record: ContactRecord) -> str | None:
    """Exact phone number.

    Switchboard numbers are shared by a whole office, so this key generates
    large blocks on purpose and relies on the size cap to contain them.
    """
    if not record.phone_e164:
        return None
    return f"phone:{record.phone_e164}"


# Ordered strongest first — the order is what the report uses when attributing
# a candidate pair to the key that produced it.
DEFAULT_STRATEGIES: tuple[tuple[str, KeyFn], ...] = (
    ("email_exact", key_email_exact),
    ("domain_surname", key_domain_surname),
    ("phonetic_surname", key_phonetic_surname),
    ("company_surname", key_company_name_tokens),
    ("name_across_employers", key_given_family_formal),
    ("phone", key_phone),
)


# ---------------------------------------------------------------------------
# Blocking
# ---------------------------------------------------------------------------

@dataclass
class OversizedBlock:
    """A block too large to compare pairwise, and what it would have cost."""

    strategy: str
    key: str
    size: int

    @property
    def pairs_skipped(self) -> int:
        return self.size * (self.size - 1) // 2

    def as_row(self) -> dict[str, object]:
        return {
            "Strategy": self.strategy,
            "Key": self.key,
            "Records in block": self.size,
            "Pairs skipped": self.pairs_skipped,
        }


@dataclass
class BlockingResult:
    """Candidate pairs, and an account of what was skipped getting them."""

    pairs: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    oversized: list[OversizedBlock] = field(default_factory=list)
    records_seen: int = 0

    @property
    def candidate_count(self) -> int:
        return len(self.pairs)

    @property
    def exhaustive_count(self) -> int:
        """Pairs a brute-force comparison would have made."""
        n = self.records_seen
        return n * (n - 1) // 2

    @property
    def reduction_ratio(self) -> float:
        """Share of the quadratic comparison space avoided.

        The headline number for a blocking scheme. Alone it is misleading —
        emitting nothing scores 1.0 — so it is always read next to recall on a
        labelled sample.
        """
        if self.exhaustive_count == 0:
            return 1.0
        return 1.0 - (self.candidate_count / self.exhaustive_count)

    @property
    def pairs_skipped(self) -> int:
        return sum(b.pairs_skipped for b in self.oversized)

    def strategies_for(self, left: str, right: str) -> set[str]:
        """Which keys produced this pair — the trace for a disputed match."""
        return self.pairs.get(_pair_key(left, right), set())

    def summary(self) -> dict[str, object]:
        return {
            "Records": self.records_seen,
            "Candidate pairs": self.candidate_count,
            "Exhaustive pairs": self.exhaustive_count,
            "Reduction ratio": round(self.reduction_ratio, 6),
            "Oversized blocks": len(self.oversized),
            "Pairs skipped by the size cap": self.pairs_skipped,
        }


def _pair_key(left: str, right: str) -> tuple[str, str]:
    """Order-independent identity for a pair."""
    return (left, right) if left <= right else (right, left)


def build_blocks(
    records: Iterable[ContactRecord],
    strategies: Sequence[tuple[str, KeyFn]] = DEFAULT_STRATEGIES,
) -> dict[str, dict[str, list[str]]]:
    """Group record ids by key, per strategy."""
    blocks: dict[str, dict[str, list[str]]] = {name: {} for name, _ in strategies}
    for record in records:
        for name, key_fn in strategies:
            key = key_fn(record)
            if key is None:
                continue
            blocks[name].setdefault(key, []).append(record.record_id)
    return blocks


def candidate_pairs(
    records: Sequence[ContactRecord],
    strategies: Sequence[tuple[str, KeyFn]] = DEFAULT_STRATEGIES,
    max_block_size: int = DEFAULT_MAX_BLOCK_SIZE,
) -> BlockingResult:
    """Generate candidate pairs, capping blocks that are too large.

    An oversized block is skipped whole rather than sampled. Sampling would
    make the output non-deterministic and the recall unknowable; skipping is
    at least honest, and the skipped block is reported so the key can be
    tightened rather than the loss going unnoticed.
    """
    records = list(records)
    result = BlockingResult(records_seen=len(records))
    blocks = build_blocks(records, strategies)

    for name, _ in strategies:
        for key, ids in blocks[name].items():
            if len(ids) < 2:
                continue
            if len(ids) > max_block_size:
                result.oversized.append(
                    OversizedBlock(strategy=name, key=key, size=len(ids))
                )
                continue
            for left, right in combinations(sorted(set(ids)), 2):
                result.pairs.setdefault(_pair_key(left, right), set()).add(name)

    return result


def iter_pairs(result: BlockingResult) -> Iterator[tuple[str, str, set[str]]]:
    """Walk the candidate pairs in a stable order."""
    for (left, right), strategies in sorted(result.pairs.items()):
        yield left, right, strategies


def block_size_profile(
    records: Sequence[ContactRecord],
    strategies: Sequence[tuple[str, KeyFn]] = DEFAULT_STRATEGIES,
) -> list[dict[str, Any]]:
    """Per-strategy block statistics, largest block first.

    What a tuning session reads: a strategy whose largest block dwarfs its
    median has a generic key hiding in it, and that is the one to fix.
    """
    blocks = build_blocks(records, strategies)
    rows: list[dict[str, Any]] = []
    for name, _ in strategies:
        sizes = sorted((len(ids) for ids in blocks[name].values()), reverse=True)
        comparable = [s for s in sizes if s > 1]
        rows.append(
            {
                "Strategy": name,
                "Blocks": len(sizes),
                "Blocks with a pair": len(comparable),
                "Largest block": sizes[0] if sizes else 0,
                "Median comparable block": (
                    comparable[len(comparable) // 2] if comparable else 0
                ),
                "Pairs generated": sum(s * (s - 1) // 2 for s in comparable),
            }
        )
    return sorted(rows, key=lambda r: -r["Largest block"])
