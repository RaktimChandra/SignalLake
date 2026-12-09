"""Measuring the resolver: pairwise precision, recall and where it went wrong.

"Our matching is accurate" is not a claim a data platform gets to make
without a labelled set and a number. This computes the number.

**Pairwise, not cluster-level.** Two entity sets are compared by the *pairs*
they agree are the same person. Cluster-level accuracy — counting how many
clusters came out exactly right — is a much harsher and much less
informative measure: splitting one correct ten-record entity into two scores
zero, the same as fusing it with an unrelated one, when the first mistake is
mild and the second is serious. Pairwise scoring separates them, which is
why record linkage has used it since Fellegi and Sunter.

**Precision and recall are reported separately and never averaged away.**
They are different business failures and they cost different things:

- A *false merge* (precision loss) sends one person's details under another
  person's name. The customer sees it immediately, and it is the failure
  that loses accounts.
- A *missed merge* (recall loss) leaves two records for one person. The
  customer sees duplicates, which is annoying rather than damaging.

So the thresholds this project holds itself to are deliberately asymmetric:
precision above recall, every time. A single F1 figure hides exactly that
asymmetry, which is why F1 is reported last and only for comparison.

Every error is listed with the seed case that planted it, so a regression
reads as "trap C broke" rather than as a number moving.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from signallake.eval.seed import CASE_DESCRIPTIONS, case_of


def _pairs(groups: Iterable[Sequence[str]]) -> set[tuple[str, str]]:
    """Every within-group pair, ordered so comparison is symmetric."""
    found: set[tuple[str, str]] = set()
    for group in groups:
        for left, right in combinations(sorted(set(group)), 2):
            found.add((left, right))
    return found


def truth_pairs(truth: Mapping[str, str]) -> set[tuple[str, str]]:
    """The pairs that *should* be merged, from the labels."""
    by_person: dict[str, list[str]] = {}
    for key, person in truth.items():
        by_person.setdefault(person, []).append(key)
    return _pairs(by_person.values())


@dataclass(frozen=True)
class Mistake:
    """One wrong pair, with the trap that produced it."""

    left: str
    right: str
    kind: str
    """``false_merge`` or ``missed_merge``."""

    @property
    def case(self) -> str:
        return case_of(self.left)

    def as_row(self) -> dict[str, Any]:
        return {
            "Kind": self.kind,
            "Records": f"{self.left} ~ {self.right}",
            "Case": self.case,
            "What it planted": CASE_DESCRIPTIONS.get(self.case, ""),
        }


@dataclass
class Benchmark:
    """The score, and the evidence behind it."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    mistakes: list[Mistake] = field(default_factory=list)
    entities_found: int = 0
    entities_expected: int = 0
    records_scored: int = 0
    records_quarantined: int = 0

    @property
    def precision(self) -> float:
        """Share of merges we made that were right.

        One when no merges were proposed: a resolver that merges nothing has
        made no mistakes of this kind, and scoring it zero would reward
        reckless merging over caution. Recall is what catches that case, and
        reporting both is the reason neither needs to lie.
        """
        proposed = self.true_positives + self.false_positives
        return self.true_positives / proposed if proposed else 1.0

    @property
    def recall(self) -> float:
        """Share of the merges we should have made that we did."""
        should = self.true_positives + self.false_negatives
        return self.true_positives / should if should else 1.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    @property
    def false_merges(self) -> list[Mistake]:
        return [m for m in self.mistakes if m.kind == "false_merge"]

    @property
    def missed_merges(self) -> list[Mistake]:
        return [m for m in self.mistakes if m.kind == "missed_merge"]

    @property
    def cases_failed(self) -> list[str]:
        return sorted({m.case for m in self.mistakes})

    def as_row(self) -> dict[str, Any]:
        return {
            "Precision": round(self.precision, 4),
            "Recall": round(self.recall, 4),
            "F1": round(self.f1, 4),
            "Correct merges": self.true_positives,
            "False merges": self.false_positives,
            "Missed merges": self.false_negatives,
            "Entities found": self.entities_found,
            "Entities expected": self.entities_expected,
            "Records scored": self.records_scored,
            "Records quarantined": self.records_quarantined,
        }

    def summary(self) -> str:
        lines = [
            f"Precision {self.precision:.3f}  Recall {self.recall:.3f}  "
            f"F1 {self.f1:.3f}",
            f"  {self.true_positives} correct merge(s), "
            f"{self.false_positives} false, {self.false_negatives} missed",
            f"  {self.entities_found} entit"
            f"{'y' if self.entities_found == 1 else 'ies'} published from "
            f"{self.records_scored} scored record(s); "
            f"{self.records_quarantined} quarantined",
        ]
        if self.false_merges:
            lines.append(
                "  FALSE MERGES — one person's details under another's name:"
            )
            for mistake in self.false_merges:
                lines.append(
                    f"    {mistake.left} ~ {mistake.right} "
                    f"(case {mistake.case}: "
                    f"{CASE_DESCRIPTIONS.get(mistake.case, '')})"
                )
        if self.missed_merges:
            lines.append("  missed merges — duplicates left for one person:")
            for mistake in self.missed_merges:
                lines.append(
                    f"    {mistake.left} ~ {mistake.right} "
                    f"(case {mistake.case}: "
                    f"{CASE_DESCRIPTIONS.get(mistake.case, '')})"
                )
        if not self.mistakes:
            lines.append("  every planted case resolved as intended")
        return "\n".join(lines)

    def mistake_rows(self) -> list[dict[str, Any]]:
        return [m.as_row() for m in self.mistakes]


def score(
    found_groups: Iterable[Sequence[str]],
    truth: Mapping[str, str],
    *,
    scored_keys: Iterable[str] | None = None,
) -> Benchmark:
    """Compare found entities against the labels.

    `scored_keys` limits the comparison to records that actually reached the
    matcher. Without it, every quarantined row counts as a missed merge, and
    recall would be penalised for a contract working correctly — the
    quarantine is reported as its own number instead.
    """
    # Materialised once. `found_groups` is typed as an iterable, and the
    # body reads it twice — once for the pairs and once for the count — so a
    # caller passing a generator would have scored its pairs correctly and
    # then reported zero entities found.
    groups = [list(group) for group in found_groups]
    labelled = dict(truth)
    considered = (
        set(scored_keys) if scored_keys is not None else set(labelled)
    )

    expected = {
        pair for pair in truth_pairs(labelled)
        if pair[0] in considered and pair[1] in considered
    }
    actual = {
        pair for pair in _pairs(groups)
        if pair[0] in considered and pair[1] in considered
    }

    correct = expected & actual
    wrong = actual - expected
    missed = expected - actual

    result = Benchmark(
        true_positives=len(correct),
        false_positives=len(wrong),
        false_negatives=len(missed),
        entities_found=len(groups),
        entities_expected=len({
            person for key, person in labelled.items() if key in considered
        }),
        records_scored=len(considered),
        records_quarantined=len(labelled) - len(considered),
    )
    result.mistakes = (
        [Mistake(left, right, "false_merge") for left, right in sorted(wrong)]
        + [Mistake(left, right, "missed_merge") for left, right in sorted(missed)]
    )
    return result


# The bars this project holds itself to. Asymmetric on purpose: a false
# merge sends one person's details under another's name and loses accounts;
# a missed merge leaves a duplicate, which is annoying. They are not the
# same failure and should not share a threshold.
PRECISION_FLOOR = 1.00
RECALL_FLOOR = 0.80


def meets_bar(result: Benchmark) -> tuple[bool, list[str]]:
    """Whether a score clears the project's own thresholds, and what failed."""
    problems: list[str] = []

    # Checked first, and separately from the ratios. With nothing scored,
    # precision and recall are both vacuously 1.000 — so a run that
    # published no entities at all would otherwise report a perfect score
    # and clear every bar. A benchmark that passes on an empty run is worse
    # than no benchmark, because it actively conceals the failure.
    if result.records_scored == 0:
        problems.append(
            "no records reached the matcher, so the score is vacuous: "
            f"{result.records_quarantined} record(s) were quarantined before "
            "resolution"
        )
        return False, problems

    if result.precision < PRECISION_FLOOR:
        problems.append(
            f"precision {result.precision:.3f} is below the floor of "
            f"{PRECISION_FLOOR:.2f}: "
            + ", ".join(
                f"{m.left}~{m.right} (case {m.case})" for m in result.false_merges
            )
        )
    if result.recall < RECALL_FLOOR:
        problems.append(
            f"recall {result.recall:.3f} is below the floor of "
            f"{RECALL_FLOOR:.2f}: "
            + ", ".join(
                f"{m.left}~{m.right} (case {m.case})" for m in result.missed_merges
            )
        )
    return (not problems), problems
