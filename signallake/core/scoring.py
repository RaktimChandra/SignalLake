"""Pair scoring — Fellegi–Sunter.

A candidate pair gets a score by summing per-feature log-likelihood ratios:

    score = Σ  log2( P(agreement | match) / P(agreement | non-match) )

Each feature contributes a *weight in bits*. Positive means the observation is
more likely among true matches than among random pairs; negative means the
opposite. The sum is a log-odds, so a score of +10 means the pair is 2^10 times
more likely to be a match than a non-match, before priors.

Two properties make this the right choice here rather than a learned
classifier:

**Every score decomposes.** A merge is explained as "surname agreed (+4.2),
employer domain agreed (+5.1), given name differs but is a known diminutive
(+1.3), title disagreed (−1.8)". That sentence survives an audit, a customer
dispute and a regulator. "The model output 0.87" survives none of them.

**The weights are parameters, not training artefacts.** A data steward can tune
them against a labelled sample and see the effect before it ships. With a
gradient-boosted model, the same change is a retrain and a diff nobody can read.

The *m* and *u* probabilities behind each weight have real meanings worth
keeping straight:

- **m** — P(the fields agree | the pair IS the same person). Below 1 because
  real matching records still disagree: typos, nicknames, stale data.
- **u** — P(the fields agree | the pair is NOT the same person). This is
  essentially the chance of coincidental agreement, so it is driven by how
  *discriminating* the field is. Two random people share a surname far more
  often than they share a direct dial, which is why surname is worth a few
  bits and phone is worth a dozen.

Getting *u* wrong is the classic failure. Setting it from how often values
agree in the data, rather than how often they agree *by chance*, inflates the
weight of common values — and then every Smith at a large employer merges.
Frequency adjustment below is the defence.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from rapidfuzz.distance import JaroWinkler

from .blocking import ContactRecord
from .normalise import seniority


class Agreement(Enum):
    """The outcome of comparing one field across a pair.

    `NOT_COMPARABLE` is a distinct, load-bearing state. When one side is blank,
    the fields neither agree nor disagree, and scoring it as a disagreement
    penalises records for being incomplete — which systematically buries
    matches involving sparse sources. It contributes exactly zero.
    """

    EXACT = "exact"
    NEAR = "near"
    DISAGREE = "disagree"
    NOT_COMPARABLE = "not_comparable"


@dataclass(frozen=True)
class FeatureWeight:
    """m and u for one field, and the weights that follow from them."""

    name: str
    m_exact: float
    u_exact: float
    m_near: float = 0.0
    u_near: float = 0.0

    def __post_init__(self) -> None:
        for label, value in (
            ("m_exact", self.m_exact), ("u_exact", self.u_exact),
            ("m_near", self.m_near), ("u_near", self.u_near),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{self.name}.{label} must be a probability, got {value}"
                )
        if self.m_exact <= 0 or self.u_exact <= 0:
            raise ValueError(f"{self.name}: m_exact and u_exact must be above zero")

    @property
    def weight_exact(self) -> float:
        """Bits gained when the fields agree exactly."""
        return math.log2(self.m_exact / self.u_exact)

    @property
    def weight_near(self) -> float:
        """Bits gained on a near match — typo, nickname, abbreviation."""
        if self.m_near <= 0 or self.u_near <= 0:
            return 0.0
        return math.log2(self.m_near / self.u_near)

    @property
    def weight_disagree(self) -> float:
        """Bits lost when the fields are both present and disagree.

        Derived from the complements rather than set independently, so the
        penalty stays consistent with the reward: a field that is strong
        evidence when it agrees is strong evidence when it does not.
        """
        m_disagree = max(1e-6, 1.0 - self.m_exact - self.m_near)
        u_disagree = max(1e-6, 1.0 - self.u_exact - self.u_near)
        return math.log2(m_disagree / u_disagree)

    def weight_for(self, agreement: Agreement) -> float:
        if agreement is Agreement.EXACT:
            return self.weight_exact
        if agreement is Agreement.NEAR:
            return self.weight_near
        if agreement is Agreement.DISAGREE:
            return self.weight_disagree
        return 0.0


# Defaults calibrated for B2B contact data. m values reflect how often real
# matching records still disagree; u values reflect coincidental agreement.
DEFAULT_WEIGHTS: dict[str, FeatureWeight] = {
    # An exact personal email is near-conclusive: two different people
    # essentially never share one. A *near* match is far weaker than it
    # looks, and u_near reflects that: corporate local parts are generated
    # from names by a formula, so two colleagues sharing a surname have
    # near-identical addresses by construction. Among the pairs blocking
    # actually feeds the scorer — which already agree on something — a near
    # match is commonplace rather than rare. Estimating u on the general
    # population instead of the blocked one gave +7.45 bits to
    # "m.lindqvist" against "i.lindqvist", two different people.
    "email": FeatureWeight("email", m_exact=0.72, u_exact=0.00004,
                           m_near=0.14, u_near=0.060),
    # A direct dial is nearly as strong, but switchboards create real
    # coincidental agreement, so u is higher than email's.
    "phone": FeatureWeight("phone", m_exact=0.55, u_exact=0.0004),
    # Family name: strong, but surname distributions are skewed, which is
    # what frequency adjustment below corrects for.
    "family_name": FeatureWeight("family_name", m_exact=0.92, u_exact=0.003,
                                 m_near=0.05, u_near=0.004),
    # Given name near-matches carry real weight: nicknames and initials are
    # the normal case, not an edge case.
    "given_name": FeatureWeight("given_name", m_exact=0.78, u_exact=0.012,
                                m_near=0.17, u_near=0.020),
    # Employer domain: the single most useful company signal.
    "employer_domain": FeatureWeight("employer_domain", m_exact=0.74, u_exact=0.0012),
    # Company name agrees less often than domain among true matches, because
    # one company is written many ways, and more often by chance.
    "company_name": FeatureWeight("company_name", m_exact=0.66, u_exact=0.004,
                                  m_near=0.18, u_near=0.012),
    # Titles change constantly, so a disagreement is weak evidence against.
    # Seniority band is the part that carries signal.
    "title_seniority": FeatureWeight("title_seniority", m_exact=0.61, u_exact=0.19),
    # Generational suffix. Only comparable when both sides carry one, which
    # is rare — and when they differ it is close to conclusive, because a
    # father and son are the one case where two people genuinely share a
    # full name, an employer, a domain and an address. Every other feature
    # agrees for them, so this has to be strong enough to overrule the lot.
    "generation": FeatureWeight("generation", m_exact=0.99, u_exact=0.001),
}

# Surnames are not uniformly distributed. Agreeing on a rare one is far
# stronger evidence than agreeing on a common one, and a flat weight either
# over-credits Smith or under-credits everything else.
DEFAULT_COMMON_SURNAMES: frozenset[str] = frozenset({
    "SMITH", "JOHNSON", "WILLIAMS", "BROWN", "JONES", "GARCIA", "MILLER",
    "DAVIS", "RODRIGUEZ", "MARTINEZ", "HERNANDEZ", "LOPEZ", "GONZALEZ",
    "WILSON", "ANDERSON", "THOMAS", "TAYLOR", "MOORE", "JACKSON", "MARTIN",
    "LEE", "PEREZ", "THOMPSON", "WHITE", "HARRIS", "SANCHEZ", "CLARK",
    "KUMAR", "SINGH", "SHARMA", "PATEL", "DEVI", "KHAN", "SHAH", "GUPTA",
    "WANG", "LI", "ZHANG", "LIU", "CHEN", "YANG", "HUANG", "ZHAO", "WU",
    "KIM", "PARK", "CHOI", "NGUYEN", "TRAN", "SATO", "SUZUKI", "TANAKA",
    "MUELLER", "SCHMIDT", "SCHNEIDER", "FISCHER", "WEBER", "MEYER",
    "SILVA", "SANTOS", "OLIVEIRA", "SOUZA", "ROSSI", "RUSSO", "FERRARI",
})

# How much a common surname is discounted. Agreement on "Smith" is worth
# roughly a third of agreement on a rare name.
COMMON_SURNAME_DISCOUNT = 0.34

NEAR_MATCH_THRESHOLD = 0.88


@dataclass(frozen=True)
class FeatureScore:
    """One feature's contribution, with everything needed to explain it."""

    feature: str
    agreement: Agreement
    weight: float
    left: str = ""
    right: str = ""
    note: str = ""

    def explain(self) -> str:
        """One human-readable line, as it appears in a match explanation."""
        if self.agreement is Agreement.NOT_COMPARABLE:
            return f"{self.feature}: not comparable (missing on one side)"
        verb = {
            Agreement.EXACT: "agreed",
            Agreement.NEAR: "nearly agreed",
            Agreement.DISAGREE: "disagreed",
        }[self.agreement]
        note = f" — {self.note}" if self.note else ""
        return f"{self.feature} {verb} ({self.weight:+.2f} bits){note}"


EVIDENCE_GROUPS: dict[str, frozenset[str]] = {
    # Features that measure the same underlying fact, grouped so that
    # corroboration is counted once per fact rather than once per column.
    # Fellegi-Sunter assumes conditional independence between features, and
    # these groups are where that assumption breaks in contact data.
    "name": frozenset({"given_name", "family_name", "generation"}),
    "email": frozenset({"email"}),
    "phone": frozenset({"phone"}),
    "employer": frozenset({"employer_domain", "company_name"}),
    "title": frozenset({"title_seniority"}),
}


@dataclass
class PairScore:
    """The full, decomposable score for one candidate pair."""

    left_id: str
    right_id: str
    features: list[FeatureScore] = field(default_factory=list)
    vetoes: list[str] = field(default_factory=list)
    """Reasons this pair must not be merged automatically, whatever it scores.

    Why vetoes exist at all, in a module that is otherwise purely
    probabilistic: a handful of comparisons are near-deterministic, and
    expressing near-certainty through an m value means picking a number like
    0.0001 — which is not an estimate of anything, it is a threshold in
    disguise, chosen to make one case land on the right side of a bar.
    Writing the rule down as a rule is more honest and far easier to review.

    This is standard practice in production linkage: a probabilistic score
    plus a small, explicit set of hard constraints. The set is kept small on
    purpose, and a veto routes to **review**, never to rejection — see
    `Thresholds` in cluster.py. A vetoed pair is one a human should look at,
    not one the system is certain about.
    """

    @property
    def is_vetoed(self) -> bool:
        return bool(self.vetoes)

    @property
    def score(self) -> float:
        return round(sum(f.weight for f in self.features), 4)

    @property
    def comparable_features(self) -> int:
        return sum(
            1 for f in self.features if f.agreement is not Agreement.NOT_COMPARABLE
        )

    @property
    def agreeing_groups(self) -> list[str]:
        """Which independent kinds of evidence actually agree.

        Grouped rather than counted feature by feature, because several
        features measure one fact. A full name agreeing is ONE piece of
        evidence — "the name matches" — not two, and counting `given_name`
        and `family_name` separately let an exact name match with nothing
        else comparable look like two independent corroborations.

        That is how "Amara Diallo" against "Amara Diallo" with no email, no
        phone and no shared employer was auto-merged in the seeded set. Two
        people can share a full name; in B2B data the reason email and phone
        exist at all is that names are not enough.
        """
        agreeing = {
            feature.feature for feature in self.features
            if feature.agreement in (Agreement.EXACT, Agreement.NEAR)
        }
        return sorted(
            group for group, members in EVIDENCE_GROUPS.items()
            if agreeing & members
        )

    @property
    def evidence_is_thin(self) -> bool:
        """True when too little independent evidence agrees to trust a merge.

        A pair agreeing on one kind of thing and blank on every other can
        clear a threshold on that alone. That is not a match, it is an
        absence of contradiction, and it is the commonest source of false
        merges in sparse data.
        """
        return len(self.agreeing_groups) < 2

    def explain(self) -> list[str]:
        """Every contribution, strongest evidence first."""
        ordered = sorted(self.features, key=lambda f: -abs(f.weight))
        return [f.explain() for f in ordered]

    def as_row(self) -> dict[str, Any]:
        return {
            "Left": self.left_id,
            "Right": self.right_id,
            "Score": self.score,
            "Comparable features": self.comparable_features,
            "Agreeing evidence": ", ".join(self.agreeing_groups),
            "Why": "; ".join(self.explain()),
        }


# ---------------------------------------------------------------------------
# Field comparison
# ---------------------------------------------------------------------------

def _similar(left: str, right: str) -> float:
    """Jaro-Winkler, which favours agreement at the start of a string.

    Right for names: typos and truncations cluster at the end, and a shared
    prefix is stronger evidence than a shared suffix.
    """
    if not left or not right:
        return 0.0
    return JaroWinkler.normalized_similarity(left, right)


def _compare_exact(left: str, right: str) -> Agreement:
    if not left or not right:
        return Agreement.NOT_COMPARABLE
    return Agreement.EXACT if left == right else Agreement.DISAGREE


def _compare_fuzzy(
    left: str, right: str, threshold: float = NEAR_MATCH_THRESHOLD
) -> Agreement:
    if not left or not right:
        return Agreement.NOT_COMPARABLE
    if left == right:
        return Agreement.EXACT
    return Agreement.NEAR if _similar(left, right) >= threshold else Agreement.DISAGREE


def compare_given_names(left: Any, right: Any) -> tuple[Agreement, str]:
    """Compare given names, allowing for nicknames and bare initials.

    Three real cases an exact comparison gets wrong: Bob/Robert is the same
    person, P./Priya is the same person, and Jon/Jan is probably not.
    """
    lg, rg = left.given, right.given
    if not lg or not rg:
        return Agreement.NOT_COMPARABLE, ""
    if lg == rg:
        return Agreement.EXACT, ""

    if left.given_formal == right.given_formal:
        return Agreement.NEAR, "known diminutive"

    # A single letter is an initial, not a name. It can corroborate but never
    # confirm, so the best it earns is a near match.
    if len(lg) == 1 or len(rg) == 1:
        if lg[0] == rg[0]:
            return Agreement.NEAR, "initial agrees"
        return Agreement.DISAGREE, "initial differs"

    if _similar(lg, rg) >= NEAR_MATCH_THRESHOLD:
        return Agreement.NEAR, "spelling variant"
    return Agreement.DISAGREE, ""


def compare_seniority(left: str, right: str) -> tuple[Agreement, str]:
    """Compare titles by seniority band rather than by wording.

    "VP of Sales" and "Vice President, Global Sales" are the same job written
    twice; comparing the strings disagrees, comparing the band agrees. An
    unrecognised title ranks zero and is treated as not comparable rather than
    as junior, because the absence of a known token is not evidence of
    seniority.
    """
    left_rank, right_rank = seniority(left), seniority(right)
    if left_rank == 0 or right_rank == 0:
        return Agreement.NOT_COMPARABLE, ""
    if left_rank == right_rank:
        return Agreement.EXACT, f"both rank {left_rank}"
    if abs(left_rank - right_rank) <= 10:
        return Agreement.NEAR, f"adjacent bands {left_rank} and {right_rank}"
    return Agreement.DISAGREE, f"ranks {left_rank} and {right_rank}"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_pair(
    left: ContactRecord,
    right: ContactRecord,
    weights: dict[str, FeatureWeight] | None = None,
    common_surnames: frozenset[str] = DEFAULT_COMMON_SURNAMES,
) -> PairScore:
    """Score one candidate pair, keeping every contribution."""
    weights = weights or DEFAULT_WEIGHTS
    result = PairScore(left_id=left.record_id, right_id=right.record_id)

    def add(feature: str, agreement: Agreement, lv: str, rv: str,
            note: str = "", scale: float = 1.0) -> None:
        weight = weights[feature].weight_for(agreement) * scale
        result.features.append(
            FeatureScore(feature=feature, agreement=agreement, weight=weight,
                         left=lv, right=rv, note=note)
        )

    # Email — only personal addresses carry identity.
    le, re_ = left.email_parts, right.email_parts
    if le.is_personal_identity and re_.is_personal_identity:
        # Exact on the whole address; fuzzy on the LOCAL PART only. The
        # domain is two thirds of a typical address, so fuzzy-matching the
        # whole string mostly measures whether two people work at the same
        # company — which employer_domain already covers, and which would be
        # the third place in this function where one fact gets counted twice.
        if le.address and le.address == re_.address:
            agreement = Agreement.EXACT
        else:
            agreement = _compare_fuzzy(le.local, re_.local)
            if agreement is Agreement.EXACT:
                # Same mailbox name at two employers: lena.fischer@acme and
                # lena.fischer@globex. Suggestive of a job change, not proof
                # of one, so it is reported as near rather than exact.
                agreement = Agreement.NEAR
        add("email", agreement, le.address, re_.address)
    else:
        add("email", Agreement.NOT_COMPARABLE, le.address, re_.address,
            "role account or missing")

    add("phone", _compare_exact(left.phone_e164, right.phone_e164),
        left.phone_e164, right.phone_e164)

    # Family name, discounted when the surname is common.
    lf, rf = left.name.family_key, right.name.family_key
    family_agreement = _compare_fuzzy(lf, rf)
    is_common = lf in common_surnames and lf == rf
    add("family_name", family_agreement, lf, rf,
        "common surname, discounted" if is_common else "",
        COMMON_SURNAME_DISCOUNT if is_common else 1.0)

    given_agreement, given_note = compare_given_names(left.name, right.name)
    add("given_name", given_agreement, left.name.given, right.name.given, given_note)

    # Employer: ONE signal, consulted through a fallback hierarchy rather
    # than summed across two features.
    #
    # Fellegi-Sunter assumes the features are conditionally independent
    # given match status, and `employer_domain` and `company_name` are not
    # remotely independent — they are the same fact measured two ways. Adding
    # both gave +16.6 bits for agreeing on an employer, which on its own
    # nearly cleared the merge bar: any two colleagues were most of the way
    # to being declared one person before a single piece of personal
    # evidence was considered. That one error was behind five of the planted
    # benchmark failures, and it is the kind of mistake that is invisible in
    # unit tests because each feature is individually correct.
    #
    # The domain is the stronger signal — canonical, unambiguous, hard to
    # write two ways — so it decides whenever both sides have one. The
    # company name is its fallback, consulted only when the domain cannot
    # speak. The skipped feature is still recorded, so the explanation says
    # why it was not counted instead of silently omitting it.
    domain_agreement = _compare_exact(left.domain, right.domain)
    add("employer_domain", domain_agreement, left.domain, right.domain)

    if domain_agreement is Agreement.NOT_COMPARABLE:
        add("company_name", _compare_fuzzy(left.company_key, right.company_key),
            left.company_key, right.company_key)
    else:
        add("company_name", Agreement.NOT_COMPARABLE,
            left.company_key, right.company_key,
            "not consulted — the employer domain already decided this, and "
            "counting both would weigh one fact twice")

    title_agreement, title_note = compare_seniority(left.title, right.title)
    add("title_seniority", title_agreement, left.title, right.title, title_note)

    # Comparable only when both sides state a suffix. An absent suffix is not
    # evidence of being the senior: most sources simply do not record it, so
    # treating "" as a value would make every ordinary record disagree with
    # every "Jr." and penalise a feature that is almost always missing.
    left_suffix, right_suffix = left.name.suffix, right.name.suffix
    if left_suffix and right_suffix:
        add("generation", _compare_exact(left_suffix, right_suffix),
            left_suffix, right_suffix,
            "same generation" if left_suffix == right_suffix
            else "different generations — a father and son share every other field")
    else:
        add("generation", Agreement.NOT_COMPARABLE, left_suffix, right_suffix,
            "not stated on both sides")

    # --- Vetoes -----------------------------------------------------------
    # Both are about the name, because the name is the only field where a
    # stated disagreement is close to decisive. Every other disagreement is
    # routine: people change employer, email, phone and title constantly.

    if left_suffix and right_suffix and left_suffix != right_suffix:
        # Case C in the seeded set. A father and son at one firm agree on
        # given name, surname, employer, domain and address, so no amount of
        # weighting on the remaining features reaches the right answer: the
        # suffix is the only field that distinguishes them, and it has to be
        # allowed to decide.
        result.vetoes.append(
            f"stated generational suffixes differ ({left_suffix} against "
            f"{right_suffix}): the one case where two people genuinely share "
            f"a full name, an employer and an address"
        )

    if given_agreement is Agreement.DISAGREE and left.name.given and right.name.given:
        # Cases B and G. Two colleagues sharing a surname is the commonest
        # false-merge shape in B2B data, and surname plus employer agreement
        # is worth more than a first-name disagreement is worth against it.
        #
        # Diminutives, initials and near-spellings are resolved as NEAR
        # before this point, so reaching DISAGREE means two different names
        # were fully stated. The residual risk is a legal name against a
        # preferred one — Xiaoming filed as Michael — which is exactly why
        # this routes to review instead of rejecting the pair.
        result.vetoes.append(
            f"given names are both stated and differ "
            f"({left.name.given} against {right.name.given})"
        )

    return result


def score_pairs(
    records: dict[str, ContactRecord],
    pairs: Iterable[tuple[str, str]],
    weights: dict[str, FeatureWeight] | None = None,
) -> list[PairScore]:
    """Score every candidate pair, strongest first."""
    scored = [
        score_pair(records[left], records[right], weights)
        for left, right in pairs
        if left in records and right in records
    ]
    return sorted(scored, key=lambda s: (-s.score, s.left_id, s.right_id))


def max_possible_score(weights: dict[str, FeatureWeight] | None = None) -> float:
    """The score of a pair agreeing exactly on everything.

    Used to express thresholds as a share of the attainable maximum, so a
    weight change does not silently move every threshold with it.
    """
    weights = weights or DEFAULT_WEIGHTS
    return round(sum(w.weight_exact for w in weights.values()), 4)


def weight_table(
    weights: dict[str, FeatureWeight] | None = None,
) -> list[dict[str, Any]]:
    """The weights as a table, for the tuning report."""
    weights = weights or DEFAULT_WEIGHTS
    rows = []
    for name in sorted(weights):
        w = weights[name]
        rows.append({
            "Feature": name,
            "m (agree | match)": w.m_exact,
            "u (agree | non-match)": w.u_exact,
            "Bits if exact": round(w.weight_exact, 3),
            "Bits if near": round(w.weight_near, 3),
            "Bits if disagree": round(w.weight_disagree, 3),
        })
    return sorted(rows, key=lambda r: -r["Bits if exact"])
