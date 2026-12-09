"""Turning scored pairs into entities.

Pairs become entities through connected components: if A matches B and B
matches C, all three are one person. That transitivity is what makes entity
resolution work at all — it is how three records that each agree with their
neighbour on a different field end up correctly as one entity.

It is also the single most dangerous operation in the pipeline.

Transitivity chains without limit. Every pair above the threshold is an edge,
and components grow along them, so one bad edge silently welds two unrelated
clusters together. Do that a few hundred times and the result is a
**mega-cluster**: one "person" holding several thousand records, usually
joined through something generic — a shared switchboard, a role mailbox, a
placeholder surname. The pathology is not rare. It is what happens by default
on real data, and it is why a resolver that looks right on a ten-thousand-row
sample falls over on ten million.

Two defences, both deliberately biased toward splitting, because a false merge
costs far more than a missed one. A missed merge sells the same company twice;
a false merge puts two customers' data in one record and is sometimes a
notifiable incident.

**Cohesion.** A component is only accepted if its *weakest* internal pair
clears a floor. A chain A–B–C where A and C were never compared, or were
compared and disagreed, fails: being connected is not the same as being
coherent.

**Degree.** A record linked to implausibly many others is treated as a hub —
the placeholder, the switchboard — and its edges are quarantined rather than
allowed to propagate.

When a component fails cohesion it is not discarded. The weakest edge is cut
and the component re-evaluated, repeatedly, until what remains holds together.
That is deterministic, it is explainable to the person who asks why two records
separated, and it degrades toward smaller clusters rather than toward one
enormous one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .scoring import PairScore


class Band(Enum):
    """What the score says to do with a pair."""

    MERGE = "merge"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(frozen=True)
class Thresholds:
    """Where the decision boundaries sit, in bits.

    Expressed in bits rather than as a normalised 0-1 score so the numbers
    keep their meaning: +12 bits is "4096 times more likely to be a match
    than not", which is a statement a steward can reason about. A normalised
    0.87 is not.
    """

    merge_at: float = 12.0
    review_at: float = 4.0

    # The bar a *load-bearing* edge must clear. An edge joining only two
    # records needs to clear merge_at; an edge holding a chain of three or
    # more together is carrying far more weight, and is asked for more.
    #
    # This sits ABOVE merge_at on purpose. Setting it at or below merge_at
    # makes it dead code: every edge in the graph is already a merge-band
    # edge, so the floor can never fire.
    cohesion_floor: float = 16.0

    # A pair inside a cluster that was explicitly scored below this is a
    # contradiction, not a gap. A and C landing in one entity through B,
    # when A and C were compared and rejected, is the error transitivity
    # makes and the main thing this guard exists to catch.
    contradiction_at: float = 0.0

    # A record matching more than this many others is a hub, not a person.
    max_degree: int = 25
    # No real individual appears this many times in one extract.
    max_cluster_size: int = 50

    def __post_init__(self) -> None:
        if self.review_at > self.merge_at:
            raise ValueError("review_at must not exceed merge_at")
        if self.cohesion_floor < self.merge_at:
            raise ValueError(
                "cohesion_floor below merge_at can never fire: every edge in "
                "the graph is already at or above merge_at"
            )
        if self.contradiction_at > self.review_at:
            raise ValueError(
                "contradiction_at above review_at would treat ordinary "
                "review-band pairs as contradictions and split good clusters"
            )
        if self.max_degree < 1 or self.max_cluster_size < 2:
            raise ValueError("max_degree and max_cluster_size must allow a pair")

    def band(self, score: float) -> Band:
        if score >= self.merge_at:
            return Band.MERGE
        if score >= self.review_at:
            return Band.REVIEW
        return Band.REJECT


@dataclass
class Cluster:
    """One resolved entity, and the evidence that holds it together."""

    cluster_id: str
    members: list[str] = field(default_factory=list)
    edges: list[PairScore] = field(default_factory=list)
    split_from: str | None = None
    cut_edges: list[PairScore] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def is_singleton(self) -> bool:
        return self.size == 1

    @property
    def weakest_edge(self) -> PairScore | None:
        return min(self.edges, key=lambda e: e.score) if self.edges else None

    @property
    def cohesion(self) -> float:
        """The score of the weakest internal pair.

        A singleton has no internal pair and cannot be incoherent, so it is
        reported as infinitely cohesive rather than as zero — zero would make
        every unmatched record look like a failed cluster.
        """
        weakest = self.weakest_edge
        return weakest.score if weakest is not None else float("inf")

    @property
    def density(self) -> float:
        """Share of possible internal pairs that were actually scored.

        A low density means the cluster is held together by a chain rather
        than by mutual agreement, which is the shape a mega-cluster takes.
        """
        if self.size < 2:
            return 1.0
        possible = self.size * (self.size - 1) / 2
        return len(self.edges) / possible

    def explain(self) -> list[str]:
        """Why these records are one entity, weakest evidence last."""
        lines = []
        for edge in sorted(self.edges, key=lambda e: -e.score):
            lines.append(
                f"{edge.left_id} ~ {edge.right_id} ({edge.score:+.2f} bits): "
                + "; ".join(edge.explain()[:3])
            )
        return lines

    def as_row(self) -> dict[str, Any]:
        return {
            "Cluster": self.cluster_id,
            "Members": self.size,
            "Record ids": ", ".join(sorted(self.members)),
            "Cohesion": round(self.cohesion, 3) if self.edges else "",
            "Density": round(self.density, 3),
            "Split from": self.split_from or "",
            "Edges cut": len(self.cut_edges),
        }


@dataclass
class ClusterResult:
    """Every entity found, plus what was withheld and why."""

    clusters: list[Cluster] = field(default_factory=list)
    review_pairs: list[PairScore] = field(default_factory=list)
    hub_records: dict[str, int] = field(default_factory=dict)
    splits_performed: int = 0
    oversized_rejected: list[Cluster] = field(default_factory=list)

    @property
    def entity_count(self) -> int:
        return len(self.clusters)

    @property
    def merged_clusters(self) -> list[Cluster]:
        return [c for c in self.clusters if not c.is_singleton]

    @property
    def records_merged(self) -> int:
        return sum(c.size for c in self.merged_clusters)

    def cluster_of(self, record_id: str) -> Cluster | None:
        for cluster in self.clusters:
            if record_id in cluster.members:
                return cluster
        return None

    def summary(self) -> dict[str, Any]:
        sizes = [c.size for c in self.clusters]
        return {
            "Entities": self.entity_count,
            "Clusters with a merge": len(self.merged_clusters),
            "Records merged": self.records_merged,
            "Largest entity": max(sizes) if sizes else 0,
            "Pairs queued for review": len(self.review_pairs),
            "Hub records quarantined": len(self.hub_records),
            "Clusters split for weak cohesion": self.splits_performed,
            "Clusters rejected as oversized": len(self.oversized_rejected),
        }


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def _components(
    nodes: Iterable[str], edges: Sequence[PairScore]
) -> list[tuple[list[str], list[PairScore]]]:
    """Connected components, via union-find.

    Union-find rather than a graph traversal because the edge list is the
    natural input and this is near-linear in it, with no adjacency structure
    to build for components that are mostly singletons.
    """
    parent: dict[str, str] = {n: n for n in nodes}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:          # path compression
            parent[x], x = root, parent[x]
        return root

    for edge in edges:
        if edge.left_id not in parent or edge.right_id not in parent:
            continue
        a, b = find(edge.left_id), find(edge.right_id)
        if a != b:
            parent[a] = b

    grouped: dict[str, list[str]] = {}
    for node in parent:
        grouped.setdefault(find(node), []).append(node)

    edges_by_root: dict[str, list[PairScore]] = {}
    for edge in edges:
        if edge.left_id in parent and edge.right_id in parent:
            edges_by_root.setdefault(find(edge.left_id), []).append(edge)

    return [
        (sorted(members), edges_by_root.get(root, []))
        for root, members in sorted(grouped.items())
    ]


def _find_hubs(edges: Sequence[PairScore], max_degree: int) -> dict[str, int]:
    """Records linked to implausibly many others.

    A real person does not match thirty other records. A placeholder surname,
    a shared switchboard or a catch-all mailbox does, and letting its edges
    propagate is how two unrelated clusters get welded together.
    """
    degree: dict[str, int] = {}
    for edge in edges:
        degree[edge.left_id] = degree.get(edge.left_id, 0) + 1
        degree[edge.right_id] = degree.get(edge.right_id, 0) + 1
    return {node: d for node, d in sorted(degree.items()) if d > max_degree}


def _incoherence(
    members: Sequence[str],
    edges: Sequence[PairScore],
    scored: Mapping[tuple[str, str], float],
    thresholds: Thresholds,
) -> str | None:
    """Why this component does not hold together, or None if it does.

    Two distinct failures, checked in order of how damning they are.

    A **contradiction** is a pair inside the component that was explicitly
    compared and rejected. A and C are in one entity through B, while A and C
    themselves scored below the contradiction bar. That is transitivity
    producing an answer the evidence directly denies, and it is the error the
    guard mainly exists to catch.

    A **weak load-bearing edge** is subtler: no pair contradicts, but the
    component hangs on an edge that only just cleared the merge bar. Joining
    two records on that evidence is a decision the thresholds already
    sanctioned; using it to join two *groups* is a much larger claim on the
    same evidence, so more is asked of it.
    """
    if len(members) < 2:
        return None

    for i, left in enumerate(members):
        for right in members[i + 1:]:
            key = (left, right) if left <= right else (right, left)
            score = scored.get(key)
            if score is not None and score < thresholds.contradiction_at:
                return (
                    f"{left} and {right} are in one entity but scored "
                    f"{score:+.2f}, below the contradiction bar of "
                    f"{thresholds.contradiction_at:+.2f}"
                )

    if len(members) > 2 and edges:
        weakest = min(edges, key=lambda e: e.score)
        if weakest.score < thresholds.cohesion_floor:
            return (
                f"the chain hangs on {weakest.left_id} ~ {weakest.right_id} "
                f"at {weakest.score:+.2f}, below the cohesion floor of "
                f"{thresholds.cohesion_floor:+.2f}"
            )
    return None


def _split_until_cohesive(
    members: Sequence[str],
    edges: Sequence[PairScore],
    scored: Mapping[tuple[str, str], float],
    thresholds: Thresholds,
    origin: str,
    next_index: int,
) -> tuple[list[Cluster], int, int]:
    """Cut the weakest edge until every remaining component holds together.

    Returns the accepted clusters, how many cuts were made, and the next free
    index. Cutting the weakest edge rather than seeking an optimal partition
    is deliberate: optimal correlation clustering is NP-hard, and a greedy cut
    is deterministic and explainable — "these two separated because the only
    thing joining them scored 13.1, below the floor of 16".
    """
    working = list(edges)
    cut: list[PairScore] = []
    splits = 0

    while working:
        failing = [
            (m, e) for m, e in _components(members, working)
            if _incoherence(m, e, scored, thresholds) is not None
        ]
        if not failing:
            break

        weakest = min(
            (x for _, component_edges in failing for x in component_edges),
            key=lambda x: (x.score, x.left_id, x.right_id),
        )
        working = [x for x in working if x is not weakest]
        cut.append(weakest)
        splits += 1

    out: list[Cluster] = []
    for component_members, component_edges in _components(members, working):
        out.append(
            Cluster(
                cluster_id=f"E{next_index:06d}",
                members=component_members,
                edges=component_edges,
                split_from=origin if splits else None,
                cut_edges=list(cut) if splits else [],
            )
        )
        next_index += 1
    return out, splits, next_index


def cluster_pairs(
    record_ids: Iterable[str],
    scores: Sequence[PairScore],
    thresholds: Thresholds | None = None,
) -> ClusterResult:
    """Resolve scored pairs into entities.

    Only pairs in the merge band become edges. Pairs in the review band are
    returned unmerged: a human decides, and until they do the records stay
    separate. That is the product decision, not a limitation — at this scale
    an auto-merge policy will eventually merge two customers' executives.
    """
    thresholds = thresholds or Thresholds()
    nodes = sorted(set(record_ids))
    result = ClusterResult()

    # Every pair that was scored at all, whatever band it fell in. The
    # cohesion check needs the rejected ones: a pair inside a cluster that
    # was compared and rejected is the contradiction worth splitting on, and
    # it is invisible if only merge-band pairs are kept.
    scored_lookup: dict[tuple[str, str], float] = {}
    for score in scores:
        key = (
            (score.left_id, score.right_id)
            if score.left_id <= score.right_id
            else (score.right_id, score.left_id)
        )
        scored_lookup[key] = score.score

    merge_edges: list[PairScore] = []
    for score in scores:
        band = thresholds.band(score.score)
        if band is Band.REVIEW:
            result.review_pairs.append(score)
        elif band is Band.MERGE:
            # Two reasons a merge-band pair still does not become an edge,
            # and both route it to review rather than discarding it.
            #
            # Thin evidence: one agreeing field with everything else blank is
            # an absence of contradiction, not a match, however high it
            # scores on that single feature.
            #
            # A veto: a stated disagreement on a near-deterministic field —
            # see PairScore.vetoes. Review, not rejection, because the
            # residual false-veto case (a legal name against a preferred
            # one) is real and a person can settle it in seconds.
            if score.evidence_is_thin or score.is_vetoed:
                result.review_pairs.append(score)
            else:
                merge_edges.append(score)

    result.hub_records = _find_hubs(merge_edges, thresholds.max_degree)
    if result.hub_records:
        hubs = set(result.hub_records)
        quarantined = [
            e for e in merge_edges if e.left_id in hubs or e.right_id in hubs
        ]
        result.review_pairs.extend(quarantined)
        merge_edges = [
            e for e in merge_edges
            if e.left_id not in hubs and e.right_id not in hubs
        ]

    index = 1
    for members, edges in _components(nodes, merge_edges):
        if len(members) == 1:
            result.clusters.append(Cluster(cluster_id=f"E{index:06d}", members=members))
            index += 1
            continue

        if len(members) > thresholds.max_cluster_size:
            # Too large to be one person however cohesive it looks. Rejected
            # whole and sent to review rather than split, because a cluster
            # this size means the blocking or the weights are wrong, and
            # splitting it would hide that.
            rejected = Cluster(
                cluster_id=f"X{index:06d}", members=members, edges=edges
            )
            result.oversized_rejected.append(rejected)
            result.review_pairs.extend(edges)
            for member in members:
                result.clusters.append(
                    Cluster(cluster_id=f"E{index:06d}", members=[member])
                )
                index += 1
            continue

        accepted, splits, index = _split_until_cohesive(
            members, edges, scored_lookup, thresholds,
            origin=f"E{index:06d}", next_index=index,
        )
        result.clusters.extend(accepted)
        result.splits_performed += splits

    result.clusters.sort(key=lambda c: c.members[0] if c.members else "")
    return result


def cluster_rows(result: ClusterResult) -> list[dict[str, Any]]:
    """The merged entities as rows, largest first."""
    return [
        c.as_row()
        for c in sorted(result.merged_clusters, key=lambda c: (-c.size, c.cluster_id))
    ]


def review_rows(result: ClusterResult) -> list[dict[str, Any]]:
    """The review queue, strongest candidates first.

    Ordered by score because a reviewer working top-down should hit the
    near-certain merges first, where a decision is quick and the backlog
    shortens fastest.
    """
    return [
        s.as_row() for s in sorted(result.review_pairs, key=lambda s: -s.score)
    ]
