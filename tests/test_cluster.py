"""Clustering: transitivity, and the defences against it running away."""

from __future__ import annotations

import pytest

from signallake.core.cluster import (
    Band,
    Cluster,
    Thresholds,
    cluster_pairs,
    cluster_rows,
    review_rows,
)
from signallake.core.scoring import Agreement, FeatureScore, PairScore


#: Real feature names, each from a different evidence group. Invented names
#: ("f0", "f1") used to work here, but PairScore now judges evidence by
#: independent *group* rather than by column — so a fixture built from names
#: the scorer does not recognise scores zero agreeing groups and is held as
#: thin. These tests are about clustering, not about naming, so they use
#: names that mean what the clusterer will read.
_GROUPED_FEATURES = ("email", "phone", "family_name", "employer_domain",
                     "title_seniority")


def pair(left, right, score, comparable=3):
    """A PairScore with a chosen total and a chosen comparable-feature count.

    The whole weight sits on the first feature; the rest are zero-weight
    agreements present only to make the evidence non-thin.
    """
    features = [
        FeatureScore(feature=_GROUPED_FEATURES[index],
                     agreement=Agreement.EXACT,
                     weight=score if index == 0 else 0.0)
        for index in range(comparable)
    ]
    return PairScore(left_id=left, right_id=right, features=features)


def thin_pair(left, right, score):
    """A pair resting on one kind of evidence alone."""
    return PairScore(
        left_id=left, right_id=right,
        features=[FeatureScore(feature="family_name",
                               agreement=Agreement.EXACT, weight=score)],
    )


def members_of(result):
    return sorted(tuple(c.members) for c in result.clusters)


# --- thresholds -------------------------------------------------------------

def test_the_bands_split_at_the_stated_scores():
    t = Thresholds(merge_at=12.0, review_at=4.0)
    assert t.band(20) is Band.MERGE
    assert t.band(12) is Band.MERGE
    assert t.band(8) is Band.REVIEW
    assert t.band(4) is Band.REVIEW
    assert t.band(3.9) is Band.REJECT


def test_review_above_merge_is_refused():
    with pytest.raises(ValueError, match="review_at must not exceed"):
        Thresholds(merge_at=4.0, review_at=12.0)


def test_a_cohesion_floor_below_the_merge_bar_is_refused():
    """It could never fire: every edge is already at or above merge_at."""
    with pytest.raises(ValueError, match="can never fire"):
        Thresholds(merge_at=12.0, cohesion_floor=6.0)


def test_a_contradiction_bar_above_the_review_band_is_refused():
    """It would treat ordinary review-band pairs as contradictions."""
    with pytest.raises(ValueError, match="review-band pairs as contradictions"):
        Thresholds(review_at=4.0, contradiction_at=10.0)


def test_degrees_must_allow_a_pair():
    with pytest.raises(ValueError):
        Thresholds(max_cluster_size=1)


# --- basic clustering -------------------------------------------------------

def test_an_unmatched_record_is_its_own_entity():
    result = cluster_pairs(["a"], [])
    assert members_of(result) == [("a",)]
    assert result.clusters[0].is_singleton


def test_a_strong_pair_becomes_one_entity():
    result = cluster_pairs(["a", "b"], [pair("a", "b", 20)])
    assert members_of(result) == [("a", "b")]


def test_transitivity_joins_a_chain_that_holds_together():
    """The thing that makes resolution work: three records, two strong edges."""
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 20), pair("b", "c", 20)])
    assert members_of(result) == [("a", "b", "c")]


def test_a_rejected_pair_leaves_both_records_alone():
    result = cluster_pairs(["a", "b"], [pair("a", "b", 1.0)])
    assert members_of(result) == [("a",), ("b",)]


def test_every_record_lands_in_exactly_one_entity():
    result = cluster_pairs(["a", "b", "c", "d"], [pair("a", "b", 20)])
    assert sum(c.size for c in result.clusters) == 4
    seen = [m for c in result.clusters for m in c.members]
    assert sorted(seen) == ["a", "b", "c", "d"]


def test_an_edge_naming_an_unknown_record_is_ignored():
    result = cluster_pairs(["a"], [pair("a", "ghost", 20)])
    assert members_of(result) == [("a",)]


def test_clustering_is_deterministic():
    pairs = [pair("a", "b", 20), pair("b", "c", 20), pair("d", "e", 20)]
    first = members_of(cluster_pairs(list("abcde"), pairs))
    second = members_of(cluster_pairs(list("abcde"), pairs))
    assert first == second


# --- the review band --------------------------------------------------------

def test_a_review_pair_is_queued_and_not_merged():
    """A human decides; until they do, the records stay separate."""
    result = cluster_pairs(["a", "b"], [pair("a", "b", 8.0)])
    assert members_of(result) == [("a",), ("b",)]
    assert len(result.review_pairs) == 1


def test_thin_evidence_never_auto_merges_however_high_it_scores():
    """One agreeing field and blanks elsewhere is absence of contradiction."""
    result = cluster_pairs(["a", "b"], [pair("a", "b", 40, comparable=1)])
    assert members_of(result) == [("a",), ("b",)]
    assert len(result.review_pairs) == 1


def test_the_review_queue_is_ordered_strongest_first():
    """A reviewer working top-down clears the near-certain merges fastest."""
    result = cluster_pairs(["a", "b", "c", "d"],
                           [pair("a", "b", 5.0), pair("c", "d", 10.0)])
    rows = review_rows(result)
    assert rows[0]["Score"] > rows[1]["Score"]


# --- cohesion ---------------------------------------------------------------

COHESIVE = Thresholds(merge_at=12.0, cohesion_floor=16.0)


def test_an_explicit_contradiction_splits_the_cluster():
    """A and C reach one entity through B, having been compared and rejected.

    This is transitivity producing an answer the evidence directly denies,
    and it is the main thing the guard exists to catch.
    """
    result = cluster_pairs(
        ["a", "b", "c"],
        [pair("a", "b", 20), pair("b", "c", 20), pair("a", "c", -8.0)],
        COHESIVE,
    )
    assert ("a", "b", "c") not in members_of(result)
    assert result.splits_performed >= 1


def test_a_pair_merely_unscored_is_a_gap_not_a_contradiction():
    """Never compared is not the same as compared and rejected."""
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 20), pair("b", "c", 20)], COHESIVE)
    assert members_of(result) == [("a", "b", "c")]


def test_a_review_band_pair_inside_a_cluster_is_not_a_contradiction():
    """It is weak corroboration, which is the opposite of a denial."""
    result = cluster_pairs(
        ["a", "b", "c"],
        [pair("a", "b", 20), pair("b", "c", 20), pair("a", "c", 6.0)],
        COHESIVE,
    )
    assert members_of(result) == [("a", "b", "c")]


def test_a_chain_hanging_on_a_barely_merging_edge_is_split():
    """Joining two records on that edge was sanctioned; joining two groups
    on the same evidence is a much larger claim."""
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 20), pair("b", "c", 13)], COHESIVE)
    assert members_of(result) == [("a", "b"), ("c",)]
    assert result.splits_performed == 1


def test_a_pair_is_judged_against_merge_at_not_the_cohesion_floor():
    """Nothing is load-bearing in a cluster of two, so the floor does not apply."""
    result = cluster_pairs(["a", "b"], [pair("a", "b", 13)], COHESIVE)
    assert members_of(result) == [("a", "b")]


def test_the_weakest_edge_is_the_one_cut():
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 19), pair("b", "c", 13)], COHESIVE)
    assert ("a", "b") in members_of(result)


def test_a_chain_of_strong_edges_survives():
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 20), pair("b", "c", 18)], COHESIVE)
    assert members_of(result) == [("a", "b", "c")]


def test_a_split_records_what_it_was_split_from():
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 20), pair("b", "c", 13)], COHESIVE)
    split = [c for c in result.clusters if c.split_from]
    assert split and split[0].cut_edges


def test_cohesion_of_a_singleton_is_infinite_not_zero():
    """Zero would make every unmatched record look like a failed cluster."""
    assert Cluster("E1", members=["a"]).cohesion == float("inf")


def test_density_exposes_a_chain():
    """A chain is held by a thread; mutual agreement is dense."""
    chain = cluster_pairs(["a", "b", "c"],
                          [pair("a", "b", 20), pair("b", "c", 20)])
    dense = cluster_pairs(["a", "b", "c"],
                          [pair("a", "b", 20), pair("b", "c", 20),
                           pair("a", "c", 20)])
    assert chain.clusters[0].density < dense.clusters[0].density == 1.0


# --- hubs -------------------------------------------------------------------

def test_a_record_matching_implausibly_many_others_is_quarantined():
    """A placeholder surname or a shared switchboard, not a person."""
    edges = [pair("hub", f"r{i}", 20) for i in range(10)]
    result = cluster_pairs(["hub"] + [f"r{i}" for i in range(10)], edges,
                           Thresholds(max_degree=5))
    assert "hub" in result.hub_records
    assert all(c.is_singleton for c in result.clusters)


def test_quarantined_hub_edges_go_to_review_not_to_nothing():
    edges = [pair("hub", f"r{i}", 20) for i in range(10)]
    result = cluster_pairs(["hub"] + [f"r{i}" for i in range(10)], edges,
                           Thresholds(max_degree=5))
    assert len(result.review_pairs) == 10


def test_a_hub_does_not_weld_two_unrelated_clusters_together():
    """The mega-cluster pathology, in miniature."""
    left = [pair("hub", f"l{i}", 20) for i in range(6)]
    right = [pair("hub", f"r{i}", 20) for i in range(6)]
    nodes = ["hub"] + [f"l{i}" for i in range(6)] + [f"r{i}" for i in range(6)]
    result = cluster_pairs(nodes, left + right, Thresholds(max_degree=5))
    assert result.summary()["Largest entity"] == 1


def test_a_normal_degree_is_left_alone():
    result = cluster_pairs(["a", "b", "c"],
                           [pair("a", "b", 20), pair("b", "c", 20)],
                           Thresholds(max_degree=5))
    assert result.hub_records == {}


# --- oversized clusters -----------------------------------------------------

def test_a_cluster_too_large_to_be_one_person_is_rejected_whole():
    """Splitting it would hide that the blocking or the weights are wrong."""
    nodes = [f"r{i}" for i in range(12)]
    edges = [pair(nodes[i], nodes[i + 1], 20) for i in range(11)]
    result = cluster_pairs(nodes, edges,
                           Thresholds(max_cluster_size=5, max_degree=100))
    assert result.oversized_rejected
    assert all(c.is_singleton for c in result.clusters)


def test_an_oversized_cluster_sends_its_edges_to_review():
    nodes = [f"r{i}" for i in range(12)]
    edges = [pair(nodes[i], nodes[i + 1], 20) for i in range(11)]
    result = cluster_pairs(nodes, edges,
                           Thresholds(max_cluster_size=5, max_degree=100))
    assert len(result.review_pairs) == 11


def test_a_cluster_at_the_size_cap_is_accepted():
    nodes = [f"r{i}" for i in range(5)]
    edges = [pair(nodes[i], nodes[i + 1], 20) for i in range(4)]
    result = cluster_pairs(nodes, edges,
                           Thresholds(max_cluster_size=5, max_degree=100))
    assert result.oversized_rejected == []
    assert result.summary()["Largest entity"] == 5


# --- reporting --------------------------------------------------------------

def test_the_summary_counts_what_was_withheld_as_well_as_what_merged():
    result = cluster_pairs(["a", "b", "c", "d"],
                           [pair("a", "b", 20), pair("c", "d", 8.0)])
    summary = result.summary()
    assert summary["Clusters with a merge"] == 1
    assert summary["Pairs queued for review"] == 1
    assert summary["Records merged"] == 2


def test_cluster_rows_list_the_merges_largest_first():
    result = cluster_pairs(["a", "b", "c", "d", "e"],
                           [pair("a", "b", 20), pair("b", "c", 20),
                            pair("d", "e", 20)])
    rows = cluster_rows(result)
    assert rows[0]["Members"] == 3
    assert len(rows) == 2


def test_singletons_are_not_listed_as_merges():
    result = cluster_pairs(["a", "b"], [])
    assert cluster_rows(result) == []


def test_a_cluster_explains_why_its_members_are_one_entity():
    result = cluster_pairs(["a", "b"], [pair("a", "b", 20)])
    lines = result.clusters[0].explain()
    assert lines and "a ~ b" in lines[0] and "bits" in lines[0]


def test_cluster_of_finds_the_entity_holding_a_record():
    result = cluster_pairs(["a", "b", "c"], [pair("a", "b", 20)])
    assert sorted(result.cluster_of("a").members) == ["a", "b"]
    assert result.cluster_of("missing") is None


def test_cluster_ids_are_unique():
    result = cluster_pairs(list("abcdef"), [pair("a", "b", 20)])
    ids = [c.cluster_id for c in result.clusters]
    assert len(ids) == len(set(ids))
