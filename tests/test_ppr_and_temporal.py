from src.domain_extensions.personalized_pagerank import PersonalizedPageRank
from src.domain_extensions.temporal_split import has_temporal_leakage, temporal_edge_split


def test_ppr_converges_and_ranks_closer_nodes_higher():
    adj = {"A": {"B"}, "B": {"A", "C"}, "C": {"B", "D"}, "D": {"C"}}
    scores = PersonalizedPageRank().compute(adj, source="A")
    assert abs(sum(scores.values()) - 1.0) < 1e-4
    assert scores["B"] > scores["C"] > scores["D"]
    assert scores["A"] > scores["C"] > scores["D"]


def test_temporal_split_no_leakage():
    edges = [("u1", "u2", 30.0), ("u2", "u3", 10.0), ("u3", "u4", 20.0), ("u1", "u4", 40.0), ("u2", "u4", 50.0)]
    train, test = temporal_edge_split(edges, train_ratio=0.6)
    assert len(train) == 3 and len(test) == 2
    assert has_temporal_leakage(train, test) is False
