from src.domain_extensions.graph_heuristics import LinkHeuristics


def test_link_heuristics_indices():
    adj = {
        "A": {"B", "C"},
        "B": {"A", "C", "D"},
        "C": {"A", "B", "D"},
        "D": {"B", "C"},
    }
    lh = LinkHeuristics(adj)
    assert lh.jaccard("A", "D") == 1.0
    assert lh.adamic_adar("A", "D") > 0.0
    assert lh.resource_allocation("A", "D") > 0.0
    assert lh.preferential_attachment("A", "D") == 4
