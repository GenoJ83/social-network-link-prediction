from typing import List, Sequence, Tuple


def temporal_edge_split(
    edges: Sequence[Tuple[str, str, float]],
    train_ratio: float = 0.8,
) -> Tuple[List[Tuple[str, str, float]], List[Tuple[str, str, float]]]:
    """Chronologically splits timestamped edges to prevent future-to-past temporal leakage."""
    ordered = sorted(edges, key=lambda e: e[2])
    cut = int(len(ordered) * train_ratio)
    return ordered[:cut], ordered[cut:]


def has_temporal_leakage(
    train_edges: Sequence[Tuple[str, str, float]],
    test_edges: Sequence[Tuple[str, str, float]],
) -> bool:
    if not train_edges or not test_edges:
        return False
    return max(e[2] for e in train_edges) > min(e[2] for e in test_edges)
