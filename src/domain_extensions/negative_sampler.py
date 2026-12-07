import random
from typing import Dict, List, Set, Tuple


def sample_negative_edges(
    adj: Dict[str, Set[str]],
    num_samples: int,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Samples non-existent undirected node pairs for link-prediction training."""
    rng = random.Random(seed)
    nodes = sorted(adj.keys())
    if len(nodes) < 2:
        return []
    negatives: Set[Tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(100, num_samples * 20)
    while len(negatives) < num_samples and attempts < max_attempts:
        attempts += 1
        u, v = rng.sample(nodes, 2)
        pair = (min(u, v), max(u, v))
        if v not in adj.get(u, set()):
            negatives.add(pair)
    return sorted(negatives)
