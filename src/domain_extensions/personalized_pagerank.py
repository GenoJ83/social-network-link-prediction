from typing import Dict, Set


class PersonalizedPageRank:
    """Power-iteration Personalized PageRank (PPR) proximity estimator."""

    def __init__(self, damping: float = 0.85, max_iter: int = 50, tol: float = 1e-6) -> None:
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol

    def compute(self, adj: Dict[str, Set[str]], source: str) -> Dict[str, float]:
        nodes = sorted(set(adj.keys()) | {v for nbrs in adj.values() for v in nbrs})
        if source not in nodes:
            raise KeyError(f"Unknown source node: {source}")
        ranks = {n: (1.0 if n == source else 0.0) for n in nodes}
        for _ in range(self.max_iter):
            new_ranks = {n: ((1.0 - self.damping) if n == source else 0.0) for n in nodes}
            dangling = 0.0
            for u in nodes:
                nbrs = adj.get(u, set())
                if not nbrs:
                    dangling += ranks[u]
                else:
                    share = self.damping * ranks[u] / len(nbrs)
                    for v in nbrs:
                        new_ranks[v] += share
            new_ranks[source] += self.damping * dangling
            diff = sum(abs(new_ranks[n] - ranks[n]) for n in nodes)
            ranks = new_ranks
            if diff < self.tol:
                break
        return {n: round(r, 6) for n, r in ranks.items()}
