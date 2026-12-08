import math
from typing import Dict, Set


class LinkHeuristics:
    """Classical topological link-prediction similarity indices on undirected adjacency maps."""

    def __init__(self, adj: Dict[str, Set[str]]) -> None:
        self.adj = {u: set(nbrs) for u, nbrs in adj.items()}

    def common_neighbors(self, u: str, v: str) -> Set[str]:
        return self.adj.get(u, set()) & self.adj.get(v, set())

    def jaccard(self, u: str, v: str) -> float:
        nu = self.adj.get(u, set())
        nv = self.adj.get(v, set())
        union = nu | nv
        return round(len(nu & nv) / len(union), 6) if union else 0.0

    def adamic_adar(self, u: str, v: str) -> float:
        score = 0.0
        for w in self.common_neighbors(u, v):
            deg = len(self.adj.get(w, set()))
            if deg > 1:
                score += 1.0 / math.log(deg)
        return round(score, 6)

    def resource_allocation(self, u: str, v: str) -> float:
        score = sum(1.0 / len(self.adj[w]) for w in self.common_neighbors(u, v) if len(self.adj.get(w, set())) > 0)
        return round(score, 6)

    def preferential_attachment(self, u: str, v: str) -> int:
        return len(self.adj.get(u, set())) * len(self.adj.get(v, set()))
