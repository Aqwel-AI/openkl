"""
Columnar Graph Analytics Engine (Phase 25).

Provides:
- Compressed Sparse Row (CSR) and edge list representation directly from tabular DataFrames
- Parallel & vectorized graph algorithms: PageRank, Breadth-First Search (BFS), Connected Components, and Shortest Paths (Dijkstra)
- Ergonomic df.graph accessor and Graph class
"""

import collections
import heapq
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple

from ..core.dataframe import DataFrame
from ..core.series import Series


class Graph:
    """
    Columnar Graph representation built on Compressed Sparse Row (CSR) format.
    """

    def __init__(
        self,
        df: DataFrame,
        src: str = "src",
        dst: str = "dst",
        weight: Optional[str] = None,
        directed: bool = True
    ):
        self.src_col = src
        self.dst_col = dst
        self.weight_col = weight
        self.directed = directed

        src_vals = df[src].to_numpy()
        dst_vals = df[dst].to_numpy()
        weights = df[weight].to_numpy().astype(np.float64) if weight and weight in df.columns else np.ones(len(df), dtype=np.float64)

        # Unique nodes
        unique_nodes = sorted(list(set(src_vals).union(set(dst_vals))))
        self.node_to_idx = {node: i for i, node in enumerate(unique_nodes)}
        self.idx_to_node = np.array(unique_nodes)
        self.num_nodes = len(unique_nodes)
        self.num_edges = len(df)

        # Build adjacency
        adj = collections.defaultdict(list)
        for i in range(len(df)):
            u = self.node_to_idx[src_vals[i]]
            v = self.node_to_idx[dst_vals[i]]
            w = float(weights[i])
            adj[u].append((v, w))
            if not directed:
                adj[v].append((u, w))

        # Build CSR arrays
        self.row_offsets = np.zeros(self.num_nodes + 1, dtype=np.uint64)
        col_list = []
        weight_list = []

        for u in range(self.num_nodes):
            edges = adj.get(u, [])
            self.row_offsets[u + 1] = self.row_offsets[u] + len(edges)
            for v, w in edges:
                col_list.append(v)
                weight_list.append(w)

        self.col_indices = np.array(col_list, dtype=np.uint64)
        self.edge_weights = np.array(weight_list, dtype=np.float64)

    def to_csr(self) -> Dict[str, Any]:
        """Return raw CSR arrays and node translation mappings."""
        return {
            "num_nodes": self.num_nodes,
            "num_edges": len(self.col_indices),
            "row_offsets": self.row_offsets,
            "col_indices": self.col_indices,
            "weights": self.edge_weights,
            "nodes": self.idx_to_node
        }

    def pagerank(self, damping: float = 0.85, max_iter: int = 50, tol: float = 1e-5) -> DataFrame:
        """
        High-Performance Vectorized PageRank.
        Returns DataFrame with 'node_id' and 'pagerank'.
        """
        V = self.num_nodes
        if V == 0:
            return DataFrame({"node_id": [], "pagerank": []})

        pr = np.full(V, 1.0 / V, dtype=np.float64)
        base = (1.0 - damping) / V

        # Precompute out-degrees
        out_degrees = np.diff(self.row_offsets)

        for _ in range(max_iter):
            next_pr = np.full(V, base, dtype=np.float64)
            dangling_sum = 0.0

            for u in range(V):
                deg = out_degrees[u]
                if deg == 0:
                    dangling_sum += pr[u]
                else:
                    contrib = damping * pr[u] / deg
                    start = self.row_offsets[u]
                    end = self.row_offsets[u + 1]
                    for e in range(start, end):
                        v = self.col_indices[e]
                        next_pr[v] += contrib

            dangling_contrib = (damping * dangling_sum) / V
            next_pr += dangling_contrib

            diff = np.sum(np.abs(next_pr - pr))
            pr = next_pr
            if diff < tol:
                break

        return DataFrame({
            "node_id": self.idx_to_node,
            "pagerank": pr
        })

    def bfs(self, source_node: Any) -> DataFrame:
        """
        Breadth-First Search (BFS) shortest hop count from source_node.
        Returns DataFrame with 'node_id' and 'distance'.
        """
        if source_node not in self.node_to_idx:
            raise ValueError(f"Source node {source_node} not in graph")

        src_idx = self.node_to_idx[source_node]
        V = self.num_nodes
        distances = np.full(V, -1, dtype=np.int64)
        distances[src_idx] = 0

        queue = collections.deque([src_idx])
        while queue:
            u = queue.popleft()
            d = distances[u]
            start = self.row_offsets[u]
            end = self.row_offsets[u + 1]
            for e in range(start, end):
                v = self.col_indices[e]
                if distances[v] == -1:
                    distances[v] = d + 1
                    queue.append(v)

        return DataFrame({
            "node_id": self.idx_to_node,
            "distance": distances
        })

    def connected_components(self) -> DataFrame:
        """
        Find weakly connected components using Disjoint Set Union (Union-Find).
        Returns DataFrame with 'node_id' and 'component_id'.
        """
        V = self.num_nodes
        parent = np.arange(V, dtype=np.int64)

        def find(i):
            path = []
            while parent[i] != i:
                path.append(i)
                i = parent[i]
            for node in path:
                parent[node] = i
            return i

        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j

        for u in range(V):
            start = self.row_offsets[u]
            end = self.row_offsets[u + 1]
            for e in range(start, end):
                v = self.col_indices[e]
                union(u, v)

        component_roots = np.array([find(u) for u in range(V)])
        component_ids = self.idx_to_node[component_roots]

        return DataFrame({
            "node_id": self.idx_to_node,
            "component_id": component_ids
        })

    def shortest_path(self, source_node: Any, target_node: Any) -> Tuple[float, List[Any]]:
        """
        Dijkstra Shortest Path on weighted CSR graph.
        Returns (distance, path_nodes_list).
        """
        if source_node not in self.node_to_idx or target_node not in self.node_to_idx:
            return float("inf"), []

        src_idx = self.node_to_idx[source_node]
        tgt_idx = self.node_to_idx[target_node]

        if src_idx == tgt_idx:
            return 0.0, [source_node]

        V = self.num_nodes
        dist = np.full(V, np.inf, dtype=np.float64)
        prev = np.full(V, -1, dtype=np.int64)

        dist[src_idx] = 0.0
        pq = [(0.0, src_idx)]

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u == tgt_idx:
                break

            start = self.row_offsets[u]
            end = self.row_offsets[u + 1]
            for e in range(start, end):
                v = self.col_indices[e]
                w = self.edge_weights[e]
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    prev[v] = u
                    heapq.heappush(pq, (dist[v], v))

        if np.isinf(dist[tgt_idx]):
            return float("inf"), []

        # Reconstruct path
        path = []
        curr = tgt_idx
        while curr != -1:
            path.append(self.idx_to_node[curr])
            curr = prev[curr]
        path.reverse()
        return float(dist[tgt_idx]), path


class GraphAccessor:
    """Graph analytics accessor for edge DataFrames."""

    def __init__(self, df: DataFrame):
        self._df = df

    def _get_graph(self, src: str, dst: str, weight: Optional[str] = None, directed: bool = True) -> Graph:
        return Graph(self._df, src=src, dst=dst, weight=weight, directed=directed)

    def pagerank(self, src: str = "src", dst: str = "dst", damping: float = 0.85, max_iter: int = 50) -> DataFrame:
        return self._get_graph(src, dst).pagerank(damping=damping, max_iter=max_iter)

    def bfs(self, source_node: Any, src: str = "src", dst: str = "dst") -> DataFrame:
        return self._get_graph(src, dst).bfs(source_node)

    def connected_components(self, src: str = "src", dst: str = "dst") -> DataFrame:
        return self._get_graph(src, dst).connected_components()

    def shortest_path(
        self,
        source_node: Any,
        target_node: Any,
        src: str = "src",
        dst: str = "dst",
        weight: Optional[str] = None
    ) -> Tuple[float, List[Any]]:
        return self._get_graph(src, dst, weight=weight).shortest_path(source_node, target_node)

    def to_csr(self, src: str = "src", dst: str = "dst", weight: Optional[str] = None) -> Dict[str, Any]:
        return self._get_graph(src, dst, weight=weight).to_csr()
