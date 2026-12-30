"""Cached in-memory NetworkX graph intelligence service (bounded for 8 GB RAM)."""

from __future__ import annotations

import threading
import time
from typing import Any

import networkx as nx

from ml.graph.builder import build_entity_graph
from ml.graph.features import analyze_customer_entity_network, compute_graph_overview


class GraphIntelligenceService:
    """Lightweight TTL-cached wrapper around NetworkX entity graphs."""

    def __init__(self, ttl_seconds: float = 60.0, max_transactions: int = 2000) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_transactions = max_transactions
        self._lock = threading.RLock()
        self._cached_graph: nx.Graph | None = None
        self._cached_overview_by_topk: dict[int, dict[str, Any]] = {}
        self._cached_at: float = 0.0
        self._cached_marker: tuple[int, str] | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._cached_graph = None
            self._cached_overview_by_topk.clear()
            self._cached_at = 0.0
            self._cached_marker = None

    def get_graph(
        self,
        transactions: list[dict[str, Any]],
        *,
        marker: tuple[int, str] | None = None,
    ) -> nx.Graph:
        now = time.monotonic()
        with self._lock:
            if (
                self._cached_graph is not None
                and (now - self._cached_at) < self.ttl_seconds
                and (marker is None or marker == self._cached_marker)
            ):
                return self._cached_graph
            graph = build_entity_graph(transactions, max_transactions=self.max_transactions)
            self._cached_graph = graph
            self._cached_overview_by_topk.clear()
            self._cached_at = now
            self._cached_marker = marker
            return graph

    def overview(
        self,
        transactions: list[dict[str, Any]],
        *,
        top_k: int = 12,
        marker: tuple[int, str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            g = self.get_graph(transactions, marker=marker)
            cached = self._cached_overview_by_topk.get(top_k)
            if cached is not None:
                return cached
            computed = compute_graph_overview(g, top_k=top_k)
            self._cached_overview_by_topk[top_k] = computed
            return computed

    def entity_report(
        self,
        transactions: list[dict[str, Any]],
        customer_id: str,
        *,
        exclude_transaction_id: str | None = None,
    ) -> dict[str, Any]:
        if exclude_transaction_id:
            g = build_entity_graph(
                transactions,
                exclude_transaction_id=exclude_transaction_id,
                max_transactions=self.max_transactions,
            )
        else:
            g = self.get_graph(transactions)
        return analyze_customer_entity_network(g, customer_id)


graph_service = GraphIntelligenceService()
