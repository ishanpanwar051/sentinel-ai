"""Advisory graph-based fraud ring features, centrality, components, and community detection."""

from __future__ import annotations

from typing import Any

import networkx as nx
from networkx.algorithms import community as nx_community

ADVISORY_DISCLAIMER = (
    "Advisory network intelligence only. Connected customers are NOT automatically labeled as "
    "fraudsters; shared devices, IPs, or merchants require human investigation."
)


def _entity_customer_neighbors(g: nx.Graph, entity_node: str) -> list[str]:
    return [n for n in g.neighbors(entity_node) if g.nodes[n].get("entity_type") == "customer"]


def _detect_communities(g: nx.Graph) -> dict[str, int]:
    """Compute lightweight greedy modularity community labels without external deps."""
    if g.number_of_nodes() < 3 or g.number_of_edges() < 2:
        return {n: 0 for n in g.nodes()}
    try:
        comms = nx_community.greedy_modularity_communities(g, weight="weight")
        mapping: dict[str, int] = {}
        for idx, comm in enumerate(comms):
            for node in comm:
                mapping[node] = idx
        return mapping
    except Exception:
        return {n: 0 for n in g.nodes()}


def compute_graph_overview(g: nx.Graph, *, top_k: int = 12) -> dict[str, Any]:
    """Summarize shared devices/IPs/merchants, connected components, and risk communities."""
    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()
    if n_nodes == 0:
        return {
            "status": "EMPTY",
            "node_count": 0,
            "edge_count": 0,
            "transaction_count": 0,
            "component_count": 0,
            "community_count": 0,
            "auto_labeled_fraud": False,
            "disclaimer": ADVISORY_DISCLAIMER,
            "entity_counts": {},
            "shared_devices": [],
            "shared_ips": [],
            "suspicious_clusters": [],
            "graph_preview": {"nodes": [], "edges": []},
        }

    entity_counts: dict[str, int] = {}
    for _, data in g.nodes(data=True):
        et = str(data.get("entity_type", "unknown"))
        entity_counts[et] = entity_counts.get(et, 0) + 1

    centrality = nx.degree_centrality(g)
    comm_map = _detect_communities(g)
    components = list(nx.connected_components(g))

    shared_devices: list[dict[str, Any]] = []
    shared_ips: list[dict[str, Any]] = []
    for node, data in g.nodes(data=True):
        et = data.get("entity_type")
        if et not in ("device", "ip"):
            continue
        linked_customers = _entity_customer_neighbors(g, node)
        if len(linked_customers) >= 2:
            flagged_links = sum(
                1 for c in linked_customers if g.nodes[c].get("flagged_tx_count", 0) > 0
            )
            entry = {
                "entity": data.get("label"),
                "entity_type": et,
                "connected_customer_count": len(linked_customers),
                "connected_customers": sorted(g.nodes[c]["label"] for c in linked_customers)[:15],
                "flagged_customer_count": flagged_links,
                "total_transactions": int(data.get("tx_count", 0)),
                "degree_centrality": round(float(centrality.get(node, 0.0)), 4),
            }
            if et == "device":
                shared_devices.append(entry)
            else:
                shared_ips.append(entry)

    shared_devices.sort(
        key=lambda x: (x["flagged_customer_count"], x["connected_customer_count"]), reverse=True
    )
    shared_ips.sort(
        key=lambda x: (x["flagged_customer_count"], x["connected_customer_count"]), reverse=True
    )

    comm_members: dict[int, list[str]] = {}
    for node, cid in comm_map.items():
        comm_members.setdefault(cid, []).append(node)

    clusters: list[dict[str, Any]] = []
    for cid, members in comm_members.items():
        custs = [m for m in members if g.nodes[m].get("entity_type") == "customer"]
        if len(custs) < 2:
            continue
        flagged_custs = [c for c in custs if g.nodes[c].get("flagged_tx_count", 0) > 0]
        shared_hubs = [
            g.nodes[m]["label"]
            for m in members
            if g.nodes[m].get("entity_type") in ("device", "ip")
            and len(_entity_customer_neighbors(g, m)) >= 2
        ]
        if shared_hubs or flagged_custs:
            clusters.append(
                {
                    "community_id": int(cid),
                    "customer_count": len(custs),
                    "flagged_customer_count": len(flagged_custs),
                    "flagged_ratio": round(len(flagged_custs) / max(len(custs), 1), 4),
                    "shared_hub_count": len(shared_hubs),
                    "sample_shared_hubs": shared_hubs[:6],
                    "customers": sorted(g.nodes[c]["label"] for c in custs)[:12],
                    "recommendation": (
                        "Prioritize manual link-analysis review of shared device/IP clusters."
                        if shared_hubs and flagged_custs
                        else "Monitor cluster activity; no automatic fraud label applied."
                    ),
                }
            )
    clusters.sort(
        key=lambda c: (c["flagged_customer_count"], c["shared_hub_count"], c["customer_count"]),
        reverse=True,
    )

    # Compact bounded subgraph payload for Plotly rendering (max 80 nodes)
    top_nodes = sorted(
        g.nodes(),
        key=lambda n: (g.nodes[n].get("flagged_tx_count", 0), g.degree(n)),
        reverse=True,
    )[:80]
    sub = g.subgraph(top_nodes)
    pos = nx.spring_layout(sub, seed=42, k=0.6, iterations=25) if sub.number_of_nodes() > 1 else {n: (0.0, 0.0) for n in sub.nodes()}
    preview_nodes = [
        {
            "id": n,
            "label": str(sub.nodes[n].get("label", n)),
            "entity_type": str(sub.nodes[n].get("entity_type", "unknown")),
            "tx_count": int(sub.nodes[n].get("tx_count", 0)),
            "flagged_tx_count": int(sub.nodes[n].get("flagged_tx_count", 0)),
            "community_id": int(comm_map.get(n, 0)),
            "x": round(float(pos[n][0]), 4),
            "y": round(float(pos[n][1]), 4),
        }
        for n in sub.nodes()
    ]
    preview_edges = [
        {
            "source": u,
            "target": v,
            "relation": str(d.get("relation", "LINKED")),
            "weight": int(d.get("weight", 1)),
            "flagged_count": int(d.get("flagged_count", 0)),
        }
        for u, v, d in sub.edges(data=True)
    ]

    return {
        "status": "AVAILABLE",
        "node_count": n_nodes,
        "edge_count": n_edges,
        "transaction_count": int(g.graph.get("transaction_count", 0)),
        "component_count": len(components),
        "community_count": len(comm_members),
        "auto_labeled_fraud": False,
        "disclaimer": ADVISORY_DISCLAIMER,
        "entity_counts": entity_counts,
        "shared_devices": shared_devices[:top_k],
        "shared_ips": shared_ips[:top_k],
        "suspicious_clusters": clusters[:top_k],
        "graph_preview": {"nodes": preview_nodes, "edges": preview_edges},
    }


def analyze_customer_entity_network(
    g: nx.Graph,
    customer_id: str,
) -> dict[str, Any]:
    """Compute depth-2 ego network features and advisory indicators for one customer."""
    c_node = f"customer:{customer_id.strip()}"
    if not g.has_node(c_node):
        return {
            "customer_id": customer_id,
            "status": "NOT_IN_GRAPH",
            "auto_labeled_fraud": False,
            "disclaimer": ADVISORY_DISCLAIMER,
            "graph_risk_score": 0,
            "shared_device_customers": [],
            "shared_ip_customers": [],
            "shared_merchant_count": 0,
            "connected_component_size": 0,
            "degree_centrality": 0.0,
            "flagged_neighbor_ratio": 0.0,
            "indicators": [],
            "recommendations": ["Insufficient network history to assess entity relationships."],
            "ego_subgraph": {"nodes": [], "edges": []},
        }

    ego = nx.ego_graph(g, c_node, radius=2)
    comp = nx.node_connected_component(g, c_node)
    centrality = nx.degree_centrality(g).get(c_node, 0.0)

    shared_dev_custs: set[str] = set()
    shared_ip_custs: set[str] = set()
    merchants: set[str] = set()
    for nbr in g.neighbors(c_node):
        nt = g.nodes[nbr].get("entity_type")
        if nt == "device":
            for c2 in _entity_customer_neighbors(g, nbr):
                if c2 != c_node:
                    shared_dev_custs.add(g.nodes[c2]["label"])
        elif nt == "ip":
            for c2 in _entity_customer_neighbors(g, nbr):
                if c2 != c_node:
                    shared_ip_custs.add(g.nodes[c2]["label"])
        elif nt == "merchant":
            merchants.add(g.nodes[nbr]["label"])

    linked_peer_ids = shared_dev_custs | shared_ip_custs
    flagged_peers = [
        pid
        for pid in linked_peer_ids
        if g.has_node(f"customer:{pid}") and g.nodes[f"customer:{pid}"].get("flagged_tx_count", 0) > 0
    ]
    flagged_peer_ratio = len(flagged_peers) / max(len(linked_peer_ids), 1) if linked_peer_ids else 0.0

    indicators: list[str] = []
    recommendations: list[str] = []
    score = 0
    if shared_dev_custs:
        indicators.append(f"Shares device(s) with {len(shared_dev_custs)} other customer account(s).")
        score += min(len(shared_dev_custs) * 18, 40)
        recommendations.append("Verify whether shared device represents a household/corporate device or account takeover.")
    if shared_ip_custs:
        indicators.append(f"Shares IP address(es) with {len(shared_ip_custs)} other customer account(s).")
        score += min(len(shared_ip_custs) * 12, 30)
        recommendations.append("Check VPN/NAT/corporate network usage before attributing risk.")
    if flagged_peers:
        indicators.append(
            f"{len(flagged_peers)} of {len(linked_peer_ids)} linked account(s) have prior flagged transactions."
        )
        score += min(len(flagged_peers) * 15, 30)
        recommendations.append("Escalate linked entity cluster for manual analyst review (no auto-block).")
    if not indicators:
        recommendations.append("No suspicious shared-device or shared-IP links detected in current window.")

    pos = nx.spring_layout(ego, seed=42, k=0.7, iterations=25) if ego.number_of_nodes() > 1 else {n: (0.0, 0.0) for n in ego.nodes()}
    ego_nodes = [
        {
            "id": n,
            "label": str(ego.nodes[n].get("label", n)),
            "entity_type": str(ego.nodes[n].get("entity_type", "unknown")),
            "tx_count": int(ego.nodes[n].get("tx_count", 0)),
            "flagged_tx_count": int(ego.nodes[n].get("flagged_tx_count", 0)),
            "is_target": n == c_node,
            "x": round(float(pos[n][0]), 4),
            "y": round(float(pos[n][1]), 4),
        }
        for n in list(ego.nodes())[:60]
    ]
    ego_id_set = {n["id"] for n in ego_nodes}
    ego_edges = [
        {
            "source": u,
            "target": v,
            "relation": str(d.get("relation", "LINKED")),
            "weight": int(d.get("weight", 1)),
            "flagged_count": int(d.get("flagged_count", 0)),
        }
        for u, v, d in ego.edges(data=True)
        if u in ego_id_set and v in ego_id_set
    ]

    return {
        "customer_id": customer_id,
        "status": "AVAILABLE",
        "auto_labeled_fraud": False,
        "disclaimer": ADVISORY_DISCLAIMER,
        "graph_risk_score": int(min(score, 100)),
        "shared_device_customers": sorted(shared_dev_custs),
        "shared_ip_customers": sorted(shared_ip_custs),
        "flagged_linked_customers": sorted(flagged_peers),
        "shared_merchant_count": len(merchants),
        "connected_component_size": len(comp),
        "degree_centrality": round(float(centrality), 4),
        "flagged_neighbor_ratio": round(float(flagged_peer_ratio), 4),
        "indicators": indicators,
        "recommendations": recommendations,
        "ego_subgraph": {"nodes": ego_nodes, "edges": ego_edges},
    }
