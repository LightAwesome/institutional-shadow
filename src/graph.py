# src/graph.py
"""
Knowledge Graph Builder for Institutional Shadow — Enhanced.

Features:
  - Document nodes (colored by source type)
  - People nodes (gold diamonds) as first-class entities
  - Edge weighting by shared entity count
  - Relationship risk detection (single-point-of-failure)
  - Stats overlay panel (most connected, at-risk, isolated)
  - Obsidian-like dark theme with glow effects
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from langchain_openai import OpenAIEmbeddings

from src.config import EMBED_MODEL, OPENAI_API_KEY
from src.vectorstore import get_vectorstore

# ---------------------------------------------------------------------------
# Known entities to detect (case-insensitive)
# ---------------------------------------------------------------------------
KNOWN_PEOPLE = [
    "sarah chen", "james okafor", "marcus webb", "maya sandhu",
    "priya sharma", "michael torres", "anika patel", "david kim",
]

KNOWN_EVENTS = [
    "heatwave", "covid", "contactless", "funding crisis",
    "volunteer drive", "emergency protocol", "grant",
    "colour-coded bin", "color-coded bin", "ice pack",
    "thursday slot", "thursday 2-4pm", "thursday afternoon",
    "freezer 2", "surrey food bank", "collingwood",
]


def _find_entities(text: str) -> dict[str, list[str]]:
    lower = text.lower()
    people = [p for p in KNOWN_PEOPLE if p in lower]
    events = [e for e in KNOWN_EVENTS if e in lower]
    return {"people": people, "events": events}


# ---------------------------------------------------------------------------
# Source type → color
# ---------------------------------------------------------------------------
SOURCE_COLORS = {
    "emails": "#3b82f6",
    "meeting_notes": "#8b5cf6",
    "grants": "#f59e0b",
    "handover_memos": "#ef4444",
    "uploaded": "#6b7280",
    "gdrive": "#22c55e",
    "drive": "#22c55e",
    "slack": "#e879f9",
    "email": "#3b82f6",
}

SOURCE_LABELS = {
    "emails": "Email",
    "meeting_notes": "Meeting Notes",
    "grants": "Grant",
    "handover_memos": "Handover Memo",
    "uploaded": "Upload",
    "gdrive": "Google Drive",
    "drive": "Google Drive",
    "slack": "Slack",
    "email": "Email",
}

PERSON_COLOR = "#fbbf24"
PERSON_RISK_COLOR = "#ef4444"


def build_graph_data() -> dict[str, Any]:
    """Build enhanced graph with document nodes, people nodes, and risk analysis."""
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    vs = get_vectorstore(embeddings)

    # Get all chunks
    try:
        if hasattr(vs, "_collection"):
            collection = vs._collection
            data = collection.get(include=["metadatas", "documents"])
            metadatas = data.get("metadatas", [])
            documents = data.get("documents", [])
        else:
            docs = vs.similarity_search("organizational history", k=200)
            metadatas = [d.metadata for d in docs]
            documents = [d.page_content for d in docs]
    except Exception:
        return {"nodes": [], "edges": [], "stats": {}}

    # Group chunks by source document
    doc_map: dict[str, dict] = {}
    doc_texts: dict[str, str] = {}

    for meta, text in zip(metadatas, documents):
        src = meta.get("source", "Unknown")
        if src not in doc_map:
            doc_map[src] = {
                "source": src,
                "doc_type": meta.get("doc_type", "unknown"),
                "doc_date": meta.get("doc_date", "")[:10],
                "chunks": 0,
            }
            doc_texts[src] = ""
        doc_map[src]["chunks"] += 1
        doc_texts[src] += " " + (text or "")

    # Find entities per document
    doc_entities: dict[str, dict] = {}
    for src, text in doc_texts.items():
        doc_entities[src] = _find_entities(text)

    # -----------------------------------------------------------------------
    # Build nodes — documents + people
    # -----------------------------------------------------------------------
    nodes: list[dict] = []
    node_id = 0

    # Document nodes
    doc_id_map: dict[str, int] = {}
    for src, info in doc_map.items():
        dt = info["doc_type"]
        entities = doc_entities.get(src, {"people": [], "events": []})
        doc_id_map[src] = node_id
        nodes.append({
            "id": node_id,
            "label": src.replace(".txt", "").replace(".pdf", "").replace(".docx", "").replace(".csv", ""),
            "source": src,
            "node_type": "document",
            "doc_type": dt,
            "color": SOURCE_COLORS.get(dt, "#6b7280"),
            "type_label": SOURCE_LABELS.get(dt, dt),
            "date": info["doc_date"],
            "chunks": info["chunks"],
            "people": entities["people"],
            "events": entities["events"],
            "size": 7 + len(entities["people"]) + len(entities["events"]),
            "risk": False,
            "risk_reason": "",
        })
        node_id += 1

    # People nodes — each person becomes a node
    person_docs: dict[str, list[str]] = defaultdict(list)
    for src, ents in doc_entities.items():
        for person in ents["people"]:
            if src not in person_docs[person]:
                person_docs[person].append(src)

    person_id_map: dict[str, int] = {}
    person_authors: dict[str, set] = defaultdict(set)

    # Determine who "authored" each document (use doc_type as proxy)
    for person, doc_list in person_docs.items():
        for doc_src in doc_list:
            doc_info = doc_map.get(doc_src, {})
            # Use the document source name as a proxy for author
            person_authors[person].add(doc_src)

    # Detect single-point-of-failure risk
    # A person is at risk if they appear in docs but all those docs
    # share overlapping authorship patterns (simplified: < 3 unique docs)
    for person, doc_list in person_docs.items():
        # Check if all documents mentioning this person come from
        # a narrow set (heuristic: if mentioned by <=2 unique documents,
        # or all docs are from the same doc_type)
        doc_types_for_person = set()
        for doc_src in doc_list:
            dt = doc_map.get(doc_src, {}).get("doc_type", "")
            doc_types_for_person.add(dt)

        is_at_risk = len(doc_list) <= 2 or len(doc_types_for_person) <= 1

        person_id_map[person] = node_id
        display_name = person.title()
        nodes.append({
            "id": node_id,
            "label": display_name,
            "source": person,
            "node_type": "person",
            "doc_type": "person",
            "color": PERSON_RISK_COLOR if is_at_risk else PERSON_COLOR,
            "type_label": "Person (⚠ At Risk)" if is_at_risk else "Person",
            "date": "",
            "chunks": 0,
            "people": [],
            "events": [],
            "size": 10 + len(doc_list) * 2,
            "connected_docs": len(doc_list),
            "doc_sources": [d for d in doc_list],
            "risk": is_at_risk,
            "risk_reason": (
                f"Documented in only {len(doc_list)} source(s)"
                if is_at_risk else ""
            ),
        })
        node_id += 1

    # -----------------------------------------------------------------------
    # Build edges
    # -----------------------------------------------------------------------
    edges: list[dict] = []
    edge_weights: dict[tuple, int] = defaultdict(int)
    edge_reasons: dict[tuple, list] = defaultdict(list)

    # Person ↔ Document edges
    for person, doc_list in person_docs.items():
        pid = person_id_map[person]
        for doc_src in doc_list:
            did = doc_id_map[doc_src]
            key = (min(pid, did), max(pid, did))
            edge_weights[key] += 1
            if person.title() not in edge_reasons[key]:
                edge_reasons[key].append(person.title())

    # Document ↔ Document edges (via shared events)
    event_to_docs: dict[str, list[str]] = defaultdict(list)
    for src, ents in doc_entities.items():
        for event in ents["events"]:
            event_to_docs[event].append(src)

    for event, doc_list in event_to_docs.items():
        for i in range(len(doc_list)):
            for j in range(i + 1, len(doc_list)):
                a = doc_id_map[doc_list[i]]
                b = doc_id_map[doc_list[j]]
                key = (min(a, b), max(a, b))
                edge_weights[key] += 1
                if event not in edge_reasons[key]:
                    edge_reasons[key].append(event)

    for key, weight in edge_weights.items():
        # Determine edge type
        node_a = nodes[key[0]]
        node_b = nodes[key[1]]
        if node_a["node_type"] == "person" or node_b["node_type"] == "person":
            etype = "person"
        else:
            etype = "event"

        edges.append({
            "source": key[0],
            "target": key[1],
            "weight": weight,
            "reasons": edge_reasons[key][:3],
            "type": etype,
        })

    # -----------------------------------------------------------------------
    # Stats
    # -----------------------------------------------------------------------
    # Most connected person
    most_connected_person = ""
    most_connected_count = 0
    at_risk_people: list[str] = []

    for person, doc_list in person_docs.items():
        if len(doc_list) > most_connected_count:
            most_connected_count = len(doc_list)
            most_connected_person = person.title()

    for n in nodes:
        if n["node_type"] == "person" and n["risk"]:
            at_risk_people.append(n["label"])

    # Most isolated document (fewest connections)
    doc_connection_count: dict[int, int] = defaultdict(int)
    for e in edges:
        doc_connection_count[e["source"]] += 1
        doc_connection_count[e["target"]] += 1

    most_isolated = ""
    min_connections = float("inf")
    for n in nodes:
        if n["node_type"] == "document":
            conn = doc_connection_count.get(n["id"], 0)
            if conn < min_connections:
                min_connections = conn
                most_isolated = n["label"]

    # Densest cluster (doc_type with most internal edges)
    type_edge_count: dict[str, int] = defaultdict(int)
    for e in edges:
        src_type = nodes[e["source"]].get("doc_type", "")
        tgt_type = nodes[e["target"]].get("doc_type", "")
        if src_type == tgt_type and src_type != "person":
            type_edge_count[src_type] += 1

    densest_cluster = ""
    densest_count = 0
    for dtype, count in type_edge_count.items():
        if count > densest_count:
            densest_count = count
            densest_cluster = SOURCE_LABELS.get(dtype, dtype)

    stats = {
        "most_connected_person": most_connected_person,
        "most_connected_count": most_connected_count,
        "at_risk_people": at_risk_people,
        "most_isolated_doc": most_isolated,
        "most_isolated_connections": int(min_connections) if min_connections != float("inf") else 0,
        "densest_cluster": densest_cluster,
        "densest_edges": densest_count,
        "total_people": len(person_docs),
        "total_documents": len(doc_map),
        "total_edges": len(edges),
    }

    return {"nodes": nodes, "edges": edges, "stats": stats}


# ---------------------------------------------------------------------------
# D3.js HTML — enhanced Obsidian-like graph
# ---------------------------------------------------------------------------
def render_knowledge_graph_html(graph_data: dict, height: int = 600) -> str:
    nodes_json = json.dumps(graph_data["nodes"])
    edges_json = json.dumps(graph_data["edges"])
    stats = graph_data.get("stats", {})
    stats_json = json.dumps(stats)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    background: #0a0a0f;
    overflow: hidden;
    font-family: 'DM Sans', -apple-system, sans-serif;
  }}
  svg {{ display: block; }}

  /* Tooltip */
  .tooltip {{
    position: absolute;
    background: rgba(18, 18, 26, 0.96);
    border: 1px solid rgba(45, 212, 191, 0.2);
    border-radius: 10px;
    padding: 12px 16px;
    color: #e2e8f0;
    font-size: 12px;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.15s ease;
    backdrop-filter: blur(16px);
    max-width: 280px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
    z-index: 100;
  }}
  .tooltip .tt-title {{
    font-weight: 600;
    font-size: 13px;
    margin-bottom: 4px;
  }}
  .tooltip .tt-meta {{
    color: #94a3b8;
    font-size: 11px;
    margin-bottom: 4px;
  }}
  .tooltip .tt-risk {{
    color: #ef4444;
    font-size: 11px;
    font-weight: 600;
    margin-top: 4px;
  }}
  .tooltip .tt-tags {{
    margin-top: 6px;
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
  }}
  .tt-tag {{
    display: inline-block;
    background: rgba(45, 212, 191, 0.1);
    border: 1px solid rgba(45, 212, 191, 0.15);
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 10px;
    color: #2dd4bf;
  }}
  .tt-tag.person {{
    background: rgba(251, 191, 36, 0.1);
    border-color: rgba(251, 191, 36, 0.2);
    color: #fbbf24;
  }}
  .tt-tag.risk {{
    background: rgba(239, 68, 68, 0.1);
    border-color: rgba(239, 68, 68, 0.2);
    color: #ef4444;
  }}

  /* Stats panel */
  .stats-panel {{
    position: absolute;
    top: 12px;
    right: 12px;
    background: rgba(18, 18, 26, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 14px 18px;
    color: #e2e8f0;
    font-size: 11px;
    backdrop-filter: blur(16px);
    min-width: 200px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    z-index: 50;
  }}
  .stats-panel h3 {{
    font-size: 12px;
    font-weight: 600;
    color: #2dd4bf;
    margin-bottom: 10px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }}
  .stat-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 0;
    border-bottom: 1px solid rgba(255,255,255,0.03);
  }}
  .stat-row:last-child {{ border-bottom: none; }}
  .stat-label {{ color: #94a3b8; }}
  .stat-value {{ font-weight: 600; color: #e2e8f0; }}
  .stat-value.risk {{ color: #ef4444; }}
  .stat-value.gold {{ color: #fbbf24; }}

  /* Legend */
  .legend {{
    position: absolute;
    bottom: 12px;
    left: 12px;
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    z-index: 50;
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 4px;
    font-size: 10px;
    color: #64748b;
  }}
  .legend-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }}
  .legend-diamond {{
    width: 9px;
    height: 9px;
    transform: rotate(45deg);
    border-radius: 1px;
  }}
</style>
</head>
<body>

<div class="tooltip" id="tooltip"></div>

<!-- Stats Panel -->
<div class="stats-panel" id="statsPanel" style="display:none"></div>
<!-- Legend -->
<div class="legend" id="legend"></div>

<svg id="graph"></svg>

<script>
const nodes = {nodes_json};
const edges = {edges_json};
const stats = {stats_json};
const height = {height};
const width = document.documentElement.clientWidth || 800;

// --- Stats Panel ---
const sp = document.getElementById('statsPanel');
let statsHtml = '<h3>Graph Insights</h3>';

if (stats.most_connected_person) {{
  statsHtml += `<div class="stat-row">
    <span class="stat-label">Key Person</span>
    <span class="stat-value gold">${{stats.most_connected_person}}</span>
  </div>
  <div class="stat-row">
    <span class="stat-label">Appears in</span>
    <span class="stat-value">${{stats.most_connected_count}} docs</span>
  </div>`;
}}

if (stats.at_risk_people && stats.at_risk_people.length > 0) {{
  statsHtml += `<div class="stat-row">
    <span class="stat-label">⚠ At Risk</span>
    <span class="stat-value risk">${{stats.at_risk_people.join(', ')}}</span>
  </div>`;
}}

if (stats.most_isolated_doc) {{
  statsHtml += `<div class="stat-row">
    <span class="stat-label">Most Isolated</span>
    <span class="stat-value">${{stats.most_isolated_doc.substring(0, 20)}}...</span>
  </div>`;
}}

statsHtml += `<div class="stat-row">
  <span class="stat-label">People</span>
  <span class="stat-value gold">${{stats.total_people || 0}}</span>
</div>
<div class="stat-row">
  <span class="stat-label">Documents</span>
  <span class="stat-value">${{stats.total_documents || 0}}</span>
</div>
<div class="stat-row">
  <span class="stat-label">Connections</span>
  <span class="stat-value">${{stats.total_edges || 0}}</span>
</div>`;

sp.innerHTML = statsHtml;

// --- Legend ---
const typeColors = {{}};
nodes.forEach(n => {{
  if (n.node_type === 'document') typeColors[n.type_label] = n.color;
}});
const legendEl = document.getElementById('legend');

// Document types
Object.entries(typeColors).forEach(([label, color]) => {{
  const item = document.createElement('div');
  item.className = 'legend-item';
  item.innerHTML = `<span class="legend-dot" style="background:${{color}}"></span>${{label}}`;
  legendEl.appendChild(item);
}});

// Person legend items
const personItem = document.createElement('div');
personItem.className = 'legend-item';
personItem.innerHTML = `<span class="legend-diamond" style="background:#fbbf24"></span>Person`;
legendEl.appendChild(personItem);

const riskItem = document.createElement('div');
riskItem.className = 'legend-item';
riskItem.innerHTML = `<span class="legend-diamond" style="background:#ef4444"></span>At Risk`;
legendEl.appendChild(riskItem);

// --- SVG ---
const svg = d3.select('#graph')
  .attr('width', width)
  .attr('height', height);

const g = svg.append('g');
svg.call(d3.zoom()
  .scaleExtent([0.2, 5])
  .on('zoom', (e) => g.attr('transform', e.transform))
);

// --- Filters ---
const defs = svg.append('defs');

// Glow
const glow = defs.append('filter').attr('id', 'glow');
glow.append('feGaussianBlur').attr('stdDeviation', '3').attr('result', 'blur');
const glowMerge = glow.append('feMerge');
glowMerge.append('feMergeNode').attr('in', 'blur');
glowMerge.append('feMergeNode').attr('in', 'SourceGraphic');

// Risk pulse
const riskGlow = defs.append('filter').attr('id', 'riskGlow');
riskGlow.append('feGaussianBlur').attr('stdDeviation', '5').attr('result', 'blur');
const riskMerge = riskGlow.append('feMerge');
riskMerge.append('feMergeNode').attr('in', 'blur');
riskMerge.append('feMergeNode').attr('in', 'SourceGraphic');

// --- Simulation ---
const simulation = d3.forceSimulation(nodes)
  .force('link', d3.forceLink(edges).id(d => d.id).distance(d => {{
    // Shorter distance for person-doc edges
    return d.type === 'person' ? 70 : 110;
  }}).strength(d => 0.2 + d.weight * 0.05))
  .force('charge', d3.forceManyBody().strength(d => d.node_type === 'person' ? -300 : -180))
  .force('center', d3.forceCenter(width / 2, height / 2))
  .force('collision', d3.forceCollide().radius(d => d.size + 6))
  .alphaDecay(0.018);

// --- Edges ---
const link = g.append('g')
  .selectAll('line')
  .data(edges)
  .join('line')
  .attr('stroke', d => d.type === 'person' ? 'rgba(251,191,36,0.12)' : 'rgba(45,212,191,0.08)')
  .attr('stroke-width', d => 0.5 + d.weight * 0.8);

// --- Nodes ---
const node = g.append('g')
  .selectAll('g')
  .data(nodes)
  .join('g')
  .attr('cursor', 'pointer')
  .call(d3.drag()
    .on('start', (e, d) => {{
      if (!e.active) simulation.alphaTarget(0.3).restart();
      d.fx = d.x; d.fy = d.y;
    }})
    .on('drag', (e, d) => {{ d.fx = e.x; d.fy = e.y; }})
    .on('end', (e, d) => {{
      if (!e.active) simulation.alphaTarget(0);
      d.fx = null; d.fy = null;
    }})
  );

// Document nodes = circles
node.filter(d => d.node_type === 'document')
  .append('circle')
  .attr('r', d => d.size)
  .attr('fill', d => d.color)
  .attr('opacity', 0.85)
  .style('filter', 'url(#glow)');

// Person nodes = diamonds (rotated squares)
node.filter(d => d.node_type === 'person')
  .append('rect')
  .attr('width', d => d.size * 1.4)
  .attr('height', d => d.size * 1.4)
  .attr('x', d => -d.size * 0.7)
  .attr('y', d => -d.size * 0.7)
  .attr('rx', 2)
  .attr('transform', 'rotate(45)')
  .attr('fill', d => d.color)
  .attr('opacity', 0.9)
  .style('filter', d => d.risk ? 'url(#riskGlow)' : 'url(#glow)');

// Risk ring on at-risk people
node.filter(d => d.node_type === 'person' && d.risk)
  .append('rect')
  .attr('width', d => d.size * 1.8)
  .attr('height', d => d.size * 1.8)
  .attr('x', d => -d.size * 0.9)
  .attr('y', d => -d.size * 0.9)
  .attr('rx', 2)
  .attr('transform', 'rotate(45)')
  .attr('fill', 'none')
  .attr('stroke', '#ef4444')
  .attr('stroke-width', 1.5)
  .attr('opacity', 0.6)
  .style('animation', 'pulse 2s ease-in-out infinite');

// --- Labels ---
const label = g.append('g')
  .selectAll('text')
  .data(nodes)
  .join('text')
  .text(d => {{
    if (d.node_type === 'person') return d.label;
    const parts = d.label.split('_');
    if (parts.length > 1) return parts.slice(0, 4).join(' ');
    return d.label.substring(0, 25);
  }})
  .attr('font-size', d => d.node_type === 'person' ? '10px' : '8px')
  .attr('font-weight', d => d.node_type === 'person' ? '600' : '400')
  .attr('fill', d => d.node_type === 'person' ? '#fbbf24' : '#64748b')
  .attr('dx', d => d.size + 5)
  .attr('dy', 3)
  .style('font-family', "'DM Sans', sans-serif")
  .style('pointer-events', 'none');

// --- Tooltip ---
const tooltip = document.getElementById('tooltip');

node.on('mouseover', (e, d) => {{
  const connected = new Set();
  edges.forEach(edge => {{
    const sid = typeof edge.source === 'object' ? edge.source.id : edge.source;
    const tid = typeof edge.target === 'object' ? edge.target.id : edge.target;
    if (sid === d.id) connected.add(tid);
    if (tid === d.id) connected.add(sid);
  }});
  connected.add(d.id);

  node.selectAll('circle, rect').attr('opacity', n => connected.has(n.id) ? 1 : 0.08);
  link.attr('opacity', l => {{
    const sid = typeof l.source === 'object' ? l.source.id : l.source;
    const tid = typeof l.target === 'object' ? l.target.id : l.target;
    return (sid === d.id || tid === d.id) ? 0.7 : 0.02;
  }})
  .attr('stroke-width', l => {{
    const sid = typeof l.source === 'object' ? l.source.id : l.source;
    const tid = typeof l.target === 'object' ? l.target.id : l.target;
    return (sid === d.id || tid === d.id) ? 1 + l.weight * 1.2 : 0.5;
  }});
  label.attr('opacity', n => connected.has(n.id) ? 1 : 0.05);

  // Build tooltip
  let html = '';
  if (d.node_type === 'person') {{
    html = `<div class="tt-title" style="color:${{d.color}}">${{d.label}}</div>`;
    html += `<div class="tt-meta">${{d.type_label}} · Connected to ${{d.connected_docs || 0}} documents</div>`;
    if (d.risk) {{
      html += `<div class="tt-risk">⚠ ${{d.risk_reason}}</div>`;
    }}
    if (d.doc_sources && d.doc_sources.length > 0) {{
      html += '<div class="tt-tags">';
      d.doc_sources.forEach(s => {{ html += `<span class="tt-tag">${{s.substring(0, 30)}}</span>`; }});
      html += '</div>';
    }}
  }} else {{
    html = `<div class="tt-title" style="color:${{d.color}}">${{d.label}}</div>`;
    html += `<div class="tt-meta">${{d.type_label}} · ${{d.date}} · ${{d.chunks}} chunks</div>`;
    let tags = '';
    d.people.forEach(p => {{ tags += `<span class="tt-tag person">${{p}}</span>`; }});
    d.events.forEach(ev => {{ tags += `<span class="tt-tag">${{ev}}</span>`; }});
    if (tags) html += `<div class="tt-tags">${{tags}}</div>`;
  }}

  tooltip.innerHTML = html;
  tooltip.style.opacity = 1;
  tooltip.style.left = (e.pageX + 14) + 'px';
  tooltip.style.top = (e.pageY - 14) + 'px';
}})
.on('mousemove', (e) => {{
  tooltip.style.left = (e.pageX + 14) + 'px';
  tooltip.style.top = (e.pageY - 14) + 'px';
}})
.on('mouseout', () => {{
  node.selectAll('circle, rect').attr('opacity', d => d.node_type === 'person' ? 0.9 : 0.85);
  link.attr('opacity', l => l.type === 'person' ? 0.12 : 0.08)
      .attr('stroke-width', d => 0.5 + d.weight * 0.8);
  label.attr('opacity', 1);
  tooltip.style.opacity = 0;
}});

// --- Tick ---
simulation.on('tick', () => {{
  link
    .attr('x1', d => d.source.x).attr('y1', d => d.source.y)
    .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
  node.attr('transform', d => `translate(${{d.x}},${{d.y}})`);
  label.attr('x', d => d.x).attr('y', d => d.y);
}});

// --- CSS animation for risk pulse ---
const style = document.createElement('style');
style.textContent = `
  @keyframes pulse {{
    0%, 100% {{ opacity: 0.3; }}
    50% {{ opacity: 0.8; }}
  }}
`;
document.head.appendChild(style);
</script>
</body>
</html>
"""
