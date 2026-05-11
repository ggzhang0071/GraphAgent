import json
from datetime import datetime
from html import escape
from pathlib import Path


PALETTE = [
    "#2563eb",
    "#16a34a",
    "#dc2626",
    "#9333ea",
    "#0891b2",
    "#ca8a04",
    "#be185d",
    "#4f46e5",
]


def _as_list(value):
    if value is None:
        return []
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _store_value(store, key, default=None):
    try:
        if key in store:
            return store[key]
    except TypeError:
        pass
    return getattr(store, key, default)


def _node_count(store):
    descriptions = _store_value(store, "description")
    if descriptions is not None:
        return len(descriptions)

    x = _store_value(store, "x")
    if x is not None and hasattr(x, "shape") and len(x.shape) > 0:
        return int(x.shape[0])

    unified_idx = _store_value(store, "unified_idx")
    if unified_idx is not None:
        return len(_as_list(unified_idx))

    return 0


def _parse_node_text(text, node_type, local_idx):
    text = str(text or "")
    label = f"{node_type}_{local_idx}"
    description = text

    if text.startswith("Type: "):
        type_part, sep, rest = text[len("Type: ") :].partition("; Name: ")
        if sep:
            name_part, sep, desc_part = rest.partition("; Description: ")
            label = name_part.strip() or label
            description = desc_part.strip() if sep else rest.strip()
            return label, description, type_part.strip() or node_type

    if text.startswith("Name: "):
        name_part, sep, desc_part = text[len("Name: ") :].partition(", Description: ")
        label = name_part.strip() or label
        description = desc_part.strip() if sep else text

    return label, description, node_type


def hetero_graph_to_dict(pyg_graph):
    nodes = []
    node_by_key = {}

    for node_type in pyg_graph.node_types:
        store = pyg_graph[node_type]
        descriptions = _store_value(store, "description", [])
        unified_indices = _as_list(_store_value(store, "unified_idx"))
        count = _node_count(store)

        for local_idx in range(count):
            raw_text = descriptions[local_idx] if local_idx < len(descriptions) else ""
            label, description, parsed_type = _parse_node_text(raw_text, node_type, local_idx)
            unified_idx = unified_indices[local_idx] if local_idx < len(unified_indices) else None
            node = {
                "id": f"{node_type}:{local_idx}",
                "type": parsed_type,
                "storage_type": node_type,
                "local_idx": local_idx,
                "unified_idx": unified_idx,
                "label": label,
                "description": description,
                "raw_text": raw_text,
            }
            nodes.append(node)
            node_by_key[(node_type, local_idx)] = node

    edges = []
    for edge_type, edge_index in pyg_graph.edge_index_dict.items():
        src_type, relation, dst_type = edge_type
        edge_pairs = _as_list(edge_index)
        if len(edge_pairs) != 2:
            continue
        for edge_idx, (src_idx, dst_idx) in enumerate(zip(edge_pairs[0], edge_pairs[1])):
            src_key = (src_type, int(src_idx))
            dst_key = (dst_type, int(dst_idx))
            if src_key not in node_by_key or dst_key not in node_by_key:
                continue
            edges.append(
                {
                    "id": f"{src_type}:{src_idx}-{relation}-{dst_type}:{dst_idx}-{edge_idx}",
                    "source": node_by_key[src_key]["id"],
                    "target": node_by_key[dst_key]["id"],
                    "source_type": src_type,
                    "target_type": dst_type,
                    "relation": relation,
                }
            )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "node_types": list(pyg_graph.node_types),
        "edge_types": [list(edge_type) for edge_type in pyg_graph.edge_types],
        "nodes": nodes,
        "edges": edges,
    }


def _shorten(text, limit=90):
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _layout(nodes):
    types = []
    for node in nodes:
        node_type = node["storage_type"]
        if node_type not in types:
            types.append(node_type)

    if "keyword" in types:
        types = [item for item in types if item != "keyword"] + ["keyword"]

    by_type = {node_type: [] for node_type in types}
    for node in nodes:
        by_type[node["storage_type"]].append(node)

    positions = {}
    column_width = 320
    row_height = 96
    left = 90
    top = 120
    max_rows = 1

    for type_idx, node_type in enumerate(types):
        max_rows = max(max_rows, len(by_type[node_type]))
        for row_idx, node in enumerate(by_type[node_type]):
            positions[node["id"]] = {
                "x": left + type_idx * column_width,
                "y": top + row_idx * row_height,
            }

    width = max(760, left * 2 + max(1, len(types)) * column_width)
    height = max(520, top + max_rows * row_height + 100)
    return positions, width, height, types


def _color_for_type(node_type):
    if node_type == "keyword":
        return "#64748b"
    color_idx = sum((idx + 1) * ord(char) for idx, char in enumerate(node_type))
    return PALETTE[color_idx % len(PALETTE)]


def _svg_label(label, x, y):
    words = str(label).replace("_", " ").split()
    lines = []
    current = []
    for word in words:
        trial = " ".join(current + [word])
        if len(trial) > 24 and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    lines = lines[:2] or [str(label)]

    text = [f'<text x="{x}" y="{y}" text-anchor="middle" class="node-label">']
    for idx, line in enumerate(lines):
        dy = 0 if idx == 0 else 16
        text.append(f'<tspan x="{x}" dy="{dy}">{escape(line)}</tspan>')
    text.append("</text>")
    return "".join(text)


def graph_dict_to_html(graph_dict, json_filename):
    positions, width, height, types = _layout(graph_dict["nodes"])
    node_lookup = {node["id"]: node for node in graph_dict["nodes"]}
    type_labels = []

    for idx, node_type in enumerate(types):
        x = 90 + idx * 320
        type_labels.append(
            f'<text x="{x + 105}" y="54" text-anchor="middle" class="type-label">'
            f"{escape(node_type)}</text>"
        )

    edge_parts = []
    for edge in graph_dict["edges"]:
        source = positions.get(edge["source"])
        target = positions.get(edge["target"])
        if not source or not target:
            continue
        x1 = source["x"] + 210
        y1 = source["y"] + 30
        x2 = target["x"]
        y2 = target["y"] + 30
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        edge_parts.append(
            f'<path d="M {x1} {y1} C {mid_x} {y1}, {mid_x} {y2}, {x2} {y2}" '
            f'class="edge" marker-end="url(#arrow)" />'
        )
        edge_parts.append(
            f'<text x="{mid_x}" y="{mid_y - 6}" text-anchor="middle" class="edge-label">'
            f"{escape(edge['relation'])}</text>"
        )

    node_parts = []
    for node in graph_dict["nodes"]:
        pos = positions[node["id"]]
        color = _color_for_type(node["storage_type"])
        label = _shorten(node["label"], 44)
        title = f"{node['label']}\n\n{node['description']}"
        node_parts.append(
            f'<g class="node"><title>{escape(title)}</title>'
            f'<rect x="{pos["x"]}" y="{pos["y"]}" width="210" height="60" rx="8" '
            f'fill="{color}" />'
            f'{_svg_label(label, pos["x"] + 105, pos["y"] + 28)}'
            f"</g>"
        )

    detail_parts = []
    for node in graph_dict["nodes"]:
        detail_parts.append(
            "<details>"
            f"<summary><span>{escape(node['storage_type'])}</span> {escape(node['label'])}</summary>"
            f"<p>{escape(node['description'])}</p>"
            "</details>"
        )

    json_payload = json.dumps(graph_dict, ensure_ascii=False, indent=2)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GraphAgent Generated Graph</title>
<style>
body {{
  margin: 0;
  font-family: Arial, sans-serif;
  color: #111827;
  background: #f8fafc;
}}
header {{
  padding: 18px 24px;
  background: #ffffff;
  border-bottom: 1px solid #e5e7eb;
}}
h1 {{
  margin: 0 0 6px;
  font-size: 20px;
}}
.meta {{
  color: #475569;
  font-size: 13px;
}}
main {{
  display: grid;
  grid-template-columns: minmax(520px, 1fr) 360px;
  gap: 16px;
  padding: 16px;
}}
.canvas, .details {{
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  overflow: auto;
}}
svg {{
  display: block;
  min-width: 100%;
}}
.type-label {{
  fill: #334155;
  font-size: 13px;
  font-weight: 700;
}}
.edge {{
  fill: none;
  stroke: #94a3b8;
  stroke-width: 1.7;
}}
.edge-label {{
  fill: #64748b;
  font-size: 11px;
  paint-order: stroke;
  stroke: #ffffff;
  stroke-width: 5px;
}}
.node-label {{
  fill: #ffffff;
  font-size: 13px;
  font-weight: 700;
  pointer-events: none;
}}
.details {{
  padding: 14px;
  max-height: calc(100vh - 110px);
}}
.details h2 {{
  margin: 0 0 10px;
  font-size: 15px;
}}
details {{
  border-top: 1px solid #e5e7eb;
  padding: 10px 0;
}}
details:first-of-type {{
  border-top: 0;
}}
summary {{
  cursor: pointer;
  font-size: 13px;
  font-weight: 700;
}}
summary span {{
  color: #475569;
  font-weight: 400;
}}
p {{
  margin: 8px 0 0;
  color: #334155;
  font-size: 13px;
  line-height: 1.45;
}}
pre {{
  display: none;
}}
@media (max-width: 900px) {{
  main {{
    grid-template-columns: 1fr;
  }}
  .details {{
    max-height: none;
  }}
}}
</style>
</head>
<body>
<header>
  <h1>GraphAgent Generated Graph</h1>
  <div class="meta">
    Generated at {escape(graph_dict['generated_at'])}.
    Nodes: {graph_dict['node_count']}.
    Edges: {graph_dict['edge_count']}.
    JSON: {escape(json_filename)}.
  </div>
</header>
<main>
  <section class="canvas">
    <svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5"
          markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#94a3b8" />
        </marker>
      </defs>
      {''.join(type_labels)}
      {''.join(edge_parts)}
      {''.join(node_parts)}
    </svg>
  </section>
  <aside class="details">
    <h2>Node Details</h2>
    {''.join(detail_parts)}
  </aside>
</main>
<pre id="graph-json">{escape(json_payload)}</pre>
</body>
</html>
"""


def export_graph_artifacts(pyg_graph, output_dir, prefix="graph_latest"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    graph_dict = hetero_graph_to_dict(pyg_graph)
    json_path = output_path / f"{prefix}.json"
    html_path = output_path / f"{prefix}.html"

    json_path.write_text(json.dumps(graph_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(graph_dict_to_html(graph_dict, json_path.name), encoding="utf-8")

    return {
        "html": str(html_path.resolve()),
        "json": str(json_path.resolve()),
        "node_count": graph_dict["node_count"],
        "edge_count": graph_dict["edge_count"],
    }
