from collections import defaultdict

import torch
from torch_geometric.data import Data, HeteroData


def _coerce_text(value, fallback):
    if value is None:
        return fallback
    value = str(value).strip()
    return value if value else fallback



def build_hetero_graph_from_scaffold_keywords_v2(data_dict, add_edges_to_first_scaffold_node=False) -> HeteroData:
    
    scaffold_nodes: list[dict] = data_dict.get("scaffold_nodes_extraction_output")["scaffold_nodes"]
    scaffold_texts: list[dict] = data_dict.get("scaffold_texts_parsing_output")["scaffold_texts"]
    keywords_of_scaffold_nodes: dict[int, list[dict]] = data_dict.get("keywords")

    scaffold_text_by_id = {
        item.get("node_id", item.get("id")): item.get("text", "")
        for item in scaffold_texts
        if isinstance(item, dict)
    }
    for i, node in enumerate(scaffold_nodes):
        if not isinstance(node, dict):
            node = {"id": i, "name": str(node)}
            scaffold_nodes[i] = node
        node_id = node.get("id", i)
        node["id"] = node_id
        node["type"] = _coerce_text(node.get("type"), "scaffold_node")
        node["name"] = _coerce_text(node.get("name"), f"scaffold_node_{node_id}")
        node["description"] = (
            scaffold_text_by_id.get(node_id)
            or node.get("description")
            or f"{node.get('name', node.get('type', 'scaffold node'))}: {data_dict.get('knowledge_text', '')}"
        )

    normalized_keywords = {}
    for scaffold_node_id, keyword_nodes in keywords_of_scaffold_nodes.items():
        if isinstance(scaffold_node_id, str) and scaffold_node_id.isdigit():
            scaffold_node_id = int(scaffold_node_id)
        if not isinstance(keyword_nodes, list):
            continue
        sanitized_keywords = []
        for keyword_idx, keyword in enumerate(keyword_nodes):
            if not isinstance(keyword, dict):
                continue
            name = str(keyword.get("name", "")).strip()
            description = str(keyword.get("description", "")).strip()
            if not name and not description:
                continue
            keyword["name"] = name or f"keyword_{scaffold_node_id}_{keyword_idx}"
            keyword["description"] = description or keyword["name"]
            sanitized_keywords.append(keyword)
        if sanitized_keywords:
            normalized_keywords[scaffold_node_id] = sanitized_keywords
    keywords_of_scaffold_nodes = normalized_keywords

    num_scaffold_nodes = len(scaffold_nodes)
    num_keyword_nodes = sum([len(item) for item in keywords_of_scaffold_nodes.values()])

    idx_to_node = {}
    # create unified ID mapping for all nodes
    idx = 0
    for item in scaffold_nodes:
        item["unified_idx"] = idx
        idx_to_node[item.get("id", idx)] = item
        idx += 1
    for item in keywords_of_scaffold_nodes:
        for keyword in keywords_of_scaffold_nodes[item]:
            # import pdb; pdb.set_trace()
            keyword["unified_idx"] = idx
            keyword["local_idx"] = idx - num_scaffold_nodes
            idx_to_node[idx] = keyword
            idx += 1
    assert idx == num_scaffold_nodes + num_keyword_nodes
            
    # group scaffold_nodes by node type to dictionary
    scaffold_nodes_by_type = defaultdict(list)
    # import pdb; pdb.set_trace()
    for node in scaffold_nodes:
        scaffold_nodes_by_type[node["type"]].append(node)
        # update scaffold node local index
        node.update({"local_idx":  len(scaffold_nodes_by_type[node["type"]]) - 1})

    data = HeteroData()
    # add scaffold nodes
    for node_type, nodes in scaffold_nodes_by_type.items():
        idx = [node["unified_idx"] for node in nodes]
        data[node_type].x = torch.zeros(len(idx), 1)
        data[node_type].unified_idx = torch.tensor(idx)
        data[node_type].description = [f"Type: {node['type']}; Name: {node['name']}; Description: {node['description']}" for node in nodes]
    
    keyword_node_idx = []
    keyword_node_description = []
    for keyword_nodes in keywords_of_scaffold_nodes.values():
        idx = [node["unified_idx"] for node in keyword_nodes]
        keyword_node_idx.extend(idx)
        keyword_node_description.extend([f"Name: {keyword_node['name']}, Description: {keyword_node['description']}" for keyword_node in keyword_nodes])
    data["keyword"].x = torch.zeros(len(keyword_node_idx), 1)
    data["keyword"].unified_idx = torch.tensor(keyword_node_idx)
    data["keyword"].description = keyword_node_description
    
    # create edges with meta paths
    
    # edges between anchor_scaffold_nodes and keywords
    for scaffold_node_id, keyword_nodes in keywords_of_scaffold_nodes.items():
        if scaffold_node_id not in idx_to_node:
            continue
        dst_nodes = [item["local_idx"] for item in keyword_nodes]
        if not dst_nodes:
            continue
        src_nodes = [idx_to_node[scaffold_node_id]["local_idx"]] * len(dst_nodes)
        meta_path = [idx_to_node[scaffold_node_id]["type"], "has_keyword", "keyword"]
        edges = torch.stack([torch.tensor(src_nodes), torch.tensor(dst_nodes)], dim=0)
        if not hasattr(data[*meta_path], "edge_index"):
            data[*meta_path].edge_index = edges
        else:
            data[*meta_path].edge_index = torch.cat([data[*meta_path].edge_index, edges], dim=1)
    
    # edges between the first scaffold node and other scaffold nodes
    if add_edges_to_first_scaffold_node and scaffold_nodes:
        first_scaffold_node = scaffold_nodes[0]
        src_node = [first_scaffold_node["local_idx"]]
        for i in range(1, len(scaffold_nodes)):
            meta_path = [first_scaffold_node["type"], "has_property", scaffold_nodes[i]["type"]]
            dst_node = [scaffold_nodes[i]["local_idx"]]
            edge = torch.stack([torch.tensor(src_node), torch.tensor(dst_node)], dim=0)
            if not hasattr(data[*meta_path], "edge_index"):
                data[*meta_path].edge_index = edge
            else:
                data[*meta_path].edge_index = torch.cat([data[*meta_path].edge_index, edge], dim=1)

    # append raw dict data to the HeteroData object
    data.scaffold_nodes_dlist = scaffold_nodes
    data.keyword_nodes_dict = keywords_of_scaffold_nodes
    return data
