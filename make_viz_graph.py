# make_viz_graph.py
import networkx as nx

INPUT = "stock_graph.graphml"
OUTPUT = "stock_graph_viz.graphml"

MAX_NEIGHBORS_PER_NODE = 50
MIN_WEIGHT = 0.6

G = nx.read_graphml(INPUT)

H = nx.Graph()

for n, attrs in G.nodes(data=True):
    H.add_node(n, **attrs)

# keep only strongest neighbors per node
for node in G.nodes():
    nbrs = []
    for nbr in G.neighbors(node):
        w = float(G[node][nbr].get("weight", 0))
        if w >= MIN_WEIGHT:
            nbrs.append((nbr, w))

    nbrs.sort(key=lambda x: x[1], reverse=True)

    for nbr, _ in nbrs[:MAX_NEIGHBORS_PER_NODE]:
        if G.has_edge(node, nbr):
            H.add_edge(node, nbr, **G[node][nbr])

# remove isolates
H.remove_nodes_from(list(nx.isolates(H)))

print("Original:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")
print("Viz graph:", H.number_of_nodes(), "nodes,", H.number_of_edges(), "edges")

nx.write_graphml(H, OUTPUT)
print("Saved", OUTPUT)