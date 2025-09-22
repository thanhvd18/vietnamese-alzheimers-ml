import matplotlib.pyplot as plt
import pandas as pd

# Load the CSV file
df = pd.read_csv(
    "D:/Neuro/duongoku/IKBMAD_SOICT2025/results/paper_figures/DT_fold_0.csv"
)

# Build the nodes dictionary
nodes = {}
for _, row in df.iterrows():
    node_id = int(row["NodeID"])
    feature = row["feature"] if row["feature"] != "None" else None
    thresh = row["threshold"] if feature else None
    left = int(row["children_left"]) if row["children_left"] != -1 else None
    right = int(row["children_right"]) if row["children_right"] != -1 else None
    value = [float(row["value_0"]), float(row["value_1"])]
    samples = sum(value)
    if samples > 0:
        p0 = value[0] / samples
        p1 = value[1] / samples
        gini = 1 - (p0**2 + p1**2)
    else:
        gini = 0
    nodes[node_id] = {
        "feature": feature,
        "thresh": thresh,
        "left": left,
        "right": right,
        "value": value,
        "samples": samples,
        "gini": gini,
    }

# Compute subtree widths (number of leaves)
subtree_width = {}


def compute_width(node_id):
    if node_id is None:
        return 0
    if node_id in subtree_width:
        return subtree_width[node_id]
    node = nodes[node_id]
    if node["left"] is None and node["right"] is None:
        width = 1
    else:
        width = compute_width(node["left"]) + compute_width(node["right"])
    subtree_width[node_id] = width
    return width


compute_width(0)

# Position the nodes
pos = {}


def place_tree(node_id, y, x_start):
    if node_id is None:
        return x_start
    node = nodes[node_id]
    # Place left
    x_after_left = place_tree(node["left"], y - 1, x_start)
    # Place right
    x_after_right = place_tree(node["right"], y - 1, x_after_left)
    # Place current
    left_child = node["left"]
    right_child = node["right"]
    if left_child is None and right_child is None:
        # Leaf
        pos[node_id] = (x_start, y)
        return x_start + 1
    elif left_child is None:
        # Only right
        pos[node_id] = pos[right_child]
        return x_after_right
    elif right_child is None:
        # Only left
        pos[node_id] = pos[left_child]
        return x_after_left
    else:
        # Both
        left_x = pos[left_child][0]
        right_x = pos[right_child][0]
        node_x = (left_x + right_x) / 2
        pos[node_id] = (node_x, y)
        return x_after_right


place_tree(0, 0, 0)

# Drawing parameters
horizontal_spacing = 4.0  # Adjust for spacing
vertical_spacing = -3.0  # Adjust for vertical spacing
fig = plt.figure(figsize=(20, 10))

# Draw nodes
for node_id, node in nodes.items():
    x, y = pos[node_id]
    actual_x = x * horizontal_spacing
    actual_y = y * vertical_spacing
    if node["feature"]:
        text = f"node #{node_id}\n{node['feature']} <= {node['thresh']:.4f}\ncriterion = {node['gini']:.3f}\nsamples = {int(node['samples'])}\nvalue = [{int(node['value'][0])}, {int(node['value'][1])}]"
        facecolor = "lightblue"
    else:
        text = f"node #{node_id}\ncriterion = {node['gini']:.3f}\nsamples = {int(node['samples'])}\nvalue = [{int(node['value'][0])}, {int(node['value'][1])}]"
        facecolor = "orange"
    plt.text(
        actual_x,
        actual_y,
        text,
        bbox=dict(facecolor=facecolor, edgecolor="black", boxstyle="round,pad=0.5"),
        ha="center",
        va="center",
        fontsize=9,
        wrap=True,
    )

# Draw edges
for node_id, node in nodes.items():
    px = pos[node_id][0] * horizontal_spacing
    py = pos[node_id][1] * vertical_spacing
    for child in [node["left"], node["right"]]:
        if child is not None:
            cx = pos[child][0] * horizontal_spacing
            cy = pos[child][1] * vertical_spacing
            plt.plot([px, cx], [py, cy], "k-")

ax = plt.gca()
ax.invert_yaxis()

plt.axis("off")
plt.show()
