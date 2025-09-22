import os
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

mricrogl_color_dir = str(Path("D:/Neuro/tools/MRIcroGL_windows/MRIcroGL/Resources/lut"))

template = """[FLT]
min=0
max=0
[INT]
numnodes=2
[BYT]
nodeintensity0=0
nodeintensity1=1
[RGBA255]
nodergba0=0|0|0|0
nodergba1={{{r}}}|{{{g}}}|{{{b}}}|{{{a}}}
"""


def add_color_to_template(template, color):
    template = template.replace("{{{r}}}", str(int(color[0] * 255)))
    template = template.replace("{{{g}}}", str(int(color[1] * 255)))
    template = template.replace("{{{b}}}", str(int(color[2] * 255)))
    template = template.replace("{{{a}}}", str(int(color[3] * 255)))
    return template


# Define the colormap matching custom.clut, excluding transparent (value 0)
colors = [
    (255 / 255, 0, 0, 1),  # 1: Red (COMMON)
    (255 / 255, 255 / 255, 0, 1),  # 11: Yellow (RF)
    (0, 255 / 255, 0, 1),  # 12: Green (XGB)
    (0, 255 / 255, 255 / 255, 1),  # 13: Cyan (DNN)
    (255 / 255, 165 / 255, 0, 1),  # 16: Orange (DT)
    (128 / 255, 0, 128 / 255, 1),  # 17: Purple (FIGS)
    (255 / 255, 0, 255 / 255, 1),  # 15: Magenta (GLM)
    (0, 0, 255 / 255, 1),  # 14: Blue (GAM)
]

# Labels for the legend
labels = ["COMMON", "RF", "XGB", "DNN", "DT", "FIGS", "GLM", "GAM"]

for i in range(len(labels)):
    label = labels[i]
    color_file = os.path.join(mricrogl_color_dir, f"{label}.clut")
    with open(color_file, "w", encoding="utf-8") as f:
        color = colors[i]
        f.write(add_color_to_template(template, color))

# Create legend patches (use only the last red for occurrences)
patches = [
    mpatches.Patch(color=colors[0], label=labels[0]),
    mpatches.Patch(color=colors[1], label=labels[1]),
    mpatches.Patch(color=colors[2], label=labels[2]),
    mpatches.Patch(color=colors[3], label=labels[3]),
    mpatches.Patch(color=colors[4], label=labels[4]),
    mpatches.Patch(color=colors[5], label=labels[5]),
    mpatches.Patch(color=colors[6], label=labels[6]),
    mpatches.Patch(color=colors[7], label=labels[7]),
]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]

# Create the legend plot
plt.figure(figsize=(1, 2))  # Compact size for legend
legend = plt.legend(
    handles=patches,
    loc="center",
    frameon=False,
    handlelength=1,
    handleheight=1,  # Square color boxes
    fontsize=10,
)
for handle in legend.legend_handles:
    handle.set_height(10)  # Ensure square appearance
    handle.set_width(10)
plt.axis("off")  # No axes for legend-only plot

# Save the legend as PNG
plt.savefig(
    r"D:/Neuro/duongoku/IKBMAD_SOICT2025/results/brain_maps/legend.svg",
    bbox_inches="tight",
    dpi=1000,
)
plt.close()
