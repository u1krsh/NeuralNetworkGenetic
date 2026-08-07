"""
Generate Figure 2: Neural Network Architecture Diagram
Publication-quality layered neural network visualization.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ── Figure Setup ──────────────────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(14, 7))
ax.set_xlim(-0.5, 13.5)
ax.set_ylim(-1.5, 7.5)
ax.set_aspect('equal')
ax.axis('off')

# ── Configuration ─────────────────────────────────────────────
layer_x = [1.5, 5.0, 8.5, 12.0]  # x-positions of each layer
layer_colors = ['#C8C8C8', '#A8A8A8', '#A8A8A8', '#888888']
layer_edge = ['#000000', '#000000', '#000000', '#000000']

# ── Helper: draw a column of circles ─────────────────────────
def draw_layer_nodes(ax, cx, cy_center, n_show, radius, facecolor, edgecolor, total_n, show_dots=True):
    """Draw n_show nodes centered at cy_center, with dots indicating more."""
    positions = []
    
    if n_show <= 6:
        gap = radius * 2.8
        ys = [cy_center + (i - (n_show - 1) / 2) * gap for i in range(n_show)]
        for y in ys:
            circle = plt.Circle((cx, y), radius, facecolor=facecolor,
                                edgecolor=edgecolor, linewidth=1.8, zorder=5)
            ax.add_patch(circle)
            positions.append((cx, y))
    else:
        # Show top few, dots, bottom few
        n_top = 3
        n_bot = 3
        gap = radius * 2.8
        total_height = 5.0

        top_ys = [cy_center + total_height / 2 - i * gap for i in range(n_top)]
        bot_ys = [cy_center - total_height / 2 + i * gap for i in range(n_bot)]
        bot_ys = bot_ys[::-1]

        for y in top_ys:
            circle = plt.Circle((cx, y), radius, facecolor=facecolor,
                                edgecolor=edgecolor, linewidth=1.8, zorder=5)
            ax.add_patch(circle)
            positions.append((cx, y))

        if show_dots:
            ax.text(cx, cy_center, '⋮', fontsize=28, ha='center', va='center',
                    fontweight='bold', color='#000000', zorder=5)

        for y in bot_ys:
            circle = plt.Circle((cx, y), radius, facecolor=facecolor,
                                edgecolor=edgecolor, linewidth=1.8, zorder=5)
            ax.add_patch(circle)
            positions.append((cx, y))

    return positions


# ── Draw Input Layer as 28×28 grid ────────────────────────────
grid_cx, grid_cy = layer_x[0], 3.0
grid_size = 2.8  # total size of grid
cell = grid_size / 28

# Draw grid background
rect = patches.FancyBboxPatch(
    (grid_cx - grid_size / 2 - 0.1, grid_cy - grid_size / 2 - 0.1),
    grid_size + 0.2, grid_size + 0.2,
    boxstyle="round,pad=0.08",
    facecolor='#D8D8D8', edgecolor='#000000', linewidth=2.0, zorder=3
)
ax.add_patch(rect)

# Draw some grid lines to suggest 28×28
for i in range(0, 29, 4):
    x = grid_cx - grid_size / 2 + i * cell
    ax.plot([x, x],
            [grid_cy - grid_size / 2, grid_cy + grid_size / 2],
            color='#999999', linewidth=0.5, zorder=4)
    y = grid_cy - grid_size / 2 + i * cell
    ax.plot([grid_cx - grid_size / 2, grid_cx + grid_size / 2],
            [y, y],
            color='#999999', linewidth=0.5, zorder=4)

# Shade some pixels to suggest a digit
digit_pixels = [
    (12,8),(13,8),(14,8),(15,8),
    (11,9),(12,9),(15,9),(16,9),
    (10,10),(11,10),(16,10),(17,10),
    (16,11),(17,11),
    (15,12),(16,12),
    (14,13),(15,13),
    (13,14),(14,14),
    (12,15),(13,15),
    (12,16),(13,16),
    (12,17),(13,17),
    (12,18),(13,18),
    (12,19),(13,19),
]
for (px, py) in digit_pixels:
    rx = grid_cx - grid_size / 2 + px * cell
    ry = grid_cy - grid_size / 2 + py * cell
    pixel_rect = patches.Rectangle((rx, ry), cell, cell,
                                    facecolor='#333333', edgecolor='none', zorder=4)
    ax.add_patch(pixel_rect)

input_positions = [
    (grid_cx + grid_size / 2 + 0.1, grid_cy + grid_size * 0.35),
    (grid_cx + grid_size / 2 + 0.1, grid_cy + grid_size * 0.15),
    (grid_cx + grid_size / 2 + 0.1, grid_cy - grid_size * 0.15),
    (grid_cx + grid_size / 2 + 0.1, grid_cy - grid_size * 0.35),
]

# ── Draw Hidden & Output Layers ──────────────────────────────
r = 0.22  # node radius

h1_positions = draw_layer_nodes(ax, layer_x[1], 3.0, 8, r, '#C0C0C0', '#000000', 128)
h2_positions = draw_layer_nodes(ax, layer_x[2], 3.0, 8, r, '#B0B0B0', '#000000', 64)
out_positions = draw_layer_nodes(ax, layer_x[3], 3.0, 8, r, '#909090', '#000000', 47)

# ── Draw Connections ──────────────────────────────────────────
def draw_connections(ax, from_pos, to_pos, alpha=0.12):
    for (x1, y1) in from_pos:
        for (x2, y2) in to_pos:
            ax.plot([x1, x2], [y1, y2], color='#000000', alpha=alpha,
                    linewidth=0.6, zorder=1)

draw_connections(ax, input_positions, h1_positions, alpha=0.15)
draw_connections(ax, h1_positions, h2_positions, alpha=0.10)
draw_connections(ax, h2_positions, out_positions, alpha=0.10)

# ── Draw Thick Arrow Connections with Labels ──────────────────
arrow_style = dict(
    arrowstyle='->', color='#000000', linewidth=2.5,
    mutation_scale=20, zorder=6
)

# W1, b1
mid_x1 = (layer_x[0] + grid_size / 2 + 0.1 + layer_x[1]) / 2
ax.annotate('', xy=(layer_x[1] - r - 0.15, 3.0),
            xytext=(grid_cx + grid_size / 2 + 0.15, 3.0),
            arrowprops=dict(arrowstyle='->', color='#000000', lw=3.0, mutation_scale=25),
            zorder=6)
ax.text(mid_x1, 6.2, 'W₁, b₁', fontsize=20, ha='center', va='center',
        fontweight='bold', fontstyle='italic', color='#000000',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#000000', linewidth=1.5))

# W2, b2
mid_x2 = (layer_x[1] + layer_x[2]) / 2
ax.annotate('', xy=(layer_x[2] - r - 0.15, 3.0),
            xytext=(layer_x[1] + r + 0.15, 3.0),
            arrowprops=dict(arrowstyle='->', color='#000000', lw=3.0, mutation_scale=25),
            zorder=6)
ax.text(mid_x2, 6.2, 'W₂, b₂', fontsize=20, ha='center', va='center',
        fontweight='bold', fontstyle='italic', color='#000000',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#000000', linewidth=1.5))

# W3, b3
mid_x3 = (layer_x[2] + layer_x[3]) / 2
ax.annotate('', xy=(layer_x[3] - r - 0.15, 3.0),
            xytext=(layer_x[2] + r + 0.15, 3.0),
            arrowprops=dict(arrowstyle='->', color='#000000', lw=3.0, mutation_scale=25),
            zorder=6)
ax.text(mid_x3, 6.2, 'W₃, b₃', fontsize=20, ha='center', va='center',
        fontweight='bold', fontstyle='italic', color='#000000',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#000000', linewidth=1.5))

# ── Layer Labels (bottom) ─────────────────────────────────────
label_y = -0.8
label_style = dict(fontsize=20, ha='center', va='center', fontweight='bold', color='#000000')
sublabel_style = dict(fontsize=16, ha='center', va='center', color='#333333')

ax.text(grid_cx, label_y, 'Input Layer', **label_style)
ax.text(grid_cx, label_y - 0.6, '784 neurons\n(28 × 28)', **sublabel_style)

ax.text(layer_x[1], label_y, 'Hidden Layer 1', **label_style)
ax.text(layer_x[1], label_y - 0.6, '128 neurons\nReLU', **sublabel_style)

ax.text(layer_x[2], label_y, 'Hidden Layer 2', **label_style)
ax.text(layer_x[2], label_y - 0.6, '64 neurons\nReLU', **sublabel_style)

ax.text(layer_x[3], label_y, 'Output Layer', **label_style)
ax.text(layer_x[3], label_y - 0.6, '47 neurons\nSoftmax', **sublabel_style)

# ── Output class labels on right side ─────────────────────────
# Show a few class labels next to top/bottom output nodes
out_label_x = layer_x[3] + 0.45
if len(out_positions) >= 6:
    ax.text(out_label_x, out_positions[0][1], ' Class 0', fontsize=13,
            ha='left', va='center', color='#000000')
    ax.text(out_label_x, out_positions[1][1], ' Class 1', fontsize=13,
            ha='left', va='center', color='#000000')
    ax.text(out_label_x, out_positions[2][1], ' Class 2', fontsize=13,
            ha='left', va='center', color='#000000')
    ax.text(out_label_x, out_positions[-3][1], ' Class 44', fontsize=13,
            ha='left', va='center', color='#000000')
    ax.text(out_label_x, out_positions[-2][1], ' Class 45', fontsize=13,
            ha='left', va='center', color='#000000')
    ax.text(out_label_x, out_positions[-1][1], ' Class 46', fontsize=13,
            ha='left', va='center', color='#000000')

import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Save ──────────────────────────────────────────────────────
plt.tight_layout()
fig.savefig(os.path.join(_SCRIPT_DIR, 'figure2_nn_architecture.png'),
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig.savefig(os.path.join(_SCRIPT_DIR, 'figure2_nn_architecture.pdf'),
            bbox_inches='tight', facecolor='white', pad_inches=0.3)
print("Saved figure2_nn_architecture.png and .pdf")

