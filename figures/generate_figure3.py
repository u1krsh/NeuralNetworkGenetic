"""
Generate Figure 3: Crossover Operators Visualization
Three side-by-side diagrams: (a) Uniform, (b) Single-point, (c) Arithmetic
Publication-quality for research paper.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(20, 9))
fig.subplots_adjust(wspace=0.4)

N = 10  # genes per chromosome
cell_w = 0.75
cell_h = 0.6

P1_COLOR = '#4A90D9'
P2_COLOR = '#D94A4A'

def draw_chromosome(ax, x0, y0, genes, colors, label, label_color='#000000',
                    fontsize=16, gene_fontsize=14):
    """Draw a horizontal row of colored gene cells."""
    for i, (g, c) in enumerate(zip(genes, colors)):
        rect = patches.FancyBboxPatch(
            (x0 + i * cell_w, y0), cell_w - 0.06, cell_h,
            boxstyle="round,pad=0.03",
            facecolor=c, edgecolor='#000000', linewidth=1.8, zorder=3
        )
        ax.add_patch(rect)
        ax.text(x0 + i * cell_w + (cell_w - 0.06) / 2, y0 + cell_h / 2,
                str(g), fontsize=gene_fontsize, ha='center', va='center',
                fontweight='bold', color='white', zorder=4)
    ax.text(x0 - 0.35, y0 + cell_h / 2, label, fontsize=fontsize,
            ha='right', va='center', fontweight='bold', color=label_color)


def draw_arrow(ax, x_center, y_from, y_to):
    ax.annotate('', xy=(x_center, y_to), xytext=(x_center, y_from),
                arrowprops=dict(arrowstyle='->', color='#000000', lw=2.8,
                                mutation_scale=22), zorder=5)


def setup_ax(ax, title, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=24, fontweight='bold', pad=18, color='#000000')


# ══════════════════════════════════════════════════════════════
# (a) UNIFORM CROSSOVER
# ══════════════════════════════════════════════════════════════
ax = axes[0]

np.random.seed(42)
p1_genes = np.random.randint(0, 10, N)
p2_genes = np.random.randint(0, 10, N)
mask = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])

child_genes = np.where(mask, p1_genes, p2_genes)
child_colors = [P1_COLOR if m else P2_COLOR for m in mask]

x0 = 0
y_p1 = 6.0
y_p2 = 4.5
y_mask = 2.8
y_child = 1.0

draw_chromosome(ax, x0, y_p1, p1_genes, [P1_COLOR]*N, 'Parent 1', P1_COLOR)
draw_chromosome(ax, x0, y_p2, p2_genes, [P2_COLOR]*N, 'Parent 2', P2_COLOR)

# Mask row
for i, m in enumerate(mask):
    rect = patches.FancyBboxPatch(
        (x0 + i * cell_w, y_mask), cell_w - 0.06, cell_h,
        boxstyle="round,pad=0.03",
        facecolor='#F0F0F0', edgecolor='#000000', linewidth=1.8, zorder=3
    )
    ax.add_patch(rect)
    ax.text(x0 + i * cell_w + (cell_w - 0.06) / 2, y_mask + cell_h / 2,
            str(m), fontsize=15, ha='center', va='center',
            fontweight='bold', color='#000000', zorder=4)
ax.text(x0 - 0.35, y_mask + cell_h / 2, 'Mask', fontsize=16,
        ha='right', va='center', fontweight='bold', color='#555555')

draw_chromosome(ax, x0, y_child, child_genes, child_colors, 'Child', '#000000')

mid_x = x0 + N * cell_w / 2
draw_arrow(ax, mid_x, y_p2 - 0.15, y_mask + cell_h + 0.15)
draw_arrow(ax, mid_x, y_mask - 0.15, y_child + cell_h + 0.15)

ax.text(mid_x, y_child - 0.5, '1 → from Parent 1,   0 → from Parent 2',
        fontsize=13, ha='center', va='center', color='#333333', fontstyle='italic')

setup_ax(ax, '(a) Uniform Crossover',
         (-3.0, x0 + N * cell_w + 0.8), (y_child - 1.2, y_p1 + cell_h + 1.2))


# ══════════════════════════════════════════════════════════════
# (b) SINGLE-POINT CROSSOVER
# ══════════════════════════════════════════════════════════════
ax = axes[1]

cut_point = 5
p1_b = np.array([3, 7, 1, 9, 5, 2, 8, 4, 6, 0])
p2_b = np.array([6, 2, 8, 0, 4, 7, 1, 9, 3, 5])

c1 = np.concatenate([p1_b[:cut_point], p2_b[cut_point:]])
c2 = np.concatenate([p2_b[:cut_point], p1_b[cut_point:]])
c1_colors = [P1_COLOR]*cut_point + [P2_COLOR]*(N-cut_point)
c2_colors = [P2_COLOR]*cut_point + [P1_COLOR]*(N-cut_point)

y_p1 = 6.8
y_p2 = 5.3
y_c1 = 2.2
y_c2 = 0.7

draw_chromosome(ax, x0, y_p1, p1_b, [P1_COLOR]*N, 'Parent 1', P1_COLOR)
draw_chromosome(ax, x0, y_p2, p2_b, [P2_COLOR]*N, 'Parent 2', P2_COLOR)

# Cut lines
cut_x = x0 + cut_point * cell_w - 0.03
for y in [y_p1, y_p2, y_c1, y_c2]:
    ax.plot([cut_x, cut_x], [y - 0.2, y + cell_h + 0.2],
            color='#000000', linewidth=3.5, linestyle='--', zorder=6)

ax.text(cut_x, y_p1 + cell_h + 0.6, 'Cut Point', fontsize=15,
        ha='center', va='center', fontweight='bold', color='#000000',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#FFEB3B',
                  edgecolor='#000000', linewidth=2.0))

mid_x = x0 + N * cell_w / 2
ax.text(mid_x, (y_p2 + y_c1 + cell_h) / 2 + 0.15, 'Swap Tails',
        fontsize=16, ha='center', va='center', fontweight='bold', color='#000000')
draw_arrow(ax, mid_x - 2.0, y_p2 - 0.15, y_c1 + cell_h + 0.15)
draw_arrow(ax, mid_x + 2.0, y_p2 - 0.15, y_c1 + cell_h + 0.15)

draw_chromosome(ax, x0, y_c1, c1, c1_colors, 'Child 1', '#000000')
draw_chromosome(ax, x0, y_c2, c2, c2_colors, 'Child 2', '#000000')

setup_ax(ax, '(b) Single-Point Crossover',
         (-3.0, x0 + N * cell_w + 0.8), (y_c2 - 1.0, y_p1 + cell_h + 1.8))


# ══════════════════════════════════════════════════════════════
# (c) ARITHMETIC CROSSOVER
# ══════════════════════════════════════════════════════════════
ax = axes[2]

N_c = 8  # fewer genes so values fit
cell_w_c = 0.95  # wider cells

alpha_val = 0.6
p1_v = np.array([0.8, 0.3, 0.9, 0.1, 0.6, 0.4, 0.7, 0.2])
p2_v = np.array([0.2, 0.7, 0.4, 0.8, 0.1, 0.9, 0.3, 0.6])
child_v = alpha_val * p1_v + (1 - alpha_val) * p2_v

p1_strs = [f'{v:.1f}' for v in p1_v]
p2_strs = [f'{v:.1f}' for v in p2_v]
child_strs = [f'{v:.2f}' for v in child_v]

def blend_hex(c1_hex, c2_hex, a):
    c1 = np.array([int(c1_hex[i:i+2], 16) for i in (1, 3, 5)]) / 255
    c2 = np.array([int(c2_hex[i:i+2], 16) for i in (1, 3, 5)]) / 255
    b = a * c1 + (1 - a) * c2
    return '#{:02x}{:02x}{:02x}'.format(int(b[0]*255), int(b[1]*255), int(b[2]*255))

blend_c = blend_hex(P1_COLOR, P2_COLOR, alpha_val)

y_p1 = 6.0
y_p2 = 4.5
y_form = 3.0
y_child = 1.0

# Draw Parent 1
for i in range(N_c):
    rect = patches.FancyBboxPatch(
        (x0 + i * cell_w_c, y_p1), cell_w_c - 0.06, cell_h,
        boxstyle="round,pad=0.03",
        facecolor=P1_COLOR, edgecolor='#000000', linewidth=1.8, zorder=3)
    ax.add_patch(rect)
    ax.text(x0 + i * cell_w_c + (cell_w_c - 0.06) / 2, y_p1 + cell_h / 2,
            p1_strs[i], fontsize=14, ha='center', va='center',
            fontweight='bold', color='white', zorder=4)
ax.text(x0 - 0.35, y_p1 + cell_h / 2, 'Parent 1', fontsize=16,
        ha='right', va='center', fontweight='bold', color=P1_COLOR)

# Draw Parent 2
for i in range(N_c):
    rect = patches.FancyBboxPatch(
        (x0 + i * cell_w_c, y_p2), cell_w_c - 0.06, cell_h,
        boxstyle="round,pad=0.03",
        facecolor=P2_COLOR, edgecolor='#000000', linewidth=1.8, zorder=3)
    ax.add_patch(rect)
    ax.text(x0 + i * cell_w_c + (cell_w_c - 0.06) / 2, y_p2 + cell_h / 2,
            p2_strs[i], fontsize=14, ha='center', va='center',
            fontweight='bold', color='white', zorder=4)
ax.text(x0 - 0.35, y_p2 + cell_h / 2, 'Parent 2', fontsize=16,
        ha='right', va='center', fontweight='bold', color=P2_COLOR)

# Formula
mid_x_c = x0 + N_c * cell_w_c / 2
ax.text(mid_x_c - 0.3, y_form + 0.3,
        'Child = α · P₁ + (1−α) · P₂    (α = 0.6)',
        fontsize=16, ha='center', va='center', fontweight='bold', color='#000000',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#F0F0F0',
                  edgecolor='#000000', linewidth=2.0))

# Draw Child
for i in range(N_c):
    rect = patches.FancyBboxPatch(
        (x0 + i * cell_w_c, y_child), cell_w_c - 0.06, cell_h,
        boxstyle="round,pad=0.03",
        facecolor=blend_c, edgecolor='#000000', linewidth=1.8, zorder=3)
    ax.add_patch(rect)
    ax.text(x0 + i * cell_w_c + (cell_w_c - 0.06) / 2, y_child + cell_h / 2,
            child_strs[i], fontsize=12, ha='center', va='center',
            fontweight='bold', color='white', zorder=4)
ax.text(x0 - 0.35, y_child + cell_h / 2, 'Child', fontsize=16,
        ha='right', va='center', fontweight='bold', color='#000000')

draw_arrow(ax, mid_x_c, y_p2 - 0.15, y_form + 0.75)
draw_arrow(ax, mid_x_c, y_form - 0.1, y_child + cell_h + 0.15)

# Legend
ly = y_child - 0.65
for cx, clr, lbl in [(x0 + 1.0, P1_COLOR, 'P₁'),
                      (x0 + 2.8, P2_COLOR, 'P₂'),
                      (x0 + 4.6, blend_c, 'Blend')]:
    ax.add_patch(patches.Rectangle((cx, ly - 0.18), 0.45, 0.36,
                 facecolor=clr, edgecolor='#000000', linewidth=1.2))
    ax.text(cx + 0.65, ly, lbl, fontsize=14, va='center', fontweight='bold')

setup_ax(ax, '(c) Arithmetic Crossover',
         (-3.0, x0 + N_c * cell_w_c + 1.5), (y_child - 1.5, y_p1 + cell_h + 1.2))

import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Save ──────────────────────────────────────────────────────
plt.tight_layout()
fig.savefig(os.path.join(_SCRIPT_DIR, 'figure3_crossover_operators.png'),
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig.savefig(os.path.join(_SCRIPT_DIR, 'figure3_crossover_operators.pdf'),
            bbox_inches='tight', facecolor='white', pad_inches=0.3)
print("Saved figure3_crossover_operators.png and .pdf")

