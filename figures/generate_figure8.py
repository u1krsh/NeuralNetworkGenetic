"""
Generate Figure 8: Handwriting Verification Pipeline Diagram
=============================================================

Compact landscape layout designed to fit within a research paper page.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

import os
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FONT = 'Arial'
LW = 2.0

# Landscape layout — wide and short for paper fit
fig, ax = plt.subplots(1, 1, figsize=(16, 11))
ax.set_xlim(-1, 33)
ax.set_ylim(-1, 23)
ax.set_aspect('equal')
ax.axis('off')
fig.patch.set_facecolor('white')


# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════

def draw_box(cx, cy, w, h, text, fontsize=14, fc='#E8E8E8',
             ec='#333333', text_color='#000000', bold=True, lsp=1.35):
    rect = patches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.25",
        facecolor=fc, edgecolor=ec, linewidth=LW, zorder=3)
    ax.add_patch(rect)
    fw = 'bold' if bold else 'normal'
    ax.text(cx, cy, text, fontsize=fontsize, ha='center', va='center',
            fontweight=fw, color=text_color, zorder=4,
            fontfamily=FONT, linespacing=lsp)


def draw_diamond(cx, cy, w, h, text, fontsize=16, fc='#FFF9C4'):
    diamond = plt.Polygon(
        [(cx, cy + h/2), (cx + w/2, cy), (cx, cy - h/2), (cx - w/2, cy)],
        closed=True, facecolor=fc, edgecolor='#333333',
        linewidth=LW, zorder=3)
    ax.add_patch(diamond)
    ax.text(cx, cy, text, fontsize=fontsize, ha='center', va='center',
            fontweight='bold', color='#000000', zorder=4, fontfamily=FONT)


def arrow(x1, y1, x2, y2, color='#333333'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=LW, mutation_scale=18), zorder=2)


def line(x1, y1, x2, y2, color='#333333'):
    ax.plot([x1, x2], [y1, y2], color=color, linewidth=LW,
            solid_capstyle='round', zorder=2)


def label(x, y, text, fontsize=12, color='#555555', ha='center', bold=False):
    fw = 'bold' if bold else 'normal'
    ax.text(x, y, text, fontsize=fontsize, ha=ha, va='center',
            fontweight=fw, color=color, fontfamily=FONT, zorder=5)


# ══════════════════════════════════════════════════════════════
#  LAYOUT — Three-column design
#
#  Left column (track A):   Sample A -> Preprocess -> NN -> Extract -> Feature A
#  Right column (track B):  Sample B -> Preprocess -> NN -> Extract -> Feature B
#  Center-bottom:           combined_similarity -> threshold -> result
#
#  Rows flow top-to-bottom, compact spacing
# ══════════════════════════════════════════════════════════════

# Horizontal positions
left_x  = 6.5
right_x = 25.5
mid_x   = 16.0

# Vertical rows (top to bottom)
y_row1 = 21.0   # Input samples
y_row2 = 18.0   # Preprocess
y_row3 = 14.5   # NN (shared wide box)
y_row4 = 11.0   # Hidden extraction
y_row5 = 8.0    # Feature vectors
y_row6 = 4.5    # Similarity box
y_row7 = 1.2    # Threshold + results

# Box dimensions
bw = 8.5   # box width
bh = 1.6   # box height


# ══════════════════════════════════════════════════════════════
#  TITLE
# ══════════════════════════════════════════════════════════════

ax.text(mid_x, 22.5, 'Figure 8 — Handwriting Verification Pipeline',
        fontsize=22, fontweight='bold', ha='center', va='center',
        fontfamily=FONT, color='#1a1a1a')


# ══════════════════════════════════════════════════════════════
#  ROW 1: INPUT SAMPLES
# ══════════════════════════════════════════════════════════════

draw_box(left_x, y_row1, bw, bh,
         'Sample A  (Enrolled)',
         fontsize=16, fc='#BBDEFB', ec='#1565C0')

draw_box(right_x, y_row1, bw, bh,
         'Sample B  (New)',
         fontsize=16, fc='#BBDEFB', ec='#1565C0')


# ══════════════════════════════════════════════════════════════
#  ROW 2: PREPROCESS
# ══════════════════════════════════════════════════════════════

draw_box(left_x, y_row2, bw, bh,
         'Preprocess  ->  28 x 28',
         fontsize=14, fc='#E0E0E0')

draw_box(right_x, y_row2, bw, bh,
         'Preprocess  ->  28 x 28',
         fontsize=14, fc='#E0E0E0')

arrow(left_x,  y_row1 - bh/2, left_x,  y_row2 + bh/2)
arrow(right_x, y_row1 - bh/2, right_x, y_row2 + bh/2)


# ══════════════════════════════════════════════════════════════
#  ROW 3: NEURAL NETWORK  (wide shared box)
# ══════════════════════════════════════════════════════════════

nn_w = 27.0
nn_h = 2.4

draw_box(mid_x, y_row3, nn_w, nn_h,
         'Neural Network:  784 -> 128 -> 64 -> 47   |   Forward Pass with ReLU',
         fontsize=16, fc='#E8EAF6', ec='#283593')

arrow(left_x,  y_row2 - bh/2, left_x,  y_row3 + nn_h/2)
arrow(right_x, y_row2 - bh/2, right_x, y_row3 + nn_h/2)

# Input dim labels
label(left_x  - 2.5, (y_row2 - bh/2 + y_row3 + nn_h/2) / 2,
      '784-d', fontsize=12, color='#283593')
label(right_x + 2.5, (y_row2 - bh/2 + y_row3 + nn_h/2) / 2,
      '784-d', fontsize=12, color='#283593')


# ══════════════════════════════════════════════════════════════
#  ROW 4: HIDDEN LAYER EXTRACTION
# ══════════════════════════════════════════════════════════════

draw_box(left_x, y_row4, bw, 2.0,
         'Extract Hidden Activations\n128-dim  +  64-dim',
         fontsize=14, fc='#C8E6C9', ec='#2E7D32')

draw_box(right_x, y_row4, bw, 2.0,
         'Extract Hidden Activations\n128-dim  +  64-dim',
         fontsize=14, fc='#C8E6C9', ec='#2E7D32')

arrow(left_x,  y_row3 - nn_h/2, left_x,  y_row4 + 1.0)
arrow(right_x, y_row3 - nn_h/2, right_x, y_row4 + 1.0)

label(mid_x, y_row3 - nn_h/2 - 0.5,
      'branch off hidden layer activations',
      fontsize=13, color='#2E7D32', bold=True)


# ══════════════════════════════════════════════════════════════
#  ROW 5: FEATURE VECTORS  (192-dim)
# ══════════════════════════════════════════════════════════════

draw_box(left_x, y_row5, bw, bh,
         'Feature Vector A   (192-dim)',
         fontsize=15, fc='#FFF9C4', ec='#F57F17')

draw_box(right_x, y_row5, bw, bh,
         'Feature Vector B   (192-dim)',
         fontsize=15, fc='#FFF9C4', ec='#F57F17')

arrow(left_x,  y_row4 - 1.0, left_x,  y_row5 + bh/2)
arrow(right_x, y_row4 - 1.0, right_x, y_row5 + bh/2)

label(left_x,  y_row4 - 1.35, 'concat(h1, h2)', fontsize=12, color='#F57F17')
label(right_x, y_row4 - 1.35, 'concat(h1, h2)', fontsize=12, color='#F57F17')


# ══════════════════════════════════════════════════════════════
#  ROW 6: COMBINED SIMILARITY  (wide center box)
# ══════════════════════════════════════════════════════════════

sim_w = 22.0
sim_h = 3.2

draw_box(mid_x, y_row6, sim_w, sim_h, '',
         fontsize=1, fc='#F3E5F5', ec='#6A1B9A')

# Function name header
ax.text(mid_x, y_row6 + 1.15,
        'combined_similarity( A,  B )',
        fontsize=18, ha='center', va='center',
        fontweight='bold', fontfamily='Courier New',
        color='#4A148C', zorder=5)

# Formulas — two columns: formula left, weight right
formula_left = mid_x - 2.0
weight_right = mid_x + 7.5

ax.text(formula_left, y_row6 + 0.0,
        'cos_sim  =  cos( A, B )',
        fontsize=15, ha='center', va='center',
        fontfamily=FONT, color='#333333', zorder=5)
ax.text(weight_right, y_row6 + 0.0,
        'weight 0.7',
        fontsize=14, ha='center', va='center',
        fontweight='bold', fontfamily=FONT, color='#6A1B9A', zorder=5)

ax.text(formula_left, y_row6 - 0.85,
        'euc_sim  =  1 / (1 + || A - B ||)',
        fontsize=15, ha='center', va='center',
        fontfamily=FONT, color='#333333', zorder=5)
ax.text(weight_right, y_row6 - 0.85,
        'weight 0.3',
        fontsize=14, ha='center', va='center',
        fontweight='bold', fontfamily=FONT, color='#6A1B9A', zorder=5)

# Separator line
line(mid_x - sim_w/2 + 1.5, y_row6 - 0.42, mid_x + sim_w/2 - 1.5, y_row6 - 0.42,
     color='#CCBBDD')

# Converging arrows from feature vectors into similarity box
line(left_x,  y_row5 - bh/2, left_x,  y_row6 + sim_h/2 + 0.5)
arrow(left_x, y_row6 + sim_h/2 + 0.5, mid_x - sim_w/2 + 1.0, y_row6 + sim_h/2)

line(right_x,  y_row5 - bh/2, right_x, y_row6 + sim_h/2 + 0.5)
arrow(right_x, y_row6 + sim_h/2 + 0.5, mid_x + sim_w/2 - 1.0, y_row6 + sim_h/2)


# ══════════════════════════════════════════════════════════════
#  ROW 7: THRESHOLD + RESULTS  (horizontal layout)
# ══════════════════════════════════════════════════════════════

# Diamond in center
draw_diamond(mid_x, y_row7, 6.0, 2.5,
             'score >= 0.65 ?', fontsize=16, fc='#FFF9C4')

arrow(mid_x, y_row6 - sim_h/2, mid_x, y_row7 + 1.25)

# Combined formula output label
ax.text(mid_x, y_row6 - sim_h/2 - 0.4,
        'combined = 0.7 x cos_sim + 0.3 x euc_sim',
        fontsize=13, ha='center', va='center',
        fontweight='bold', fontfamily=FONT, color='#4A148C', zorder=5)

# MATCH (left of diamond)
draw_box(mid_x - 9.5, y_row7, 5.0, 1.8,
         'MATCH\nSame Writer',
         fontsize=16, fc='#C8E6C9', ec='#2E7D32')

line(mid_x - 3.0, y_row7, mid_x - 7.0, y_row7)
arrow(mid_x - 7.0, y_row7, mid_x - 7.0, y_row7)  # just a dot essentially
label(mid_x - 5.0, y_row7 + 0.5, 'Yes', fontsize=15, color='#2E7D32', bold=True)

# NO MATCH (right of diamond)
draw_box(mid_x + 9.5, y_row7, 5.0, 1.8,
         'NO MATCH\nDifferent Writer',
         fontsize=16, fc='#FFCDD2', ec='#C62828')

line(mid_x + 3.0, y_row7, mid_x + 7.0, y_row7)
arrow(mid_x + 7.0, y_row7, mid_x + 7.0, y_row7)
label(mid_x + 5.0, y_row7 + 0.5, 'No', fontsize=15, color='#C62828', bold=True)


# ══════════════════════════════════════════════════════════════
#  SAVE
# ══════════════════════════════════════════════════════════════

plt.tight_layout()
fig.savefig(f'{OUTPUT_DIR}\\figure8_verification_pipeline.png',
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.4)
fig.savefig(f'{OUTPUT_DIR}\\figure8_verification_pipeline.pdf',
            bbox_inches='tight', facecolor='white', pad_inches=0.4)
print("Done -- saved figure8_verification_pipeline.png and .pdf")
