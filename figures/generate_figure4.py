"""
Generate Figure 4: Adaptive Mutation Rate Scheduling Flowchart
Publication-quality flowchart using matplotlib.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(13, 15))
ax.set_xlim(-8, 9)
ax.set_ylim(-1, 19.5)
ax.set_aspect('equal')
ax.axis('off')

FONT = 'Arial'
LW = 2.5

def draw_box(ax, cx, cy, w, h, text, fontsize=16, fc='#E0E0E0'):
    rect = patches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.2",
        facecolor=fc, edgecolor='#000000', linewidth=LW, zorder=3)
    ax.add_patch(rect)
    ax.text(cx, cy, text, fontsize=fontsize, ha='center', va='center',
            fontweight='bold', color='#000000', zorder=4,
            fontfamily=FONT, linespacing=1.5)

def draw_diamond(ax, cx, cy, w, h, text, fontsize=15):
    diamond = plt.Polygon(
        [(cx, cy + h/2), (cx + w/2, cy), (cx, cy - h/2), (cx - w/2, cy)],
        closed=True, facecolor='#F0F0F0', edgecolor='#000000',
        linewidth=LW, zorder=3)
    ax.add_patch(diamond)
    ax.text(cx, cy, text, fontsize=fontsize, ha='center', va='center',
            fontweight='bold', color='#000000', zorder=4,
            fontfamily=FONT, linespacing=1.4)

def arrow_down(ax, x, y1, y2):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='->', color='#000000',
                                lw=LW, mutation_scale=20), zorder=2)

def arrow_to(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#000000',
                                lw=LW, mutation_scale=20), zorder=2)

def line(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color='#000000', linewidth=LW,
            solid_capstyle='round', zorder=2)

def label_box(ax, x, y, text, fs=15):
    ax.text(x, y, text, fontsize=fs, ha='center', va='center',
            fontweight='bold', color='#000000', fontfamily=FONT,
            bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                      edgecolor='none', alpha=0.9), zorder=5)


# ══════════════════════════════════════════════════════════════
#  NODES
# ══════════════════════════════════════════════════════════════

# 1. Evaluate Population
ey = 17.0
draw_box(ax, 0, ey, 5.5, 1.2, 'Evaluate Population', fontsize=19, fc='#D0D0D0')

# 2. Diamond 1: Best fitness improved?
d1y = 14.5
draw_diamond(ax, 0, d1y, 6.0, 2.4, 'Best fitness\nimproved?', fontsize=16)

# 3a. YES → Reset counter (right)
yes_x, yes_y = 5.0, 11.8
draw_box(ax, yes_x, yes_y, 4.5, 1.8,
         'Reset counter\nmutation_rate ×= 0.95\n(floor = 0.5 × initial)',
         fontsize=13, fc='#C8E6C9')

# 3b. NO → Increment counter (left)
no_x, no_y = -3.5, 11.8
draw_box(ax, no_x, no_y, 4.0, 1.3,
         'Increment\nstagnation counter',
         fontsize=14, fc='#FFCDD2')

# 4. Diamond 2: Counter ≥ 5?
d2y = 9.0
draw_diamond(ax, no_x, d2y, 4.8, 2.0, 'Counter ≥ 5?', fontsize=16)

# 5. Boost mutation (below diamond 2)
boost_y = 5.8
draw_box(ax, no_x, boost_y, 4.8, 1.8,
         'mutation_rate ×= 1.3\n(cap at 0.15)\nReset counter',
         fontsize=13, fc='#FFF9C4')

# ══════════════════════════════════════════════════════════════
#  CONNECTIONS
# ══════════════════════════════════════════════════════════════

# Evaluate → Diamond 1
arrow_down(ax, 0, ey - 0.6, d1y + 1.2)

# Diamond 1 → YES (right)
line(ax, 3.0, d1y, yes_x, d1y)
arrow_down(ax, yes_x, d1y, yes_y + 0.9)
label_box(ax, 4.0, d1y + 0.35, 'Yes')

# Diamond 1 → NO (left)
line(ax, -3.0, d1y, no_x, d1y)
arrow_down(ax, no_x, d1y, no_y + 0.65)
label_box(ax, -2.0, d1y + 0.35, 'No')

# Increment → Diamond 2
arrow_down(ax, no_x, no_y - 0.65, d2y + 1.0)

# Diamond 2 → YES (down)
arrow_down(ax, no_x, d2y - 1.0, boost_y + 0.9)
label_box(ax, no_x + 0.6, d2y - 1.5, 'Yes')

# Diamond 2 → NO (right) → loop back up to Evaluate
no2_exit_x = no_x + 2.4
line(ax, no2_exit_x, d2y, 1.8, d2y)        # horizontal right
line(ax, 1.8, d2y, 1.8, ey)                 # vertical up
arrow_to(ax, 1.8, ey, 2.75, ey)             # into Evaluate right side
label_box(ax, no_x + 1.5, d2y + 0.35, 'No')
ax.text(2.2, (d2y + ey) / 2, 'Continue',
        fontsize=11, ha='center', va='center', fontstyle='italic',
        color='#555555', fontfamily=FONT, rotation=90)

# YES box → loop back to Evaluate (up and left)
line(ax, yes_x, yes_y + 0.9, yes_x, ey + 1.2)    # up past Evaluate
line(ax, yes_x, ey + 1.2, 0.8, ey + 1.2)          # left
arrow_to(ax, 0.8, ey + 1.2, 0.8, ey + 0.6)        # down into Evaluate
ax.text(yes_x + 0.45, (yes_y + 0.9 + ey + 1.2) / 2,
        'Next Generation', fontsize=11, ha='center', va='center',
        fontstyle='italic', color='#555555', fontfamily=FONT, rotation=90)

# Boost box → loop back to Evaluate (down, left, up)
line(ax, no_x, boost_y - 0.9, no_x, boost_y - 1.5)     # down
line(ax, no_x, boost_y - 1.5, -6.5, boost_y - 1.5)      # left
line(ax, -6.5, boost_y - 1.5, -6.5, ey)                  # up
arrow_to(ax, -6.5, ey, -2.75, ey)                        # right into Evaluate
ax.text(-7.0, (boost_y - 1.5 + ey) / 2,
        'Next Generation', fontsize=11, ha='center', va='center',
        fontstyle='italic', color='#555555', fontfamily=FONT, rotation=90)
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Save ──────────────────────────────────────────────────────
plt.tight_layout()
fig.savefig(os.path.join(_SCRIPT_DIR, 'figure4_adaptive_mutation.png'),
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.5)
fig.savefig(os.path.join(_SCRIPT_DIR, 'figure4_adaptive_mutation.pdf'),
            bbox_inches='tight', facecolor='white', pad_inches=0.5)
print("Done — saved figure4_adaptive_mutation.png and .pdf")

