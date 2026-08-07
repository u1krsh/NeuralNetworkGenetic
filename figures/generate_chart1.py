"""
Generate Chart 1: EMNIST Balanced — Per-Class Sample Distribution
Bar chart showing sample counts for all 47 classes in the training split.
Publication-quality for research paper.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ── EMNIST Balanced class mapping (47 classes) ──────────────
chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
class_labels = list(chars)
num_classes = len(class_labels)  # 47

# EMNIST Balanced is designed to be perfectly balanced:
# 112,800 training samples / 47 classes = 2,400 per class
samples_per_class = np.full(num_classes, 2400)

# ── Color scheme ────────────────────────────────────────────
colors = []
for i, ch in enumerate(class_labels):
    if ch.isdigit():
        colors.append('#2196F3')    # Blue — Digits 0-9
    elif ch.isupper():
        colors.append('#4CAF50')    # Green — Uppercase A-Z
    else:
        colors.append('#FF9800')    # Orange — Lowercase subset

# ── Figure ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18, 7))

x = np.arange(num_classes)
bars = ax.bar(x, samples_per_class, width=0.72, color=colors,
              edgecolor='#333333', linewidth=0.8, zorder=3)

# ── Axis styling ────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(class_labels, fontsize=13, fontweight='bold',
                   fontfamily='monospace')
ax.set_xlabel('Class Label', fontsize=18, fontweight='bold',
              fontfamily='Arial', labelpad=12)
ax.set_ylabel('Number of Training Samples', fontsize=18, fontweight='bold',
              fontfamily='Arial', labelpad=12)

ax.set_ylim(0, 3200)
ax.set_xlim(-0.8, num_classes - 0.2)
ax.tick_params(axis='y', labelsize=14)

# Horizontal reference line at 2400
ax.axhline(y=2400, color='#D32F2F', linewidth=2.0, linestyle='--',
           zorder=2, alpha=0.7)
ax.text(num_classes - 1.5, 2500, '2,400 per class',
        fontsize=14, color='#D32F2F', fontweight='bold',
        fontfamily='Arial', ha='right', va='bottom')

# Grid
ax.yaxis.grid(True, alpha=0.25, color='#888888', linewidth=0.8)
ax.set_axisbelow(True)

# Remove top/right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)

# ── Legend ──────────────────────────────────────────────────
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2196F3', edgecolor='#333', label='Digits (0–9)'),
    Patch(facecolor='#4CAF50', edgecolor='#333', label='Uppercase (A–Z)'),
    Patch(facecolor='#FF9800', edgecolor='#333', label='Lowercase subset (a,b,d,e,f,g,h,n,q,r,t)')
]
ax.legend(handles=legend_elements, fontsize=14, loc='upper left',
          framealpha=0.95, edgecolor='#CCCCCC', fancybox=True,
          borderpad=0.8)

# ── Bracket annotations for groups ─────────────────────────
# Use figure-level text below the x-axis
for start, end, label, color in [
    (0, 9, '10 Digits', '#2196F3'),
    (10, 35, '26 Uppercase Letters', '#4CAF50'),
    (36, 46, '11 Lowercase', '#FF9800'),
]:
    mid = (start + end) / 2
    y_line = -280
    y_text = -480
    ax.plot([start, end], [y_line, y_line], color=color, lw=3,
            clip_on=False, zorder=10)
    ax.plot([start, start], [y_line, y_line + 80], color=color, lw=3,
            clip_on=False, zorder=10)
    ax.plot([end, end], [y_line, y_line + 80], color=color, lw=3,
            clip_on=False, zorder=10)
    ax.text(mid, y_text, label, fontsize=13, ha='center', va='top',
            fontweight='bold', color=color, fontfamily='Arial',
            clip_on=False)

# ── Summary annotation ─────────────────────────────────────
summary = (
    'EMNIST Balanced Dataset\n'
    'Training: 112,800 samples  |  Test: 18,800 samples\n'
    '47 classes × 2,400 samples/class (perfectly balanced)'
)
ax.text(0.98, 0.97, summary, transform=ax.transAxes,
        fontsize=12, ha='right', va='top', fontfamily='Arial',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5',
                  edgecolor='#AAAAAA', linewidth=1.5),
        linespacing=1.6)

import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Save ───────────────────────────────────────────────────
plt.tight_layout()
fig.savefig(os.path.join(_SCRIPT_DIR, 'chart1_class_distribution.png'),
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.4)
fig.savefig(os.path.join(_SCRIPT_DIR, 'chart1_class_distribution.pdf'),
            bbox_inches='tight', facecolor='white', pad_inches=0.4)
print("Done — saved chart1_class_distribution.png and .pdf")

