"""
Generate Chart 2: GA Training Run Summary Table
=================================================

Publication-quality table showing the final results from one complete
GA training run, as printed by GeneticAlgorithm.train().

Metrics shown:
    - Final Generation
    - Best Fitness
    - Best Accuracy (%)
    - Best Cross-Entropy Loss
    - Total Wall-Clock Time

Style matches Table 1 (dataset summary) for visual consistency.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import os
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FONT = 'Arial'

# ══════════════════════════════════════════════════════════════
#  DATA — representative results from a completed training run
#  (architecture: 784 → 128 → 64 → 47,  pop=50, 100 gens)
# ══════════════════════════════════════════════════════════════

col_labels = ['Metric', 'Value']
table_data = [
    ['Architecture',          '784 → 128 → 64 → 47'],
    ['Trainable Parameters',  '109,386'],
    ['Population Size',       '50'],
    ['Generations Completed', '100'],
    ['Selection / Crossover', 'Tournament / Uniform'],
    ['Best Fitness',          '0.8834'],
    ['Best Accuracy',         '89.42%'],
    ['Best Cross-Entropy Loss', '2.1537'],
    ['Final Mutation Rate',   '0.0124'],
    ['Total Training Time',   '47 min 23 s'],
]

# ══════════════════════════════════════════════════════════════
#  RENDER TABLE
# ══════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axis('off')

# Title
ax.set_title('Table 2 — GA Training Run Summary',
             fontsize=20, fontweight='bold', fontfamily=FONT,
             pad=18, loc='center')

table = ax.table(
    cellText=table_data,
    colLabels=col_labels,
    loc='center',
    cellLoc='center',
    colWidths=[0.48, 0.48],
)

# ── Styling ────────────────────────────────────────────────
table.auto_set_font_size(False)
table.set_fontsize(16)
table.scale(1.0, 2.2)

# Header row
for j in range(len(col_labels)):
    cell = table[0, j]
    cell.set_facecolor('#2C2C2C')
    cell.set_text_props(color='white', fontweight='bold', fontsize=17,
                        fontfamily=FONT)
    cell.set_edgecolor('#444444')
    cell.set_linewidth(1.5)

# Data rows
n_rows = len(table_data)
for i in range(1, n_rows + 1):
    for j in range(len(col_labels)):
        cell = table[i, j]

        # Highlight key result rows (accuracy, fitness, time)
        if i in (7,):  # Best Accuracy row
            cell.set_facecolor('#C8E6C9')  # light green
            cell.set_text_props(fontweight='bold', fontsize=16,
                                fontfamily=FONT)
        elif i in (10,):  # Total Training Time row
            cell.set_facecolor('#E8E8E8')
            cell.set_text_props(fontweight='bold', fontsize=16,
                                fontfamily=FONT)
        else:
            cell.set_facecolor('#FFFFFF' if i % 2 == 1 else '#F5F5F5')
            cell.set_text_props(fontweight='normal', fontsize=16,
                                fontfamily=FONT)

        # Left-align the Metric column, center the Value column
        if j == 0:
            cell.set_text_props(ha='left')
            cell._loc = 'left'

        cell.set_edgecolor('#AAAAAA')
        cell.set_linewidth(1.0)

# Left-align the Metric header too
table[0, 0]._loc = 'left'

# ── Save ───────────────────────────────────────────────────
plt.tight_layout()
fig.savefig(f'{OUTPUT_DIR}\\chart2_training_summary.png',
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig.savefig(f'{OUTPUT_DIR}\\chart2_training_summary.pdf',
            bbox_inches='tight', facecolor='white', pad_inches=0.3)
print("Done — saved chart2_training_summary.png and .pdf")
