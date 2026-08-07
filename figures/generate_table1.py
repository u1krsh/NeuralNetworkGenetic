"""
Generate Table 1: EMNIST Balanced Dataset Summary
Publication-quality table for research paper.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(8, 3))
ax.axis('off')

# ── Table data ─────────────────────────────────────────────
col_labels = ['Split', 'Samples', 'Input dim.', 'Classes']
table_data = [
    ['Training',  '112,800', '784', '47'],
    ['Test',      '18,800',  '784', '47'],
    ['Total',     '131,600', '784', '47'],
]

table = ax.table(
    cellText=table_data,
    colLabels=col_labels,
    loc='center',
    cellLoc='center',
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
                        fontfamily='Arial')
    cell.set_edgecolor('#444444')
    cell.set_linewidth(1.5)

# Data rows
for i in range(1, len(table_data) + 1):
    for j in range(len(col_labels)):
        cell = table[i, j]
        if i == len(table_data):  # Total row
            cell.set_facecolor('#E8E8E8')
            cell.set_text_props(fontweight='bold', fontsize=16,
                                fontfamily='Arial')
        else:
            cell.set_facecolor('#FFFFFF' if i % 2 == 1 else '#F5F5F5')
            cell.set_text_props(fontweight='normal', fontsize=16,
                                fontfamily='Arial')
        cell.set_edgecolor('#AAAAAA')
        cell.set_linewidth(1.0)

import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Save ───────────────────────────────────────────────────
plt.tight_layout()
fig.savefig(os.path.join(_SCRIPT_DIR, 'table1_dataset_summary.png'),
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig.savefig(os.path.join(_SCRIPT_DIR, 'table1_dataset_summary.pdf'),
            bbox_inches='tight', facecolor='white', pad_inches=0.3)
print("Done — saved table1_dataset_summary.png and .pdf")

