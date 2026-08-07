"""
Generate Figure 5: Canvas-to-MNIST Preprocessing Pipeline Visualization
========================================================================

Produces a horizontal strip of five thumbnails showing the same drawn
digit at each preprocessing stage:
  (1) Raw canvas capture      — black strokes on white background
  (2) Grayscale + inverted    — white digit on black background
  (3) Cropped to bounding box — tight crop around digit pixels
  (4) Resized to 20×20        — aspect-ratio-preserving scale
  (5) Final 28×28 frame       — digit centered by center of mass

A synthetic digit "3" is drawn programmatically using PIL so no external
image files are needed.

Publication-quality output for the IEEE conference paper.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
FONT_FAMILY = 'Arial'
CANVAS_SIZE = 200          # Simulated drawing canvas (px)
import os
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ══════════════════════════════════════════════════════════════
#  STEP 0 — Synthesize a hand-drawn-style digit on a canvas
# ══════════════════════════════════════════════════════════════

def _bezier_points(control_pts, n=60):
    """Compute points along a cubic Bezier curve."""
    pts = np.array(control_pts, dtype=np.float64)
    t = np.linspace(0, 1, n).reshape(-1, 1)
    # De Casteljau for cubic
    curve = ((1-t)**3 * pts[0] +
             3*(1-t)**2*t * pts[1] +
             3*(1-t)*t**2 * pts[2] +
             t**3 * pts[3])
    return [(int(round(x)), int(round(y))) for x, y in curve]


def draw_synthetic_digit(size=CANVAS_SIZE):
    """
    Draw a digit '7' on a white canvas with black strokes,
    mimicking how a user would draw on the GUI canvas.
    The '7' has a clear horizontal top bar and a diagonal down-stroke.
    """
    img = Image.new('L', (size, size), color=255)   # white bg
    draw = ImageDraw.Draw(img)

    brush = max(8, size // 14)   # thick brush like the GUI canvas
    s = size  # shorthand

    # ── Top horizontal bar of the 7 ──
    # A slightly wavy line from upper-left to upper-right
    top_bar = _bezier_points([
        (s * 0.22, s * 0.22),
        (s * 0.40, s * 0.18),
        (s * 0.60, s * 0.20),
        (s * 0.78, s * 0.22),
    ], n=50)
    draw.line(top_bar, fill=0, width=brush, joint='curve')

    # ── Diagonal down-stroke ──
    # From the right end of the top bar, sweeping down-left
    diag = _bezier_points([
        (s * 0.78, s * 0.22),
        (s * 0.68, s * 0.42),
        (s * 0.52, s * 0.62),
        (s * 0.40, s * 0.82),
    ], n=60)
    draw.line(diag, fill=0, width=brush, joint='curve')

    return img


# ══════════════════════════════════════════════════════════════
#  PIPELINE — reproduce each preprocessing step as an image
# ══════════════════════════════════════════════════════════════

def find_bounding_box(arr, threshold=20):
    """Return (top, bottom, left, right) or None."""
    rows = np.where(np.any(arr > threshold, axis=1))[0]
    cols = np.where(np.any(arr > threshold, axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return rows[0], rows[-1], cols[0], cols[-1]


def resize_preserve_aspect(arr, target=20):
    """Resize cropped digit to fit inside target×target, preserving AR."""
    h, w = arr.shape
    scale = target / max(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    pil = Image.fromarray(arr.astype(np.uint8))
    return np.array(pil.resize((new_w, new_h), Image.LANCZOS), dtype=np.float32)


def center_by_mass(arr, frame=28):
    """Place the digit in a frame×frame canvas, centered on center of mass."""
    canvas = np.zeros((frame, frame), dtype=np.float32)
    h, w = arr.shape
    total = np.sum(arr)
    if total > 0:
        rows_idx, cols_idx = np.indices(arr.shape)
        com_r = np.sum(rows_idx * arr) / total
        com_c = np.sum(cols_idx * arr) / total
        pr = int(round(frame / 2 - com_r))
        pc = int(round(frame / 2 - com_c))
    else:
        pr = (frame - h) // 2
        pc = (frame - w) // 2
    pr = max(0, min(pr, frame - h))
    pc = max(0, min(pc, frame - w))
    canvas[pr:pr + h, pc:pc + w] = arr
    return canvas


# Run the pipeline ---------------------------------------------------

raw_canvas = draw_synthetic_digit()          # PIL Image, mode 'L'

# Stage 1 — raw canvas (as the user sees it: black on white)
stage1 = raw_canvas.copy()

# Stage 2 — grayscale + inverted
stage2_pil = ImageOps.invert(raw_canvas)
stage2 = np.array(stage2_pil, dtype=np.float32)

# Stage 3 — crop to bounding box
bbox = find_bounding_box(stage2)
t, b, l, r = bbox
stage3 = stage2[t:b + 1, l:r + 1]

# Stage 4 — resize to 20×20 (aspect-preserving)
stage4 = resize_preserve_aspect(stage3, target=20)

# Stage 5 — center in 28×28 by center of mass
stage5 = center_by_mass(stage4, frame=28)

# Collect stages for plotting
stages = [
    (np.array(stage1), 'gray_r', '(1) Raw Canvas\nCapture'),
    (stage2,           'gray',   '(2) Grayscale\n+ Inverted'),
    (stage3,           'gray',   '(3) Cropped to\nBounding Box'),
    (stage4,           'gray',   '(4) Resized\nto 20×20'),
    (stage5,           'gray',   '(5) Final 28×28\nCentered by Mass'),
]

# ══════════════════════════════════════════════════════════════
#  RENDER THE FIGURE
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
fig.patch.set_facecolor('white')

for ax, (img, cmap, title) in zip(axes, stages):
    ax.imshow(img, cmap=cmap, interpolation='nearest', aspect='equal')
    ax.set_title(title, fontsize=18, fontweight='bold',
                 fontfamily=FONT_FAMILY, pad=12, linespacing=1.35)
    ax.axis('off')

    # Subtle border around each thumbnail
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('#888888')
        spine.set_linewidth(1.5)

    # Show pixel dimensions
    h, w = img.shape[:2]
    dim_text = f'{w}×{h}'
    ax.text(0.5, -0.05, dim_text, transform=ax.transAxes,
            fontsize=14, ha='center', va='top',
            fontfamily=FONT_FAMILY, color='#555555')

# Arrows between panels
for i in range(4):
    # Position: between axes[i] and axes[i+1]
    pos_right = axes[i].get_position()
    pos_left  = axes[i + 1].get_position()
    mid_x = (pos_right.x1 + pos_left.x0) / 2
    mid_y = (pos_right.y0 + pos_right.y1) / 2
    fig.text(mid_x, mid_y, '→', fontsize=30, ha='center', va='center',
             fontweight='bold', color='#333333', fontfamily=FONT_FAMILY)

plt.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.10, wspace=0.25)

# ── Save ──────────────────────────────────────────────────────
fig.savefig(f'{OUTPUT_DIR}\\figure5_preprocessing_pipeline.png',
            dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig.savefig(f'{OUTPUT_DIR}\\figure5_preprocessing_pipeline.pdf',
            bbox_inches='tight', facecolor='white', pad_inches=0.3)
print("Done — saved figure5_preprocessing_pipeline.png and .pdf")
