"""
preprocess.py — Canvas Drawing → MNIST Format Pipeline
========================================================

When the user draws a digit on the GUI canvas, this module converts
that drawing into a format that matches the original MNIST dataset
as closely as possible, for optimal prediction accuracy.

MNIST Formatting:
    - 28×28 pixel grayscale image
    - White digit on black background
    - Digit centered within a 20×20 bounding box
    - 4-pixel padding on each side → 28×28
    - Pixel values normalized to [0, 1]

Pipeline:
    1. Capture canvas as PIL Image
    2. Convert to grayscale (L mode)
    3. Invert colors (canvas: black on white → MNIST: white on black)
    4. Detect bounding box of non-zero pixels
    5. Crop to tight bounding box
    6. Resize to 20×20 (preserving aspect ratio)
    7. Paste centered into 28×28 blank canvas
    8. Normalize pixel values to [0, 1]
    9. Flatten to 784-element vector

Enhanced Accuracy Mode (TTA):
    - Generates multiple augmented versions of the input
    - Averaging predictions across augmentations greatly improves accuracy
"""

import numpy as np
from PIL import Image, ImageOps, ImageFilter
from typing import Optional, List


def preprocess_canvas_image(image: Image.Image) -> np.ndarray:
    """
    Convert a canvas drawing to MNIST-format input vector.

    Parameters
    ----------
    image : PIL.Image.Image
        Raw image captured from the drawing canvas.
        Expected: black brush strokes on white background.

    Returns
    -------
    np.ndarray, shape (784,)
        Preprocessed, normalized, flattened image ready for the neural network.
    """
    # ── Step 1: Convert to grayscale ──
    gray = image.convert('L')

    # ── Step 2: Invert colors ──
    # Canvas has black strokes on white background
    # MNIST has white digits on black background
    inverted = ImageOps.invert(gray)

    # ── Step 3: Convert to numpy for processing ──
    img_array = np.array(inverted, dtype=np.float32)

    # ── Step 4: Detect bounding box of drawn content ──
    bbox = _find_bounding_box(img_array)
    if bbox is None:
        # No drawing detected — return blank image
        return np.zeros(784, dtype=np.float32)

    top, bottom, left, right = bbox

    # ── Step 5: Crop to bounding box ──
    cropped = img_array[top:bottom + 1, left:right + 1]

    # ── Step 6: Resize to 20×20 preserving aspect ratio ──
    resized = _resize_preserve_aspect(cropped, target_size=20)

    # ── Step 7: Center in 28×28 with 4-pixel padding ──
    final = _center_in_frame(resized, frame_size=28)

    # ── Step 8: Normalize to [0, 1] ──
    # Pixel values are already in [0, 255] range
    normalized = final / 255.0

    # ── Step 9: Flatten to 784 ──
    flattened = normalized.flatten().astype(np.float32)

    return flattened


# ══════════════════════════════════════════════════════════════
#  TEST-TIME AUGMENTATION (TTA) — Accuracy Boosting Engine
# ══════════════════════════════════════════════════════════════

def generate_tta_augmentations(image: Image.Image,
                                num_augmentations: int = 24) -> List[np.ndarray]:
    """
    Generate multiple augmented versions of a canvas drawing for TTA.

    Test-Time Augmentation Strategy:
      1. Original image (1 version)
      2. Small translations: ±1px, ±2px in x/y (8 versions)
      3. Small rotations: ±3°, ±5°, ±8° (6 versions)
      4. Slight scale changes: 95%, 105% (2 versions)
      5. Gaussian blur variants: σ=0.3, 0.7 (2 versions)
      6. Slight shear transforms (2 versions)
      7. Combination augments (remaining)

    By averaging softmax predictions across all versions, the ensemble
    prediction becomes much more robust and accurate.

    Parameters
    ----------
    image : PIL.Image.Image
        Raw canvas image (black strokes on white background).
    num_augmentations : int
        Target number of augmented versions to generate (including original).

    Returns
    -------
    list of np.ndarray, each shape (784,)
        Preprocessed, normalized, flattened augmented images.
    """
    # Convert to grayscale and invert once
    gray = image.convert('L')
    inverted = ImageOps.invert(gray)
    img_array = np.array(inverted, dtype=np.float32)

    bbox = _find_bounding_box(img_array)
    if bbox is None:
        return [np.zeros(784, dtype=np.float32)]

    # Generate the base preprocessed image
    results = []

    # 1. Original
    base = _preprocess_from_array(img_array)
    results.append(base)

    # 2. Translations (±1px and ±2px in x and y)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-2, 0), (2, 0), (0, -2), (0, 2),
                   (-1, -1), (1, 1), (-1, 1), (1, -1)]:
        shifted = _shift_image(img_array, dx, dy)
        result = _preprocess_from_array(shifted)
        if np.max(result) > 0.01:
            results.append(result)

    # 3. Small rotations
    for angle in [-3, 3, -5, 5, -8, 8]:
        rotated = _rotate_image(inverted, angle)
        rot_array = np.array(rotated, dtype=np.float32)
        result = _preprocess_from_array(rot_array)
        if np.max(result) > 0.01:
            results.append(result)

    # 4. Scale changes
    for scale_factor in [0.92, 0.96, 1.04, 1.08]:
        scaled = _scale_image(inverted, scale_factor)
        sc_array = np.array(scaled, dtype=np.float32)
        result = _preprocess_from_array(sc_array)
        if np.max(result) > 0.01:
            results.append(result)

    # 5. Gaussian blur variants
    for sigma in [0.3, 0.6, 1.0]:
        blurred = inverted.filter(ImageFilter.GaussianBlur(radius=sigma))
        bl_array = np.array(blurred, dtype=np.float32)
        result = _preprocess_from_array(bl_array)
        if np.max(result) > 0.01:
            results.append(result)

    # 6. Slight erosion/dilation to simulate different pen thicknesses
    for mode in ['erode', 'dilate']:
        morphed = _morphological_transform(inverted, mode)
        m_array = np.array(morphed, dtype=np.float32)
        result = _preprocess_from_array(m_array)
        if np.max(result) > 0.01:
            results.append(result)

    # Trim to requested count if we generated too many
    if len(results) > num_augmentations:
        results = results[:num_augmentations]

    return results


def generate_tta_augmentations_from_vector(input_vector: np.ndarray,
                                            num_augmentations: int = 16) -> List[np.ndarray]:
    """
    Generate TTA augmentations directly from a 784-element preprocessed vector.

    This is used when we already have the preprocessed image (e.g., from
    preprocess_external_image) and want to generate augmented versions
    without access to the original PIL Image.

    Parameters
    ----------
    input_vector : np.ndarray, shape (784,)
        Preprocessed MNIST-format image.
    num_augmentations : int
        Number of augmented versions to generate.

    Returns
    -------
    list of np.ndarray, each shape (784,)
    """
    img_28 = input_vector.reshape(28, 28)
    results = [input_vector.copy()]

    # Small pixel shifts on the 28×28 grid
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (1, 1), (-1, 1), (1, -1)]:
        shifted = _shift_28x28(img_28, dx, dy)
        results.append(shifted.flatten().astype(np.float32))

    # Small rotations on the 28×28 grid
    for angle in [-3, 3, -5, 5]:
        pil_28 = Image.fromarray((img_28 * 255).astype(np.uint8), mode='L')
        rotated = pil_28.rotate(angle, fillcolor=0, resample=Image.BILINEAR)
        rot_arr = np.array(rotated, dtype=np.float32) / 255.0
        results.append(rot_arr.flatten().astype(np.float32))

    # Gaussian blur variants on the 28×28 grid
    for sigma in [0.4, 0.8]:
        pil_28 = Image.fromarray((img_28 * 255).astype(np.uint8), mode='L')
        blurred = pil_28.filter(ImageFilter.GaussianBlur(radius=sigma))
        bl_arr = np.array(blurred, dtype=np.float32) / 255.0
        results.append(bl_arr.flatten().astype(np.float32))

    # Trim to requested count
    if len(results) > num_augmentations:
        results = results[:num_augmentations]

    return results


def _preprocess_from_array(img_array: np.ndarray) -> np.ndarray:
    """
    Preprocess a grayscale inverted image array (white-on-black) to
    a 784-element MNIST-format vector.
    """
    bbox = _find_bounding_box(img_array)
    if bbox is None:
        return np.zeros(784, dtype=np.float32)

    top, bottom, left, right = bbox
    cropped = img_array[top:bottom + 1, left:right + 1]
    resized = _resize_preserve_aspect(cropped, target_size=20)
    final = _center_in_frame(resized, frame_size=28)
    normalized = final / 255.0

    # Contrast normalization: stretch to [0, 1] range
    max_val = np.max(normalized)
    if max_val > 0.01:
        normalized = normalized / max_val

    return normalized.flatten().astype(np.float32)


def _shift_image(img_array: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an image by (dx, dy) pixels, filling with zeros."""
    shifted = np.zeros_like(img_array)
    h, w = img_array.shape

    src_y_start = max(0, -dy)
    src_y_end = min(h, h - dy)
    src_x_start = max(0, -dx)
    src_x_end = min(w, w - dx)

    dst_y_start = max(0, dy)
    dst_y_end = min(h, h + dy)
    dst_x_start = max(0, dx)
    dst_x_end = min(w, w + dx)

    # Compute the actual slice sizes
    copy_h = min(src_y_end - src_y_start, dst_y_end - dst_y_start)
    copy_w = min(src_x_end - src_x_start, dst_x_end - dst_x_start)

    if copy_h > 0 and copy_w > 0:
        shifted[dst_y_start:dst_y_start + copy_h,
                dst_x_start:dst_x_start + copy_w] = \
            img_array[src_y_start:src_y_start + copy_h,
                      src_x_start:src_x_start + copy_w]

    return shifted


def _shift_28x28(img_28: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift a 28×28 normalized image by (dx, dy) pixels."""
    shifted = np.zeros_like(img_28)
    h, w = 28, 28

    src_y_start = max(0, -dy)
    src_y_end = min(h, h - dy)
    src_x_start = max(0, -dx)
    src_x_end = min(w, w - dx)

    dst_y_start = max(0, dy)
    dst_x_start = max(0, dx)

    copy_h = src_y_end - src_y_start
    copy_w = src_x_end - src_x_start

    if copy_h > 0 and copy_w > 0:
        shifted[dst_y_start:dst_y_start + copy_h,
                dst_x_start:dst_x_start + copy_w] = \
            img_28[src_y_start:src_y_start + copy_h,
                   src_x_start:src_x_start + copy_w]

    return shifted


def _rotate_image(pil_img: Image.Image, angle: float) -> Image.Image:
    """Rotate a PIL image by a small angle, keeping the same size."""
    return pil_img.rotate(angle, fillcolor=0, resample=Image.BILINEAR,
                          expand=False)


def _scale_image(pil_img: Image.Image, scale: float) -> Image.Image:
    """Scale a PIL image by a factor, centered, keeping the same size."""
    w, h = pil_img.size
    new_w = int(w * scale)
    new_h = int(h * scale)
    scaled = pil_img.resize((new_w, new_h), Image.LANCZOS)

    # Create new image of original size and paste centered
    result = Image.new('L', (w, h), 0)
    paste_x = (w - new_w) // 2
    paste_y = (h - new_h) // 2

    # Crop if scaled up
    if scale > 1.0:
        crop_x = (new_w - w) // 2
        crop_y = (new_h - h) // 2
        cropped = scaled.crop((crop_x, crop_y, crop_x + w, crop_y + h))
        result.paste(cropped, (0, 0))
    else:
        result.paste(scaled, (paste_x, paste_y))

    return result


def _morphological_transform(pil_img: Image.Image, mode: str) -> Image.Image:
    """
    Apply a slight morphological transform (erosion or dilation)
    to simulate different pen thicknesses.
    """
    if mode == 'erode':
        return pil_img.filter(ImageFilter.MinFilter(size=3))
    elif mode == 'dilate':
        return pil_img.filter(ImageFilter.MaxFilter(size=3))
    return pil_img




def _find_bounding_box(img_array: np.ndarray,
                       threshold: int = 20) -> Optional[tuple]:
    """
    Find the bounding box of non-background pixels.

    Parameters
    ----------
    img_array : np.ndarray, shape (H, W)
        Grayscale image array.
    threshold : int
        Minimum pixel value to consider as "drawn" content.
        Helps filter out noise / anti-aliasing artifacts.

    Returns
    -------
    (top, bottom, left, right) or None if image is blank.
    """
    # Find rows and columns with pixel values above threshold
    rows = np.where(np.any(img_array > threshold, axis=1))[0]
    cols = np.where(np.any(img_array > threshold, axis=0))[0]

    if len(rows) == 0 or len(cols) == 0:
        return None

    top = rows[0]
    bottom = rows[-1]
    left = cols[0]
    right = cols[-1]

    return top, bottom, left, right


def _resize_preserve_aspect(img_array: np.ndarray,
                            target_size: int = 20) -> np.ndarray:
    """
    Resize the cropped digit to fit within a target_size × target_size box
    while preserving the aspect ratio.

    The longer dimension is scaled to target_size, and the shorter
    dimension is scaled proportionally.

    Parameters
    ----------
    img_array : np.ndarray
        Cropped digit image.
    target_size : int
        Target dimension for the larger side.

    Returns
    -------
    np.ndarray, shape (h, w) where max(h, w) == target_size
    """
    h, w = img_array.shape

    if h == 0 or w == 0:
        return np.zeros((target_size, target_size), dtype=np.float32)

    # Calculate scale factor based on the larger dimension
    scale = target_size / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    # Use PIL for high-quality resizing with anti-aliasing
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    pil_resized = pil_img.resize((new_w, new_h), Image.LANCZOS)

    return np.array(pil_resized, dtype=np.float32)


def _center_in_frame(img_array: np.ndarray,
                     frame_size: int = 28) -> np.ndarray:
    """
    Center the digit image within a frame_size × frame_size canvas.

    The digit is placed at the center of mass position, mimicking
    how MNIST digits are centered.

    Parameters
    ----------
    img_array : np.ndarray
        Resized digit image (≤ frame_size in each dimension).
    frame_size : int
        Size of the output frame (28 for MNIST).

    Returns
    -------
    np.ndarray, shape (frame_size, frame_size)
    """
    frame = np.zeros((frame_size, frame_size), dtype=np.float32)

    h, w = img_array.shape

    # Calculate center-of-mass of the digit
    total_mass = np.sum(img_array)
    if total_mass > 0:
        # Center of mass (row, col)
        rows, cols = np.indices(img_array.shape)
        com_row = np.sum(rows * img_array) / total_mass
        com_col = np.sum(cols * img_array) / total_mass

        # We want the center of mass to be at the center of the frame
        # offset = frame_center - com_position - top_left_of_paste
        paste_row = int(round(frame_size / 2 - com_row))
        paste_col = int(round(frame_size / 2 - com_col))
    else:
        # Fallback: center geometrically
        paste_row = (frame_size - h) // 2
        paste_col = (frame_size - w) // 2

    # Clamp paste position to valid range
    paste_row = max(0, min(paste_row, frame_size - h))
    paste_col = max(0, min(paste_col, frame_size - w))

    # Paste the digit into the frame
    frame[paste_row:paste_row + h, paste_col:paste_col + w] = img_array

    return frame


def preprocess_from_pixels(pixel_data: np.ndarray) -> np.ndarray:
    """
    Alternative entry point: preprocess from a raw pixel array.

    Parameters
    ----------
    pixel_data : np.ndarray, shape (H, W) or (H, W, C)
        Raw pixel data from the canvas.

    Returns
    -------
    np.ndarray, shape (784,)
    """
    if pixel_data.ndim == 3:
        # Convert RGB/RGBA to grayscale
        if pixel_data.shape[2] == 4:
            pixel_data = pixel_data[:, :, :3]  # Drop alpha
        gray = np.mean(pixel_data, axis=2)
    else:
        gray = pixel_data

    pil_img = Image.fromarray(gray.astype(np.uint8))
    return preprocess_canvas_image(pil_img)


def preprocess_external_image(filepath: str) -> np.ndarray:
    """
    Preprocess a scanned or uploaded handwriting image file.

    Handles any image size, color depth, and background color.
    Applies noise reduction for scanned images.

    Parameters
    ----------
    filepath : str
        Path to the image file (PNG, JPG, BMP, etc.)

    Returns
    -------
    np.ndarray, shape (784,)
        Preprocessed image ready for the neural network.
    """
    # Load the image
    img = Image.open(filepath)

    # Convert to grayscale
    gray = img.convert('L')
    img_array = np.array(gray, dtype=np.float32)

    # Determine if the background is light or dark
    # by checking the average intensity of border pixels
    h, w = img_array.shape
    border_pixels = np.concatenate([
        img_array[0, :],       # top row
        img_array[-1, :],      # bottom row
        img_array[:, 0],       # left column
        img_array[:, -1],      # right column
    ])
    avg_border = np.mean(border_pixels)

    if avg_border > 127:
        # Light background (like paper) — invert to match MNIST
        img_array = 255.0 - img_array
    # else: dark background — already MNIST-like

    # Apply Gaussian smoothing to reduce scan noise
    img_array = _gaussian_smooth(img_array, sigma=1.0)

    # Threshold to clean up noise
    noise_threshold = np.max(img_array) * 0.15
    img_array[img_array < noise_threshold] = 0

    # Find bounding box
    bbox = _find_bounding_box(img_array, threshold=20)
    if bbox is None:
        return np.zeros(784, dtype=np.float32)

    top, bottom, left, right = bbox
    cropped = img_array[top:bottom + 1, left:right + 1]

    # Resize preserving aspect ratio
    resized = _resize_preserve_aspect(cropped, target_size=20)

    # Center in 28×28
    final = _center_in_frame(resized, frame_size=28)

    # Normalize
    normalized = final / 255.0
    return normalized.flatten().astype(np.float32)


def _gaussian_smooth(img_array: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Apply Gaussian smoothing to reduce noise in scanned images.

    Uses a simple numpy-based convolution (no scipy dependency).
    Kernel size is automatically computed from sigma.

    Parameters
    ----------
    img_array : np.ndarray, shape (H, W)
        Input image.
    sigma : float
        Standard deviation of the Gaussian kernel.

    Returns
    -------
    np.ndarray, shape (H, W)
        Smoothed image.
    """
    # Try scipy first for better performance
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(img_array, sigma=sigma)
    except ImportError:
        pass

    # Fallback: numpy-based Gaussian convolution
    kernel_size = max(3, int(np.ceil(sigma * 3)) * 2 + 1)
    half = kernel_size // 2

    # Create 1D Gaussian kernel
    x = np.arange(-half, half + 1, dtype=np.float32)
    kernel_1d = np.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d /= kernel_1d.sum()

    # Pad the image
    padded = np.pad(img_array, half, mode='reflect')

    # Apply separable convolution (row then column)
    # Row convolution
    h, w = padded.shape
    row_conv = np.zeros_like(padded)
    for i in range(half, h - half):
        for j in range(half, w - half):
            row_conv[i, j] = np.sum(padded[i, j - half:j + half + 1] * kernel_1d)

    # Column convolution
    result = np.zeros((img_array.shape[0], img_array.shape[1]), dtype=np.float32)
    for i in range(half, h - half):
        for j in range(half, w - half):
            result[i - half, j - half] = np.sum(
                row_conv[i - half:i + half + 1, j] * kernel_1d)

    return result

