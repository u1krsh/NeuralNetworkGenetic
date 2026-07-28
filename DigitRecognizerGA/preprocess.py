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
"""

import numpy as np
from PIL import Image, ImageOps
from typing import Optional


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

