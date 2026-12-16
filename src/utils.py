"""
Defines the phash generation utility function for images.
"""

import io

import imagehash
from PIL import Image

from src.logger import logger


def generate_phash(image_bytes: bytes) -> str | None:
    """
    Perceptual hash of an image: re-saved or recompressed copies get the same hash,
    which is what the cache keys on.

    Returns:
        The hash as a hex string, or None if the image can't be decoded.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return str(imagehash.phash(image))
    except Exception as e:
        logger.warning(f"Can't generate perceptual hash: {e}")
        return None
