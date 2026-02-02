"""Utility functions to generate captcha images in batches + optional local saving.

Features:
- Generate random text strings
- Render text to images with basic noise, lines, rotation and dots
- Save captchas locally named after their text/code (e.g. "K7N4P.png")
- Return images as PIL.Image or normalized numpy arrays suitable for PyTorch
"""
from typing import List, Tuple, Optional
import random
import string
import os
import io

from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

DEFAULT_CHARSET = string.ascii_uppercase + string.digits
DEFAULT_OUTPUT_DIR = "captchas"


def random_text(length: int = 5, charset: str = DEFAULT_CHARSET) -> str:
    """Return a random text string of given length from the charset."""
    return "".join(random.choice(charset) for _ in range(length))


def _get_font(font_size: int, font_path: Optional[str] = None) -> ImageFont.FreeTypeFont:
    """Return a PIL font object. Falls back to default if path invalid/missing."""
    if font_path and os.path.exists(font_path):
        return ImageFont.truetype(font_path, font_size)
    return ImageFont.load_default()


def generate_captcha(
    text: str,
    width: int = 200,
    height: int = 80,
    font_size: int = 38,
    font_path: Optional[str] = None,
    background: Tuple[int, int, int] = (240, 240, 245),
    text_color_base: Tuple[int, int, int] = (40, 40, 90),
    n_lines: int = 4,
    n_dots: int = 110,
    max_rotation: float = 26.0,
    safety_margin: int = 6,
) -> Image.Image:
    """Generate a captcha image with given text and visual parameters."""
    img = Image.new("RGB", (width, height), color=background)
    draw = ImageDraw.Draw(img)

    left   = safety_margin
    right  = width - safety_margin
    top    = safety_margin
    bottom = height - safety_margin

    y_center = height // 2

    # Start roughly in the center — will adjust leftward/rightward naturally
    total_approx_width = len(text) * font_size * 0.65
    x = (width - total_approx_width) // 2
    x = max(left + 4, min(x, right - font_size * 2))  # keep inside

    for ch in text:
        size = font_size

        font = _get_font(size, font_path)
        bbox = draw.textbbox((0, 0), ch, font=font)
        cw = bbox[2] - bbox[0]
        ch_h = bbox[3] - bbox[1]

        safe = int(max(cw, ch_h) * 1.42)   # enough for rotation
        char_img = Image.new("RGBA", (safe, safe), (0,0,0,0))
        char_draw = ImageDraw.Draw(char_img)

        tx = (safe - cw) // 2
        ty = (safe - ch_h) // 2

        col = tuple(max(25, min(235, c + random.randint(-20, 20))) for c in text_color_base)
        char_draw.text((tx, ty), ch, font=font, fill=col + (255,))

        # Rotate
        angle = random.uniform(-max_rotation, max_rotation)
        rotated = char_img.rotate(angle, resample=Image.BICUBIC, expand=True)
        rw, rh = rotated.size

        # Desired center position
        paste_x = x + cw // 2 - rw // 2
        paste_y = y_center - rh // 2 + random.randint(-14, 14)

        # Hard clamp — never overflow
        paste_x = max(left, min(paste_x, right - rw))
        paste_y = max(top, min(paste_y, bottom - rh))

        # If still too wide after clamp → shrink & redraw without rotation
        if rw > right - left or (paste_x + rw > right) or (paste_x < left):
            size = max(20, int(size * 0.78))   # reduce ~20–25%
            font = _get_font(size, font_path)
            bbox = draw.textbbox((0, 0), ch, font=font)
            cw = bbox[2] - bbox[0]
            ch_h = bbox[3] - bbox[1]

            safe = int(max(cw, ch_h) * 1.25)
            char_img = Image.new("RGBA", (safe, safe), (0,0,0,0))
            char_draw = ImageDraw.Draw(char_img)

            tx = (safe - cw) // 2
            ty = (safe - ch_h) // 2
            char_draw.text((tx, ty), ch, font=font, fill=col + (255,))

            rotated = char_img  # no rotation when forced small
            rw, rh = rotated.size

            paste_x = x + cw // 2 - rw // 2
            paste_y = y_center - rh // 2 + random.randint(-12, 12)

            paste_x = max(left, min(paste_x, right - rw))
            paste_y = max(top, min(paste_y, bottom - rh))

        img.paste(rotated, (int(paste_x), int(paste_y)), rotated)

        # Advance — tighter when near edges
        advance = int(cw * random.uniform(0.75, 1.05)) + random.randint(3, 10)
        if x + advance + cw > right - 20:
            advance = max(4, int(advance * 0.8))

        x += advance

    # Thin curved lines
    for _ in range(n_lines):
        x1 = random.randint(left, width // 5)
        y1 = random.randint(top + 4, bottom - 4)
        x2 = random.randint(width * 4 // 5, right)
        y2 = random.randint(top + 4, bottom - 4)

        mx = (x1 + x2) // 2 + random.randint(-16, 16)
        my = (y1 + y2) // 2 + random.randint(-20, 20)

        mx = max(left, min(right, mx))
        my = max(top, min(bottom, my))

        line_col = tuple(random.randint(100, 175) for _ in range(3))
        draw.line([(x1,y1), (mx,my), (x2,y2)], fill=line_col, width=1, joint="curve")

    # Gentle background noise
    for _ in range(n_dots):
        px = random.randint(0, width-1)
        py = random.randint(0, height-1)
        if random.random() < 0.7:
            v = random.randint(205, 255)
            col = (v, v, v + random.randint(-6, 7))
        else:
            col = tuple(random.randint(180, 240) for _ in range(3))
        draw.point((px, py), fill=col)

    return img

def save_captcha(
    img: Image.Image,
    text: str,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    format: str = "PNG",
    exist_ok: bool = True
) -> str:
    """
    Save captcha image named after its text (e.g. AB12K.png)
    Returns the full path of the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    safe_text = "".join(c for c in text if c.isalnum())  # very paranoid
    filename = f"{safe_text}.{format.lower()}"
    path = os.path.join(output_dir, filename)

    # If file exists → add counter (optional — can be turned off)
    if not exist_ok and os.path.exists(path):
        base, ext = os.path.splitext(filename)
        counter = 1
        while os.path.exists(path):
            path = os.path.join(output_dir, f"{base}_{counter}{ext}")
            counter += 1

    img.save(path, format.upper())
    return path


def generate_and_save_captchas(
    count: int = 100,
    length: int = 5,
    charset: str = DEFAULT_CHARSET,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    width: int = 160,
    height: int = 60,
    font_size: int = 22,
    font_path: Optional[str] = None,
    save_format: str = "PNG",
    grayscale_for_array: bool = True,
    **generate_kwargs
) -> Tuple[List[str], List[str]]:
    """
    Generate N captchas, save them to disk (named by their code),
    and also return paths + labels (useful for dataset creation)
    """
    paths = []
    labels = []

    for _ in range(count):
        text = random_text(length, charset)
        img = generate_captcha(
            text=text,
            width=width,
            height=height,
            font_size=font_size,
            font_path=font_path,
            **generate_kwargs
        )
        path = save_captcha(img, text, output_dir, save_format)
        paths.append(path)
        labels.append(text)

    return paths, labels


def image_to_array(img: Image.Image, grayscale: bool = True) -> np.ndarray:
    """Convert PIL Image → normalized numpy array (C,H,W)"""
    if grayscale:
        img = img.convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr[None, ...]  # (1, H, W)
    else:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)  # (3, H, W)
    return arr


def generate_batch(
    batch_size: int = 32,
    length: int = 5,
    charset: str = DEFAULT_CHARSET,
    width: int = 160,
    height: int = 60,
    font_size: int = 22,
    grayscale: bool = True,
    **generate_kwargs
) -> Tuple[np.ndarray, List[str]]:
    """Generate batch in memory (no saving) — classic version"""
    images = []
    labels = []
    for _ in range(batch_size):
        text = random_text(length, charset)
        img = generate_captcha(text, width=width, height=height, font_size=font_size, **generate_kwargs)
        arr = image_to_array(img, grayscale=grayscale)
        images.append(arr)
        labels.append(text)
    return np.stack(images, axis=0), labels


if __name__ == "__main__":
    # Example 1: generate & save to folder
    print("Generating and saving 20 captchas...")
    paths, texts = generate_and_save_captchas(
        count=20,
        length=5,
        output_dir="my-captcha-dataset",
        n_lines=4,
        n_dots=300,
        font_size=22,
        font_path='arial.ttf'
    )
    for p, t in zip(paths[:5], texts[:5]):
        print(f"Saved: {p}  →  {t}")

    # Example 2: just memory batch (for training)
    batch_imgs, batch_labels = generate_batch(8, length=6)
    print("\nIn-memory batch shape:", batch_imgs.shape)
    print("First few labels:", batch_labels[:3])