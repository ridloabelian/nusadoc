"""Synthetic physical scanner & camera degradations keeping human-readable OCR legibility."""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_stamp_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/opensans/OpenSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_rubber_stamp(base: Image.Image, rng: random.Random, stamp_text: str) -> Image.Image:
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    stamp_size = min(w, h) // 4
    stamp_img = Image.new("RGBA", (stamp_size, stamp_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(stamp_img)

    alpha = rng.randint(85, 135)
    color = rng.choice([(185, 28, 28, alpha), (29, 78, 216, alpha)])
    cx = cy = stamp_size // 2
    r1 = stamp_size // 2 - 8
    r2 = r1 - 10
    draw.ellipse((cx - r1, cy - r1, cx + r1, cy + r1), outline=color, width=3)
    draw.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=color, width=1)

    font = _load_stamp_font(max(14, stamp_size // 7))
    tw = draw.textlength(stamp_text, font=font)
    draw.text((cx - tw / 2, cy - 10), stamp_text, fill=color, font=font)

    rotated = stamp_img.rotate(rng.uniform(-22, 22), resample=Image.Resampling.BICUBIC, expand=True)
    # Place stamp in lower-right signature/total zone without blotting out core digits
    px = int(w * rng.uniform(0.50, 0.72))
    py = int(h * rng.uniform(0.62, 0.80))
    overlay.paste(rotated, (min(px, w - rotated.width), min(py, h - rotated.height)), rotated)
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def apply_scan_degradation(
    image: Image.Image,
    split: str,
    genre: str,
    rng: random.Random,
) -> tuple[Image.Image, list[str]]:
    """Apply clean/light/heavy Indonesian scanner degradations calibrated per split."""
    img = image.convert("RGB")
    effects: list[str] = []

    is_hard = split == "test_stamp_skew_degraded"
    is_clean = split == "test_clean_tables_idr"

    # Stamp overlay on invoices/PEMDA/SK/kwitansi
    if not is_clean and (is_hard or rng.random() < 0.45):
        label = "LUNAS" if genre in ("invoice_b2b_kwitansi", "struk_pos_umkm", "faktur_pajak_ppn") else "SAH / RESMI"
        img = _draw_rubber_stamp(img, rng, label)
        effects.append("stamp")

    # Illumination gradient / paper tint
    if not is_clean and (is_hard or rng.random() < 0.65):
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        x_grad = np.linspace(rng.uniform(0.88, 1.0), rng.uniform(0.84, 1.02), w)[None, :, None]
        y_grad = np.linspace(rng.uniform(0.92, 1.02), rng.uniform(0.82, 0.98), h)[:, None, None]
        arr *= x_grad * y_grad
        if genre == "struk_pos_umkm":
            # Mild thermal paper fade near lower margin
            fade = np.linspace(1.0, rng.uniform(0.88, 0.96), h)[:, None, None]
            arr = arr * fade + (242.0 * (1.0 - fade))
        if is_hard:
            noise = rng.random()
            if noise < 0.8:
                rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
                arr += rng_np.normal(0.0, 4.5, size=arr.shape).astype(np.float32)
                effects.append("sensor_noise")
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        effects.append("lighting_tint")

    # Crease line on folded paper scans
    if (is_hard and rng.random() < 0.65) or (not is_clean and rng.random() < 0.18):
        draw = ImageDraw.Draw(img, "RGBA")
        y_fold = int(img.height * rng.uniform(0.32, 0.68))
        draw.line([(0, y_fold), (img.width, y_fold + rng.randint(-6, 6))], fill=(155, 155, 150, 95), width=2)
        effects.append("fold_crease")

    # Geometric rotation / scanner skew
    if not is_clean and (is_hard or rng.random() < 0.55):
        angle = rng.uniform(-4.2, 4.2) if is_hard else rng.uniform(-1.8, 1.8)
        bg = (244, 242, 236) if genre != "struk_pos_umkm" else (248, 248, 245)
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)
        effects.append("skew")

    # Mild scanner defocus blur
    if is_hard and rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.75)))
        effects.append("blur")
    elif not is_clean and rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.3))
        effects.append("light_blur")

    return img, effects or ["clean"]
