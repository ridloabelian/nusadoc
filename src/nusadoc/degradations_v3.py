"""NusaDoc v3.0 scanner & 3D smartphone camera degradations supporting all 12 visual genres."""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .degradations import (
    _apply_paper_wave_and_flash,
    _apply_perspective_over_desk,
    _apply_phone_hand_shadow,
    _load_stamp_font,
    _stamp_label_for_genre,
)


def _stamp_label_for_genre_v3(genre: str) -> str:
    if genre == "formulir_tulisan_tangan":
        return "DITERIMA / SAH"
    if genre == "hasil_lab_medis":
        return "VALIDASI LAB"
    if genre == "grafik_infografis_bps":
        return "RILIS RESMI"
    return _stamp_label_for_genre(genre)


def _draw_rubber_stamp_v3(
    base: Image.Image,
    rng: random.Random,
    stamp_text: str,
    genre: str,
) -> Image.Image:
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    stamp_size = min(w, h) // 4
    stamp_img = Image.new("RGBA", (stamp_size, stamp_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(stamp_img)

    alpha = rng.randint(82, 130)
    color = rng.choice([(185, 28, 28, alpha), (29, 78, 216, alpha)])
    cx = cy = stamp_size // 2
    r1 = stamp_size // 2 - 8
    r2 = r1 - 10
    draw.ellipse((cx - r1, cy - r1, cx + r1, cy + r1), outline=color, width=3)
    draw.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=color, width=1)

    font_size = max(10, min(stamp_size // 9, int((r2 * 1.65) / max(5, len(stamp_text) * 0.62))))
    font = _load_stamp_font(font_size)
    tw = draw.textlength(stamp_text, font=font)
    draw.text((cx - tw / 2, cy - font_size // 2 - 1), stamp_text, fill=color, font=font)

    rotated = stamp_img.rotate(rng.uniform(-20, 20), resample=Image.Resampling.BICUBIC, expand=True)
    if genre in ("grafik_infografis_bps", "hasil_lab_medis", "formulir_tulisan_tangan"):
        px = int(w * rng.uniform(0.58, 0.75))
        py = int(h * rng.uniform(0.72, 0.80))
    else:
        px = int(w * rng.uniform(0.50, 0.72))
        py = int(h * rng.uniform(0.62, 0.80))

    px = max(0, min(px, w - rotated.width))
    py = max(0, min(py, h - rotated.height))
    overlay.paste(rotated, (px, py), rotated)
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _paper_bg_for_genre(genre: str) -> tuple[int, int, int]:
    if genre == "struk_pos_umkm":
        return (248, 248, 245)
    if genre == "formulir_tulisan_tangan":
        return (252, 249, 241)
    if genre == "hasil_lab_medis":
        return (250, 252, 254)
    if genre == "grafik_infografis_bps":
        return (249, 251, 253)
    return (244, 242, 236)


def apply_scan_degradation_v3(
    image: Image.Image,
    split: str,
    genre: str,
    rng: random.Random,
) -> tuple[Image.Image, list[str]]:
    """Apply clean/scanner/3D-smartphone-camera degradations calibrated for NusaDoc v3.0."""
    img = image.convert("RGB")
    effects: list[str] = []

    if split in ("test_clean", "test_clean_tables_idr"):
        return img, ["clean"]

    # 100% 3D smartphone camera capture on test_camera_perspective_shadow; ~30% on train/validation
    if split == "test_camera_perspective_shadow" or (split in ("train", "validation") and rng.random() < 0.30):
        if rng.random() < 0.40:
            img = _draw_rubber_stamp_v3(img, rng, _stamp_label_for_genre_v3(genre), genre=genre)
            effects.append("stamp")
        img = _apply_perspective_over_desk(img, genre=genre, rng=rng)
        effects.extend(["perspective_warp", "desk_backdrop"])
        img = _apply_phone_hand_shadow(img, rng=rng)
        effects.append("phone_shadow")
        img = _apply_paper_wave_and_flash(img, rng=rng)
        effects.extend(["paper_wave_illumination", "vignette_flash_sheen"])
        return img, effects

    is_hard = split == "test_stamp_skew_degraded"

    if is_hard or rng.random() < 0.45:
        img = _draw_rubber_stamp_v3(img, rng, _stamp_label_for_genre_v3(genre), genre=genre)
        effects.append("stamp")

    if is_hard or rng.random() < 0.65:
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        x_grad = np.linspace(rng.uniform(0.89, 1.0), rng.uniform(0.85, 1.02), w)[None, :, None]
        y_grad = np.linspace(rng.uniform(0.92, 1.02), rng.uniform(0.83, 0.98), h)[:, None, None]
        arr *= x_grad * y_grad
        if genre == "struk_pos_umkm":
            fade = np.linspace(1.0, rng.uniform(0.88, 0.96), h)[:, None, None]
            arr = arr * fade + (242.0 * (1.0 - fade))
        if is_hard and rng.random() < 0.8:
            rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
            arr += rng_np.normal(0.0, 4.2, size=arr.shape).astype(np.float32)
            effects.append("sensor_noise")
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        effects.append("lighting_tint")

    if (is_hard and rng.random() < 0.65) or rng.random() < 0.18:
        draw = ImageDraw.Draw(img, "RGBA")
        y_fold = int(img.height * rng.uniform(0.32, 0.68))
        draw.line([(0, y_fold), (img.width, y_fold + rng.randint(-6, 6))], fill=(155, 155, 150, 90), width=2)
        effects.append("fold_crease")

    if is_hard or rng.random() < 0.55:
        angle = rng.uniform(-3.8, 3.8) if is_hard else rng.uniform(-1.8, 1.8)
        bg = _paper_bg_for_genre(genre)
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)
        effects.append("skew")

    if is_hard and rng.random() < 0.65:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.30, 0.65)))
        effects.append("blur")
    elif rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.3))
        effects.append("light_blur")

    return img, effects or ["clean"]
