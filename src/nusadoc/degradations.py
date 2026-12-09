"""Synthetic physical scanner & 3D smartphone camera degradations keeping human-readable OCR legibility."""

from __future__ import annotations

import math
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


def _stamp_label_for_genre(genre: str) -> str:
    if genre in ("invoice_b2b_kwitansi", "struk_pos_umkm", "faktur_pajak_ppn"):
        return "LUNAS"
    if genre == "rekening_koran_mutasi":
        return "VALID BANK"
    if genre == "surat_jalan_logistik":
        return "DITERIMA"
    return "SAH / RESMI"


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

    font = _load_stamp_font(max(13, stamp_size // 8))
    tw = draw.textlength(stamp_text, font=font)
    draw.text((cx - tw / 2, cy - 9), stamp_text, fill=color, font=font)

    rotated = stamp_img.rotate(rng.uniform(-22, 22), resample=Image.Resampling.BICUBIC, expand=True)
    # Place stamp in lower-right signature/total zone without blotting out core digits
    px = int(w * rng.uniform(0.50, 0.72))
    py = int(h * rng.uniform(0.62, 0.80))
    overlay.paste(rotated, (min(px, w - rotated.width), min(py, h - rotated.height)), rotated)
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _find_perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve Pillow Image.Transform.PERSPECTIVE 8-coefficient mapping dst(x, y) -> src(X, Y)."""
    matrix: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (X, Y) in zip(dst_pts, src_pts):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -X * x, -X * y])
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -Y * x, -Y * y])
        rhs.extend([X, Y])
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return tuple(float(v) for v in coeffs)


def _make_desk_backdrop(w: int, h: int, rng: random.Random) -> np.ndarray:
    """Generate a subtle woodgrain / matte desk backdrop as float32 RGB `(h, w, 3)`."""
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    palette = rng.choice(
        [
            (150.0, 120.0, 90.0),   # warm oak
            (116.0, 88.0, 66.0),    # walnut desk
            (142.0, 134.0, 122.0),  # matte taupe
            (102.0, 110.0, 122.0),  # dark slate desk
        ]
    )
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:, :, 0] = palette[0]
    arr[:, :, 1] = palette[1]
    arr[:, :, 2] = palette[2]

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    horizontal = rng.random() < 0.72
    axis = yy if horizontal else xx
    cross = xx if horizontal else yy

    freq = float(rng.uniform(42.0, 84.0))
    grain = 5.5 * np.sin(axis * freq + 1.8 * np.sin(cross * 5.0 + axis * 3.0))
    streak_shape = (h, 1, 1) if horizontal else (1, w, 1)
    streaks = rng_np.normal(0.0, 3.0, size=streak_shape).astype(np.float32)
    micro = rng_np.normal(0.0, 2.0, size=(h, w, 1)).astype(np.float32)

    arr += grain[:, :, None] + streaks + micro
    return np.clip(arr, 0.0, 255.0)


def _apply_perspective_over_desk(
    img: Image.Image,
    genre: str,
    rng: random.Random,
) -> Image.Image:
    """Apply 3D smartphone perspective tilt (±2.5%..±3.8%) over a soft desk border."""
    w, h = img.size
    src_pts = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]

    tx = rng.uniform(0.025, 0.038)
    ty = rng.uniform(0.025, 0.038)
    pad = 0.018
    mode = rng.randint(0, 3)

    if mode == 0:
        # Pitched forward: top edge narrower
        rel = [
            (pad + tx, pad + 0.35 * ty),
            (1.0 - pad - tx, pad + 0.35 * ty),
            (1.0 - pad - 0.12 * tx, 1.0 - pad - 0.12 * ty),
            (pad + 0.12 * tx, 1.0 - pad - 0.12 * ty),
        ]
    elif mode == 1:
        # Pitched backward: bottom edge narrower
        rel = [
            (pad + 0.12 * tx, pad + 0.12 * ty),
            (1.0 - pad - 0.12 * tx, pad + 0.12 * ty),
            (1.0 - pad - tx, 1.0 - pad - 0.35 * ty),
            (pad + tx, 1.0 - pad - 0.35 * ty),
        ]
    elif mode == 2:
        # Angled from left
        rel = [
            (pad + 0.18 * tx, pad + 0.22 * ty),
            (1.0 - pad - 0.55 * tx, pad + ty),
            (1.0 - pad - 0.35 * tx, 1.0 - pad - ty),
            (pad + 0.38 * tx, 1.0 - pad - 0.15 * ty),
        ]
    else:
        # Angled from right
        rel = [
            (pad + 0.55 * tx, pad + ty),
            (1.0 - pad - 0.18 * tx, pad + 0.22 * ty),
            (1.0 - pad - 0.38 * tx, 1.0 - pad - 0.15 * ty),
            (pad + 0.35 * tx, 1.0 - pad - ty),
        ]

    dst_pts: list[tuple[float, float]] = []
    for rx, ry in rel:
        jx = min(0.988, max(0.012, rx + rng.uniform(-0.004, 0.004)))
        jy = min(0.988, max(0.012, ry + rng.uniform(-0.004, 0.004)))
        dst_pts.append((jx * w, jy * h))

    coeffs = _find_perspective_coeffs(src_pts, dst_pts)
    paper_bg = (249, 249, 246) if genre == "struk_pos_umkm" else (252, 251, 248)

    warped_doc = img.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=paper_bg,
    )
    warped_mask = Image.new("L", (w, h), 255).transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=0,
    )

    desk_arr = _make_desk_backdrop(w, h, rng)
    shadow_arr = np.asarray(warped_mask.filter(ImageFilter.GaussianBlur(radius=8)), dtype=np.float32) / 255.0
    shifted = np.zeros_like(shadow_arr)
    shifted[8:, 6:] = shadow_arr[:-8, :-6]
    desk_arr *= 1.0 - 0.42 * shifted[:, :, None]
    desk_img = Image.fromarray(np.clip(desk_arr, 0.0, 255.0).astype(np.uint8))

    return Image.composite(warped_doc, desk_img, warped_mask)


def _apply_phone_hand_shadow(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply a directional soft curved smartphone / hand shadow RGBA overlay."""
    w, h = img.size
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    mode = rng.choice(["bottom_right", "bottom_left", "diagonal_bottom", "right_curve"])
    if mode == "bottom_right":
        cx, cy = rng.uniform(0.86, 1.08), rng.uniform(0.86, 1.08)
        rx, ry = rng.uniform(0.40, 0.60), rng.uniform(0.34, 0.52)
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    elif mode == "bottom_left":
        cx, cy = rng.uniform(-0.08, 0.14), rng.uniform(0.86, 1.08)
        rx, ry = rng.uniform(0.40, 0.60), rng.uniform(0.34, 0.52)
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    elif mode == "diagonal_bottom":
        slope = rng.uniform(-0.32, 0.32)
        curve = 0.08 * np.sin(xx * math.pi)
        threshold = rng.uniform(0.68, 0.80) + slope * (xx - 0.5) - curve
        dist = 1.0 - (yy - threshold) / rng.uniform(0.18, 0.28)
    else:
        cx, cy = rng.uniform(0.96, 1.14), rng.uniform(0.45, 0.78)
        rx, ry = rng.uniform(0.36, 0.52), rng.uniform(0.55, 0.76)
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)

    t = np.clip((1.12 - dist) / 0.36, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    peak_alpha = rng.uniform(42.0, 70.0)

    overlay_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    overlay_rgba[:, :, 0] = 16
    overlay_rgba[:, :, 1] = 20
    overlay_rgba[:, :, 2] = 32
    overlay_rgba[:, :, 3] = np.clip(t * peak_alpha, 0.0, 255.0).astype(np.uint8)
    overlay = Image.fromarray(overlay_rgba)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _apply_paper_wave_and_flash(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply subtle multi-frequency paper wave illumination, mild vignette, and off-center sheen."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    f1x, f1y = rng.uniform(1.0, 2.2), rng.uniform(0.6, 1.5)
    f2x, f2y = rng.uniform(2.5, 4.4), rng.uniform(1.8, 3.2)
    ph1, ph2 = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, 2.0 * math.pi)
    amp1, amp2 = rng.uniform(0.025, 0.042), rng.uniform(0.012, 0.024)
    wave = (
        1.0
        + amp1 * np.sin(2.0 * math.pi * (f1x * xx + f1y * yy) + ph1)
        + amp2 * np.sin(2.0 * math.pi * (f2x * xx + f2y * yy) + ph2)
    )

    vig_strength = rng.uniform(0.14, 0.24)
    vig = 1.0 - vig_strength * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)

    fx, fy = rng.uniform(0.22, 0.78), rng.uniform(0.18, 0.72)
    sigma2 = rng.uniform(0.06, 0.14)
    flash_amp = rng.uniform(0.04, 0.08)
    sheen = flash_amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * sigma2))

    illum = (wave * vig + sheen)[:, :, None]
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = rng_np.normal(0.0, 2.2, size=arr.shape).astype(np.float32)
    arr = arr * illum + noise
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))


def _apply_camera_capture(
    img: Image.Image,
    genre: str,
    rng: random.Random,
    effects: list[str],
) -> Image.Image:
    """Full 3D smartphone camera capture pipeline keeping OCR digits crisp and legible."""
    if rng.random() < 0.40:
        img = _draw_rubber_stamp(img, rng, _stamp_label_for_genre(genre))
        effects.append("stamp")

    img = _apply_perspective_over_desk(img, genre=genre, rng=rng)
    effects.extend(["perspective_warp", "desk_backdrop"])

    img = _apply_phone_hand_shadow(img, rng=rng)
    effects.append("phone_shadow")

    img = _apply_paper_wave_and_flash(img, rng=rng)
    effects.extend(["paper_wave_illumination", "vignette_flash_sheen"])
    return img


def apply_scan_degradation(
    image: Image.Image,
    split: str,
    genre: str,
    rng: random.Random,
) -> tuple[Image.Image, list[str]]:
    """Apply clean/scanner/3D-smartphone-camera degradations calibrated per split."""
    img = image.convert("RGB")
    effects: list[str] = []

    if split == "test_clean_tables_idr":
        return img, ["clean"]

    # 100% 3D smartphone camera capture on test_camera_perspective_shadow; ~30% on train/validation
    if split == "test_camera_perspective_shadow" or (split in ("train", "validation") and rng.random() < 0.30):
        img = _apply_camera_capture(img, genre=genre, rng=rng, effects=effects)
        return img, effects

    is_hard = split == "test_stamp_skew_degraded"

    # Stamp overlay on invoices/PEMDA/SK/kwitansi/bank/logistics/BPJS
    if is_hard or rng.random() < 0.45:
        img = _draw_rubber_stamp(img, rng, _stamp_label_for_genre(genre))
        effects.append("stamp")

    # Illumination gradient / paper tint
    if is_hard or rng.random() < 0.65:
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
            if rng.random() < 0.8:
                rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
                arr += rng_np.normal(0.0, 4.5, size=arr.shape).astype(np.float32)
                effects.append("sensor_noise")
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        effects.append("lighting_tint")

    # Crease line on folded paper scans
    if (is_hard and rng.random() < 0.65) or rng.random() < 0.18:
        draw = ImageDraw.Draw(img, "RGBA")
        y_fold = int(img.height * rng.uniform(0.32, 0.68))
        draw.line([(0, y_fold), (img.width, y_fold + rng.randint(-6, 6))], fill=(155, 155, 150, 95), width=2)
        effects.append("fold_crease")

    # Geometric rotation / scanner skew
    if is_hard or rng.random() < 0.55:
        angle = rng.uniform(-4.2, 4.2) if is_hard else rng.uniform(-1.8, 1.8)
        bg = (244, 242, 236) if genre != "struk_pos_umkm" else (248, 248, 245)
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)
        effects.append("skew")

    # Mild scanner defocus blur
    if is_hard and rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.75)))
        effects.append("blur")
    elif rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.3))
        effects.append("light_blur")

    return img, effects or ["clean"]
