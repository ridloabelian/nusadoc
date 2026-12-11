"""NusaDoc v3.0 12-genre Indonesian document, handwritten form, lab report, and BPS chart renderer."""

from __future__ import annotations

import math
import random
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .degradations_v3 import apply_scan_degradation_v3
from .generator import (
    _FONT_BOLD_CANDIDATES,
    _FONT_MONO_CANDIDATES,
    _FONT_REG_CANDIDATES,
    _Fonts,
    _draw_qr_placeholder,
    _fit_font,
    _pick_font,
    _render_a4_document,
    _render_thermal_receipt,
)
from .templates_v3 import (
    V3_SHARED_9_GENRES,
    format_idr,
    sample_structured_record_v3,
)

_FONT_HANDWRITING_CANDIDATES = [
    "/usr/share/fonts/opensans/OpenSans-Italic.ttf",
    "/usr/share/fonts/noto/NotoSerif-Italic.ttf",
    "/usr/share/fonts/opensans/OpenSans-LightItalic.ttf",
    "/usr/share/fonts/noto/NotoSans-Italic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
]

_FONT_HANDWRITING_BOLD_CANDIDATES = [
    "/usr/share/fonts/opensans/OpenSans-SemiBoldItalic.ttf",
    "/usr/share/fonts/opensans/OpenSans-BoldItalic.ttf",
    "/usr/share/fonts/noto/NotoSerif-BoldItalic.ttf",
    "/usr/share/fonts/noto/NotoSans-BoldItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
]


class _FontsV3(_Fonts):
    def __init__(self) -> None:
        super().__init__()
        self.hw_body = _pick_font(_FONT_HANDWRITING_CANDIDATES, 17)
        self.hw_small = _pick_font(_FONT_HANDWRITING_CANDIDATES, 14)
        self.hw_bold = _pick_font(_FONT_HANDWRITING_BOLD_CANDIDATES, 18)
        self.kpi_big = _pick_font(_FONT_BOLD_CANDIDATES, 20)
        self.chart_title = _pick_font(_FONT_BOLD_CANDIDATES, 19)
        self.tiny = _pick_font(_FONT_REG_CANDIDATES, 11)
        self.tiny_bold = _pick_font(_FONT_BOLD_CANDIDATES, 11)


_FONTS_V3_CACHE: _FontsV3 | None = None


def _get_fonts_v3() -> _FontsV3:
    global _FONTS_V3_CACHE
    if _FONTS_V3_CACHE is None:
        _FONTS_V3_CACHE = _FontsV3()
    return _FONTS_V3_CACHE


def _pen_color(pen_theme: str, rng: random.Random) -> tuple[int, int, int]:
    base = {
        "blue_ballpoint": (24, 58, 142),
        "navy_fountain": (26, 42, 92),
        "dark_gel": (32, 38, 52),
    }.get(pen_theme, (24, 58, 142))
    return tuple(max(0, min(255, c + rng.randint(-8, 8))) for c in base)  # type: ignore[return-value]


def _draw_handwritten_text(
    canvas: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pen_theme: str,
    rng: random.Random,
    right_align: bool = False,
) -> None:
    """Render jittered italic handwriting word-by-word with micro baseline tilt & pen ink hue."""
    words = text.split(" ")
    probe = ImageDraw.Draw(canvas)
    space_w = probe.textlength(" ", font=font)
    total_w = sum(probe.textlength(w, font=font) for w in words) + space_w * max(0, len(words) - 1)
    cursor_x = float(xy[0] - total_w if right_align else xy[0])
    base_y = float(xy[1])

    for idx, word in enumerate(words):
        if not word:
            cursor_x += space_w
            continue
        word_w = max(8, int(math.ceil(probe.textlength(word, font=font))) + 10)
        word_h = 34
        patch = Image.new("RGBA", (word_w, word_h), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(patch)
        ink = _pen_color(pen_theme, rng)
        alpha = rng.randint(215, 248)
        pdraw.text((4, 5), word, fill=(ink[0], ink[1], ink[2], alpha), font=font)

        angle = rng.uniform(-1.5, 1.5)
        rot = patch.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        dx = rng.uniform(-0.4, 0.8) if idx > 0 else 0.0
        dy = rng.uniform(-1.6, 1.6)
        px = int(round(cursor_x + dx - 4))
        py = int(round(base_y + dy - 5))
        if 0 <= px < canvas.width and 0 <= py < canvas.height:
            canvas.paste(rot, (px, py), rot)
        cursor_x += probe.textlength(word, font=font) + space_w + rng.uniform(-0.3, 0.7)


def _draw_handwritten_signature(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    ink: tuple[int, int, int],
    rng: random.Random,
) -> None:
    pts: list[tuple[float, float]] = []
    cur_x = float(x)
    cur_y = float(y + 12)
    for i in range(14):
        cur_x += rng.uniform(6.0, 12.0)
        cur_y = float(y + 12) + math.sin(i * 1.15) * rng.uniform(5.0, 13.0) + rng.uniform(-2.0, 2.0)
        pts.append((cur_x, cur_y))
    draw.line(pts, fill=ink, width=2)
    draw.line([(x + 4, y + 25), (cur_x - 4, y + 22 + rng.uniform(-2, 2))], fill=ink, width=1)


def _render_handwritten_form(
    record: dict[str, Any],
    meta: dict[str, Any],
    fonts: _FontsV3,
    seed: int,
    rng: random.Random,
) -> Image.Image:
    w, h = 768, 1024
    img = Image.new("RGB", (w, h), (252, 249, 241))
    draw = ImageDraw.Draw(img)
    ink_printed = (30, 41, 59)
    muted = (96, 108, 126)
    rule_blue = (206, 220, 236)
    pen_theme = meta.get("pen_theme", "blue_ballpoint")
    pen_ink = _pen_color(pen_theme, rng)

    # Notebook ruled lines + left margin line
    for ry in range(132, 956, 32):
        draw.line([(44, ry), (w - 44, ry)], fill=rule_blue, width=1)
    draw.line([(56, 120), (56, 956)], fill=(235, 178, 178), width=1)

    margin = 48
    # Printed form header
    draw.rectangle((margin, 32, w - margin, 112), fill=(242, 238, 227), outline=(71, 85, 105), width=2)
    draw.text((margin + 16, 42), "FORMULIR LAYANAN MANUAL (TULISAN TANGAN)", fill=ink_printed, font=fonts.h2)
    draw.text((margin + 16, 68), f"Kode Form: {meta['template_variant_code']} · {meta['template_variant_label']}", fill=muted, font=fonts.small)

    # Category checkboxes [✓]
    cats = [("klinik", "Klinik"), ("sekolah", "Sekolah"), ("umkm", "UMKM"), ("desa", "Desa")]
    cx = margin + 16
    cy = 90
    for code, label in cats:
        draw.rectangle((cx, cy, cx + 14, cy + 14), outline=ink_printed, width=1, fill=(255, 255, 255))
        if code == record["form_category"]:
            draw.line([(cx + 2, cy + 7), (cx + 6, cy + 12), (cx + 13, cy + 2)], fill=pen_ink, width=2)
        draw.text((cx + 20, cy - 1), label, fill=ink_printed, font=fonts.small_bold)
        cx += 110

    # Printed field labels + handwritten fill-ins on ruled lines
    fields = [
        ("Unit / Penerbit :", record["issuer_name"], 136),
        ("No. Reg / ID    :", record["issuer_tax_or_reg_id"], 168),
        ("No. Formulir    :", record["doc_number"], 200),
        ("Tanggal         :", record["doc_date"], 232),
        ("Nama Pemohon    :", f"{record['recipient_name']} ({meta['applicant_id']})", 264),
        ("Alamat Unit     :", textwrap.shorten(meta["address"], width=52, placeholder="..."), 296),
    ]
    for lbl, val, fy in fields:
        draw.text((margin + 14, fy + 4), lbl, fill=ink_printed, font=fonts.small_bold)
        draw.line([(margin + 150, fy + 24), (w - margin - 14, fy + 24)], fill=(148, 163, 184), width=1)
        _draw_handwritten_text(img, (margin + 158, fy), val, fonts.hw_body, pen_theme, rng)

    # Itemized handwritten table
    ty = 342
    col_desc = margin + 16
    col_qty = margin + 392
    col_unit = margin + 450
    col_amt = w - margin - 16

    draw.rectangle((margin, ty, w - margin, ty + 32), fill=(228, 224, 212), outline=(100, 116, 139), width=1)
    draw.text((col_desc, ty + 7), "Uraian Layanan / Keperluan", fill=ink_printed, font=fonts.bold)
    draw.text((col_qty, ty + 7), "Qty", fill=ink_printed, font=fonts.bold)
    draw.text((col_unit, ty + 7), "Satuan", fill=ink_printed, font=fonts.bold)
    draw.text((col_amt - draw.textlength("Jumlah (IDR)", font=fonts.bold), ty + 7), "Jumlah (IDR)", fill=ink_printed, font=fonts.bold)

    ty += 32
    for idx, item in enumerate(record["line_items"]):
        row_h = 54
        draw.rectangle((margin, ty, w - margin, ty + row_h), outline=(148, 163, 184), width=1)
        desc_lines = textwrap.wrap(item["description"], width=36)[:2]
        dy = ty + 4 if len(desc_lines) > 1 else ty + 14
        for dl in desc_lines:
            _draw_handwritten_text(img, (col_desc, dy), dl, fonts.hw_small, pen_theme, rng)
            dy += 20
        _draw_handwritten_text(img, (col_qty + 8, ty + 14), str(item["qty"]), fonts.hw_body, pen_theme, rng)
        _draw_handwritten_text(img, (col_unit, ty + 14), format_idr(item["unit_price_idr"]), fonts.hw_small, pen_theme, rng)
        _draw_handwritten_text(img, (col_amt, ty + 14), format_idr(item["amount_idr"]), fonts.hw_bold, pen_theme, rng, right_align=True)
        ty += row_h

    # Handwritten totals box
    box_y = max(ty + 20, 560)
    bx1, bx2 = w // 2 - 28, w - margin
    draw.rectangle((bx1, box_y, bx2, box_y + 124), outline=(100, 116, 139), width=1, fill=(250, 247, 239))
    sum_rows = [
        ("Subtotal", format_idr(record["subtotal_idr"]), False),
        (meta["tax_label"], format_idr(record["tax_or_deduction_idr"]), False),
        ("TOTAL BAYAR", format_idr(record["total_idr"]), True),
    ]
    sy = box_y + 12
    for lbl, val, is_tot in sum_rows:
        if is_tot:
            draw.line([(bx1 + 12, sy - 4), (bx2 - 12, sy - 4)], fill=ink_printed, width=2)
        draw.text((bx1 + 12, sy + 2), lbl, fill=ink_printed, font=fonts.bold if is_tot else fonts.body)
        _draw_handwritten_text(
            img,
            (bx2 - 12, sy - 2),
            val,
            fonts.hw_bold if is_tot else fonts.hw_body,
            pen_theme,
            rng,
            right_align=True,
        )
        sy += 36

    # Handwritten note + signature + QR
    note_y = box_y + 14
    draw.text((margin + 12, note_y), "Catatan Pemohon:", fill=ink_printed, font=fonts.small_bold)
    for idx, nl in enumerate(textwrap.wrap(meta["notes"], width=34)[:3]):
        _draw_handwritten_text(img, (margin + 12, note_y + 24 + idx * 24), nl, fonts.hw_small, pen_theme, rng)

    foot_y = 776
    _draw_qr_placeholder(draw, margin, foot_y, 88, seed=seed)
    draw.text((margin + 102, foot_y + 10), "Arsip Formulir Sintetis", fill=ink_printed, font=fonts.bold)
    draw.text((margin + 102, foot_y + 34), f"Petugas: {meta['officer']}", fill=muted, font=fonts.small)

    sig_x = w - margin - 210
    draw.text((sig_x, foot_y), f"{meta['city']}, {record['doc_date']}", fill=ink_printed, font=fonts.small)
    _draw_handwritten_signature(draw, sig_x + 16, foot_y + 26, pen_ink, rng)
    _draw_handwritten_text(img, (sig_x + 4, foot_y + 68), meta["signatory"], fonts.hw_small, pen_theme, rng)
    draw.line([(margin, 946), (w - margin, 946)], fill=(180, 190, 204), width=1)
    draw.text((margin, 960), "Dokumen tulisan tangan sintetis clean-room NusaDoc v3.0 (bebas PII nyata).", fill=muted, font=fonts.small)
    return img


def _render_lab_report(
    record: dict[str, Any],
    meta: dict[str, Any],
    fonts: _FontsV3,
    seed: int,
) -> Image.Image:
    w, h = 768, 1024
    img = Image.new("RGB", (w, h), (250, 252, 254))
    draw = ImageDraw.Draw(img)
    ink = (20, 28, 38)
    muted = (84, 96, 114)
    accent = (13, 79, 98)
    margin = 44

    # Header
    draw.rectangle((margin, 36, w - margin, 114), fill=accent)
    draw.text((margin + 18, 46), "HASIL PEMERIKSAAN LABORATORIUM KLINIK", fill=(255, 255, 255), font=fonts.h2)
    draw.text((margin + 18, 78), f"No. Lab: {record['doc_number']}  |  {meta['template_variant_code']}", fill=(207, 250, 254), font=fonts.small)
    badge = "LAB KLINIK"
    bw = draw.textlength(badge, font=fonts.small_bold) + 20
    draw.rounded_rectangle((w - margin - 14 - bw, 74, w - margin - 14, 100), radius=6, fill=(20, 112, 134), outline=(207, 250, 254), width=1)
    draw.text((w - margin - 4 - bw, 80), badge, fill=(255, 255, 255), font=fonts.small_bold)

    # Lab & Patient card
    y = 132
    draw.rectangle((margin, y, w - margin, y + 116), fill=(242, 248, 251), outline=(186, 212, 224), width=1)
    col2 = w // 2 + 8
    draw.text((margin + 14, y + 10), "UNIT LABORATORIUM:", fill=muted, font=fonts.small)
    iss_fnt = _fit_font(draw, record["issuer_name"], col2 - margin - 28, fonts.h2, fonts.bold)
    draw.text((margin + 14, y + 30), record["issuer_name"], fill=ink, font=iss_fnt)
    draw.text((margin + 14, y + 56), f"Reg Lab: {record['issuer_tax_or_reg_id']}", fill=ink, font=fonts.body)
    draw.text((margin + 14, y + 82), textwrap.shorten(meta["address"], width=42, placeholder="..."), fill=muted, font=fonts.small)

    draw.line([(col2 - 12, y + 10), (col2 - 12, y + 106)], fill=(186, 212, 224), width=1)
    draw.text((col2, y + 10), "IDENTITAS PASIEN SINTETIS:", fill=muted, font=fonts.small)
    rec_fnt = _fit_font(draw, record["recipient_name"], w - margin - col2 - 14, fonts.h2, fonts.bold)
    draw.text((col2, y + 30), record["recipient_name"], fill=ink, font=rec_fnt)
    draw.text((col2, y + 56), f"Tanggal: {record['doc_date']}", fill=ink, font=fonts.body)
    draw.text((col2, y + 82), f"Spesimen: {meta['specimen']}", fill=muted, font=fonts.small)

    # Specimen banner
    ry = 258
    draw.rectangle((margin, ry, w - margin, ry + 26), fill=(224, 242, 254), outline=(186, 212, 224), width=1)
    draw.text((margin + 12, ry + 6), f"Patient ID: {record['patient_id']}   |   Status Sampel: TERVALIDASI   |   {meta['template_variant_label']}", fill=accent, font=fonts.small_bold)

    # Analytes Table
    ty = 298
    cols = [margin + 12, margin + 276, margin + 372, margin + 474, w - margin - 18]
    draw.rectangle((margin, ty, w - margin, ty + 34), fill=(219, 234, 244), outline=(148, 163, 184), width=1)
    draw.text((cols[0], ty + 8), "Parameter Pemeriksaan", fill=ink, font=fonts.bold)
    draw.text((cols[1], ty + 8), "Hasil", fill=ink, font=fonts.bold)
    draw.text((cols[2], ty + 8), "Satuan", fill=ink, font=fonts.bold)
    draw.text((cols[3], ty + 8), "Nilai Rujukan", fill=ink, font=fonts.bold)
    draw.text((cols[4] - draw.textlength("Flag", font=fonts.bold), ty + 8), "Flag", fill=ink, font=fonts.bold)

    ty += 34
    for idx, item in enumerate(record["line_items"]):
        row_h = 46
        bg = (255, 255, 255) if idx % 2 == 0 else (246, 250, 253)
        draw.rectangle((margin, ty, w - margin, ty + row_h), fill=bg, outline=(203, 213, 225), width=1)
        draw.text((cols[0], ty + 14), item["analyte"], fill=ink, font=fonts.body)
        val_txt = str(item["value"])
        draw.text((cols[1], ty + 14), val_txt, fill=ink, font=fonts.bold)
        draw.text((cols[2], ty + 14), item["unit"], fill=muted, font=fonts.body)
        draw.text((cols[3], ty + 14), item["ref_range"], fill=ink, font=fonts.body)

        flag = item["flag"]
        if flag == "H":
            pill_bg, pill_fg = (254, 226, 226), (185, 28, 28)
        elif flag == "L":
            pill_bg, pill_fg = (219, 234, 254), (29, 78, 216)
        else:
            pill_bg, pill_fg = (226, 232, 240), (51, 65, 85)
        fw = max(44, int(draw.textlength(flag, font=fonts.small_bold) + 18))
        fx2 = w - margin - 12
        fx1 = fx2 - fw
        draw.rounded_rectangle((fx1, ty + 11, fx2, ty + 35), radius=6, fill=pill_bg)
        draw.text((fx1 + (fw - draw.textlength(flag, font=fonts.small_bold)) / 2, ty + 16), flag, fill=pill_fg, font=fonts.small_bold)
        ty += row_h

    # Summary stats panel
    st = record["summary_stats"]
    sy = max(ty + 24, 610)
    draw.rectangle((margin, sy, w - margin, sy + 96), fill=(242, 248, 251), outline=(148, 163, 184), width=1)
    draw.text((margin + 14, sy + 10), "RINGKASAN STATISTIK HASIL LAB", fill=accent, font=fonts.bold)
    cards = [
        ("Total Parameter", str(st["total_analytes"])),
        ("Abnormal (L/H)", str(st["abnormal_count"])),
        ("Tinggi (H)", str(st["high_count"])),
        ("Rendah (L)", str(st["low_count"])),
    ]
    cw = (w - 2 * margin - 40) // 4
    for i, (lbl, val) in enumerate(cards):
        cx1 = margin + 12 + i * (cw + 6)
        draw.rounded_rectangle((cx1, sy + 36, cx1 + cw, sy + 84), radius=6, fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        draw.text((cx1 + 10, sy + 42), lbl, fill=muted, font=fonts.tiny)
        draw.text((cx1 + 10, sy + 58), val, fill=ink, font=fonts.h2)

    # Footer
    foot_y = 776
    _draw_qr_placeholder(draw, margin, foot_y, 90, seed=seed)
    draw.text((margin + 106, foot_y + 10), "Verifikasi Laporan Lab Digital (Sintetis)", fill=ink, font=fonts.bold)
    draw.text((margin + 106, foot_y + 34), f"Hash Sampel: {seed % 1000000:06d}-LAB", fill=muted, font=fonts.small)

    sig_x = w - margin - 220
    draw.text((sig_x, foot_y), f"{meta['city']}, {record['doc_date']}", fill=ink, font=fonts.small)
    draw.rectangle((sig_x, foot_y + 24, sig_x + 140, foot_y + 60), outline=(148, 163, 184), width=1)
    draw.text((sig_x + 12, foot_y + 35), "VALIDASI DOKTER", fill=muted, font=fonts.small)
    draw.text((sig_x, foot_y + 72), meta["signatory"], fill=ink, font=fonts.bold)

    draw.line([(margin, 948), (w - margin, 948)], fill=(203, 213, 225), width=1)
    draw.text((margin, 960), "Laporan hasil lab sintetis clean-room NusaDoc v3.0 (ID pasien fiktif, nol PII nyata).", fill=muted, font=fonts.small)
    return img


def _format_chart_num(val: int | float, unit: str) -> str:
    if unit == "%":
        return f"{val}%"
    if isinstance(val, int) or float(val).is_integer():
        return f"{int(val):,}".replace(",", ".")
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _render_bps_chart(
    record: dict[str, Any],
    meta: dict[str, Any],
    fonts: _FontsV3,
    seed: int,
) -> Image.Image:
    w, h = 768, 1024
    img = Image.new("RGB", (w, h), (249, 251, 253))
    draw = ImageDraw.Draw(img)
    ink = (15, 23, 42)
    muted = (82, 96, 114)
    navy = (23, 52, 104)
    margin = 44

    # Header bar
    draw.rectangle((margin, 36, w - margin, 114), fill=navy)
    draw.text((margin + 18, 46), "INFOGRAFIK STATISTIK & EKONOMI INDONESIA", fill=(255, 255, 255), font=fonts.h2)
    draw.text((margin + 18, 78), f"Nomor Rilis: {record['doc_number']}  |  {meta['template_variant_code']}", fill=(219, 234, 254), font=fonts.small)
    badge = f"GRAFIK {record['chart_type'].upper()}"
    bw = draw.textlength(badge, font=fonts.small_bold) + 20
    draw.rounded_rectangle((w - margin - 14 - bw, 74, w - margin - 14, 100), radius=6, fill=(37, 99, 235), outline=(219, 234, 254), width=1)
    draw.text((w - margin - 4 - bw, 80), badge, fill=(255, 255, 255), font=fonts.small_bold)

    # Issuer / Region info card
    y = 128
    draw.rectangle((margin, y, w - margin, y + 92), fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    col2 = w // 2 + 8
    draw.text((margin + 14, y + 10), "INSTANSI / PENERBIT DATA:", fill=muted, font=fonts.tiny)
    iss_fnt = _fit_font(draw, record["issuer_name"], col2 - margin - 26, fonts.bold, fonts.small_bold)
    draw.text((margin + 14, y + 28), record["issuer_name"], fill=ink, font=iss_fnt)
    draw.text((margin + 14, y + 56), f"Reg: {record['issuer_tax_or_reg_id']}", fill=muted, font=fonts.small)

    draw.line([(col2 - 12, y + 10), (col2 - 12, y + 82)], fill=(203, 213, 225), width=1)
    draw.text((col2, y + 10), "CAKUPAN / WILAYAH:", fill=muted, font=fonts.tiny)
    rec_fnt = _fit_font(draw, record["recipient_name"], w - margin - col2 - 14, fonts.bold, fonts.small_bold)
    draw.text((col2, y + 28), record["recipient_name"], fill=ink, font=rec_fnt)
    draw.text((col2, y + 56), f"Tanggal Rilis: {record['doc_date']}", fill=muted, font=fonts.small)

    # Chart Title & Box
    cy = 232
    draw.rectangle((margin, cy, w - margin, 672), fill=(255, 255, 255), outline=(148, 163, 184), width=1)
    title_fnt = _fit_font(draw, meta["chart_title"], w - 2 * margin - 32, fonts.chart_title, fonts.bold)
    draw.text((margin + 16, cy + 14), meta["chart_title"], fill=ink, font=title_fnt)
    draw.text((margin + 16, cy + 42), f"Seri: {meta['series_name']}  |  Satuan: {record['unit']}  |  Tipe: {record['chart_type']}", fill=muted, font=fonts.small)

    palette = [
        (14, 116, 144),
        (37, 99, 235),
        (16, 185, 129),
        (245, 158, 11),
        (139, 92, 246),
    ]
    items = record["line_items"]
    chart_type = record["chart_type"]
    unit = record["unit"]

    if chart_type in ("bar", "line"):
        plot_x1, plot_y1 = margin + 92, cy + 92
        plot_x2, plot_y2 = w - margin - 28, 616
        plot_w = plot_x2 - plot_x1
        plot_h = plot_y2 - plot_y1

        max_v = max(float(it["value"]) for it in items)
        y_top = max_v * 1.18
        if y_top <= 0:
            y_top = 1.0

        # Gridlines and Y-axis ticks
        for k in range(5):
            frac = k / 4.0
            gy = int(plot_y2 - frac * plot_h)
            draw.line([(plot_x1, gy), (plot_x2, gy)], fill=(226, 232, 240), width=1)
            tick_v = round(frac * y_top)
            tick_s = _format_chart_num(tick_v, unit)
            tw = draw.textlength(tick_s, font=fonts.tiny)
            draw.text((plot_x1 - tw - 8, gy - 6), tick_s, fill=muted, font=fonts.tiny)

        draw.line([(plot_x1, plot_y1), (plot_x1, plot_y2), (plot_x2, plot_y2)], fill=(71, 85, 105), width=2)

        n = len(items)
        slot_w = plot_w / max(1, n)
        pts: list[tuple[float, float]] = []
        for idx, it in enumerate(items):
            cx_pt = plot_x1 + (idx + 0.5) * slot_w
            val_f = float(it["value"])
            bar_h = (val_f / y_top) * plot_h
            top_y = plot_y2 - bar_h
            color = palette[idx % len(palette)]
            val_lbl = _format_chart_num(it["value"], unit)

            if chart_type == "bar":
                bw_half = min(38, slot_w * 0.28)
                draw.rounded_rectangle(
                    (cx_pt - bw_half, top_y, cx_pt + bw_half, plot_y2),
                    radius=4,
                    fill=color,
                )
                vw = draw.textlength(val_lbl, font=fonts.small_bold)
                draw.text((cx_pt - vw / 2, top_y - 20), val_lbl, fill=ink, font=fonts.small_bold)
            else:
                pts.append((cx_pt, top_y))

            xlbl = it["label"]
            xw = draw.textlength(xlbl, font=fonts.small_bold)
            draw.text((cx_pt - xw / 2, plot_y2 + 10), xlbl, fill=ink, font=fonts.small_bold)

        if chart_type == "line":
            draw.line(pts, fill=navy, width=4)
            for idx, ((px, py), it) in enumerate(zip(pts, items)):
                color = palette[idx % len(palette)]
                draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color, outline=(255, 255, 255), width=2)
                val_lbl = _format_chart_num(it["value"], unit)
                vw = draw.textlength(val_lbl, font=fonts.small_bold)
                draw.rounded_rectangle((px - vw / 2 - 5, py - 28, px + vw / 2 + 5, py - 10), radius=4, fill=(241, 245, 249), outline=(203, 213, 225), width=1)
                draw.text((px - vw / 2, py - 26), val_lbl, fill=ink, font=fonts.small_bold)

        # Series Legend top-right inside plot card
        lx = w - margin - 200
        ly = cy + 64
        draw.rectangle((lx, ly, lx + 14, ly + 14), fill=navy if chart_type == "line" else palette[0])
        draw.text((lx + 20, ly), f"{meta['series_name']} ({unit})", fill=ink, font=fonts.small_bold)
    else:
        # Pie / Donut chart on left, crisp legend table on right
        cx_pie, cy_pie = margin + 175, cy + 235
        radius = 135
        bbox = (cx_pie - radius, cy_pie - radius, cx_pie + radius, cy_pie + radius)
        total_v = sum(float(it["value"]) for it in items) or 1.0
        start_deg = -90.0
        for idx, it in enumerate(items):
            span = (float(it["value"]) / total_v) * 360.0
            end_deg = start_deg + span
            color = palette[idx % len(palette)]
            draw.pieslice(bbox, start=start_deg, end=end_deg, fill=color, outline=(255, 255, 255), width=3)

            mid_rad = math.radians((start_deg + end_deg) / 2.0)
            lx_p = cx_pie + math.cos(mid_rad) * (radius * 0.64)
            ly_p = cy_pie + math.sin(mid_rad) * (radius * 0.64)
            plbl = f"{it['value']}%"
            pw = draw.textlength(plbl, font=fonts.bold)
            draw.text((lx_p - pw / 2, ly_p - 8), plbl, fill=(255, 255, 255), font=fonts.bold)
            start_deg = end_deg

        # Right-hand Legend Box
        leg_x = margin + 355
        leg_y = cy + 120
        draw.text((leg_x, leg_y - 26), f"Legenda: {meta['series_name']} ({unit})", fill=ink, font=fonts.bold)
        for idx, it in enumerate(items):
            ry = leg_y + idx * 52
            color = palette[idx % len(palette)]
            draw.rounded_rectangle((leg_x, ry, w - margin - 20, ry + 42), radius=6, fill=(248, 250, 252), outline=(203, 213, 225), width=1)
            draw.rectangle((leg_x + 12, ry + 12, leg_x + 30, ry + 30), fill=color)
            draw.text((leg_x + 42, ry + 12), it["label"], fill=ink, font=fonts.bold)
            vtxt = _format_chart_num(it["value"], unit)
            vw = draw.textlength(vtxt, font=fonts.bold)
            draw.text((w - margin - 34 - vw, ry + 12), vtxt, fill=navy, font=fonts.bold)

    # Bottom KPI Summary Cards
    st = record["summary_stats"]
    sy = 688
    draw.rectangle((margin, sy, w - margin, sy + 82), fill=(241, 245, 249), outline=(148, 163, 184), width=1)
    kpis = [
        ("Total / Jumlah", _format_chart_num(st["total_or_sum"], unit)),
        ("Rata-rata", _format_chart_num(st["mean"], unit)),
        (f"Min ({st['min_label']})", _format_chart_num(st["min_value"], unit)),
        (f"Maks ({st['max_label']})", _format_chart_num(st["max_value"], unit)),
    ]
    kw = (w - 2 * margin - 34) // 4
    for i, (klbl, kval) in enumerate(kpis):
        kx1 = margin + 8 + i * (kw + 6)
        draw.rounded_rectangle((kx1, sy + 10, kx1 + kw, sy + 72), radius=6, fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        lbl_fnt = _fit_font(draw, klbl, kw - 14, fonts.tiny_bold, fonts.tiny)
        draw.text((kx1 + 8, sy + 16), klbl, fill=muted, font=lbl_fnt)
        val_fnt = _fit_font(draw, kval, kw - 14, fonts.h2, fonts.bold)
        draw.text((kx1 + 8, sy + 38), kval, fill=navy, font=val_fnt)

    # Footer
    foot_y = 792
    _draw_qr_placeholder(draw, margin, foot_y, 88, seed=seed)
    draw.text((margin + 104, foot_y + 10), "Rilis Infografis Statistik (Sintetis)", fill=ink, font=fonts.bold)
    draw.text((margin + 104, foot_y + 34), f"Kode Arsip: {seed % 1000000:06d}-BPS", fill=muted, font=fonts.small)

    sig_x = w - margin - 220
    draw.text((sig_x, foot_y), f"{meta['city']}, {record['doc_date']}", fill=ink, font=fonts.small)
    draw.rectangle((sig_x, foot_y + 24, sig_x + 140, foot_y + 58), outline=(148, 163, 184), width=1)
    draw.text((sig_x + 12, foot_y + 34), "RILIS TERVERIFIKASI", fill=muted, font=fonts.small)
    draw.text((sig_x, foot_y + 70), meta["signatory"], fill=ink, font=fonts.bold)

    draw.line([(margin, 948), (w - margin, 948)], fill=(203, 213, 225), width=1)
    draw.text((margin, 960), "Infografis sintetis clean-room NusaDoc v3.0 (data statistik fiktif untuk benchmark VLM).", fill=muted, font=fonts.small)
    return img


def generate_document_sample_v3(
    split: str,
    genre: str,
    sample_idx: int,
    seed: int,
) -> tuple[Image.Image, dict[str, Any]]:
    """Generate one `(PIL.Image, dataset_row)` clean-room NusaDoc v3.0 synthetic sample across 12 genres."""
    fonts = _get_fonts_v3()
    rng = random.Random(seed)
    record, meta = sample_structured_record_v3(split=split, genre=genre, sample_idx=sample_idx, rng=rng)

    if genre == "struk_pos_umkm":
        raw_img = _render_thermal_receipt(record, meta, fonts, seed=seed)
    elif genre in V3_SHARED_9_GENRES:
        raw_img = _render_a4_document(record, meta, fonts, seed=seed, rng=rng)
    elif genre == "formulir_tulisan_tangan":
        raw_img = _render_handwritten_form(record, meta, fonts, seed=seed, rng=rng)
    elif genre == "hasil_lab_medis":
        raw_img = _render_lab_report(record, meta, fonts, seed=seed)
    elif genre == "grafik_infografis_bps":
        raw_img = _render_bps_chart(record, meta, fonts, seed=seed)
    else:
        raise ValueError(f"Unsupported NusaDoc v3 genre: {genre!r}")

    final_img, effects = apply_scan_degradation_v3(raw_img, split=split, genre=genre, rng=rng)
    sample_id = f"{split}__{genre}__{sample_idx:04d}"
    row = {
        "id": sample_id,
        "split": split,
        "doc_type": genre,
        "issuer_name": record["issuer_name"],
        "recipient_name": record["recipient_name"],
        "doc_number": record["doc_number"],
        "template_signature": meta["template_signature"],
        "ground_truth_json": meta["json_text"],
        "effects": effects,
        "width": final_img.width,
        "height": final_img.height,
        "seed": seed,
    }
    return final_img, row
