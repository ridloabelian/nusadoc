"""Crisp Indonesian document canvas renderer aligned to Qwen3-VL 32-multiple image dimensions."""

from __future__ import annotations

import random
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .degradations import apply_scan_degradation
from .templates import format_idr, sample_structured_record

_FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/opensans/OpenSans-Regular.ttf",
]
_FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/opensans/OpenSans-Bold.ttf",
]
_FONT_MONO_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _pick_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class _Fonts:
    def __init__(self) -> None:
        self.title = _pick_font(_FONT_BOLD_CANDIDATES, 22)
        self.h2 = _pick_font(_FONT_BOLD_CANDIDATES, 17)
        self.body = _pick_font(_FONT_REG_CANDIDATES, 15)
        self.bold = _pick_font(_FONT_BOLD_CANDIDATES, 15)
        self.small = _pick_font(_FONT_REG_CANDIDATES, 13)
        self.small_bold = _pick_font(_FONT_BOLD_CANDIDATES, 12)
        self.mono = _pick_font(_FONT_MONO_CANDIDATES, 16)
        self.mono_bold = _pick_font(_FONT_BOLD_CANDIDATES, 17)


def _draw_qr_placeholder(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, seed: int) -> None:
    rng = random.Random(seed)
    cell = max(3, size // 11)
    draw.rectangle((x, y, x + size, y + size), outline=(30, 30, 30), width=1, fill=(255, 255, 255))
    for r in range(11):
        for c in range(11):
            in_corner = (r < 3 and c < 3) or (r < 3 and c > 7) or (r > 7 and c < 3)
            if in_corner or rng.random() < 0.45:
                px = x + 3 + c * cell
                py = y + 3 + r * cell
                if px + cell < x + size - 2 and py + cell < y + size - 2:
                    draw.rectangle((px, py, px + cell - 1, py + cell - 1), fill=(25, 25, 25))


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: float,
    primary: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fallback: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return primary if draw.textlength(text, font=primary) <= max_width else fallback


def _render_thermal_receipt(
    record: dict[str, Any],
    meta: dict[str, Any],
    fonts: _Fonts,
    seed: int,
) -> Image.Image:
    w, h = 544, 960  # Exact multiple of 32 for Qwen3-VL
    img = Image.new("RGB", (w, h), (249, 249, 246))
    draw = ImageDraw.Draw(img)
    ink = (28, 30, 34)
    muted = (90, 95, 102)

    y = 44
    title = record["issuer_name"].upper()
    tw = draw.textlength(title, font=fonts.mono_bold)
    draw.text(((w - tw) / 2, y), title, fill=ink, font=fonts.mono_bold)
    y += 28

    addr = textwrap.shorten(meta["address"], width=48, placeholder="...")
    aw = draw.textlength(addr, font=fonts.small)
    draw.text(((w - aw) / 2, y), addr, fill=muted, font=fonts.small)
    y += 22

    reg = f"NPWP/REG: {record['issuer_tax_or_reg_id']}"
    rw = draw.textlength(reg, font=fonts.small)
    draw.text(((w - rw) / 2, y), reg, fill=muted, font=fonts.small)
    y += 26

    draw.text((34, y), "=" * 46, fill=ink, font=fonts.mono)
    y += 26
    draw.text((34, y), f"No Struk : {record['doc_number']}", fill=ink, font=fonts.mono)
    y += 24
    draw.text((34, y), f"Tanggal  : {record['doc_date']}", fill=ink, font=fonts.mono)
    y += 24
    draw.text((34, y), f"Pelanggan: {record['recipient_name']}", fill=ink, font=fonts.mono)
    y += 26
    draw.text((34, y), "-" * 46, fill=ink, font=fonts.mono)
    y += 28

    for item in record["line_items"]:
        desc = textwrap.shorten(item["description"], width=42, placeholder="..")
        draw.text((34, y), desc, fill=ink, font=fonts.mono)
        y += 24
        qty_price = f"  {item['qty']} x {format_idr(item['unit_price_idr'])}"
        amt_str = format_idr(item["amount_idr"])
        draw.text((34, y), qty_price, fill=muted, font=fonts.mono)
        amt_w = draw.textlength(amt_str, font=fonts.mono)
        draw.text((w - 34 - amt_w, y), amt_str, fill=ink, font=fonts.mono)
        y += 30

    draw.text((34, y), "-" * 46, fill=ink, font=fonts.mono)
    y += 28

    rows = [
        ("SUBTOTAL", format_idr(record["subtotal_idr"])),
        (meta["tax_label"].upper(), format_idr(record["tax_or_deduction_idr"])),
        ("TOTAL BAYAR", format_idr(record["total_idr"])),
    ]
    for idx, (lbl, val) in enumerate(rows):
        fnt = fonts.mono_bold if idx == 2 else fonts.mono
        draw.text((34, y), lbl, fill=ink, font=fnt)
        vw = draw.textlength(val, font=fnt)
        draw.text((w - 34 - vw, y), val, fill=ink, font=fnt)
        y += 30

    y += 10
    draw.text((34, y), "=" * 46, fill=ink, font=fonts.mono)
    y += 30
    _draw_qr_placeholder(draw, (w - 86) // 2, y, 86, seed=seed)
    y += 102
    foot = "Terima Kasih Atas Kunjungan Anda"
    fw = draw.textlength(foot, font=fonts.small)
    draw.text(((w - fw) / 2, y), foot, fill=muted, font=fonts.small)
    return img


def _render_a4_document(
    record: dict[str, Any],
    meta: dict[str, Any],
    fonts: _Fonts,
    seed: int,
    rng: random.Random,
) -> Image.Image:
    w, h = 768, 1024  # Exact multiple of 32 for Qwen3-VL
    img = Image.new("RGB", (w, h), (252, 251, 248))
    draw = ImageDraw.Draw(img)
    ink = (24, 28, 36)
    muted = (82, 90, 104)
    doc_type = record["doc_type"]

    accent = {
        "faktur_pajak_ppn": (20, 74, 138),
        "invoice_b2b_kwitansi": (17, 94, 89),
        "slip_gaji_pph21": (55, 48, 163),
        "nota_retribusi_pemda": (124, 45, 18),
        "surat_resmi_sk_disposisi": (30, 41, 59),
        "rekening_koran_mutasi": (15, 62, 118),
        "surat_jalan_logistik": (154, 52, 18),
        "formulir_layanan_bpjs_publik": (6, 95, 70),
    }[doc_type]

    title_map = {
        "faktur_pajak_ppn": "FAKTUR PAJAK ELEKTRONIK (PPN)",
        "invoice_b2b_kwitansi": "INVOICE PENAGIHAN / KWITANSI",
        "slip_gaji_pph21": "SLIP GAJI KARYAWAN & PPh 21",
        "nota_retribusi_pemda": "SURAT KETETAPAN RETRIBUSI DAERAH (SKRD)",
        "surat_resmi_sk_disposisi": "SURAT KEPUTUSAN ANGGARAN / DISPOSISI",
        "rekening_koran_mutasi": "REKENING KORAN & MUTASI TRANSAKSI",
        "surat_jalan_logistik": "SURAT JALAN PENGIRIMAN LOGISTIK",
        "formulir_layanan_bpjs_publik": "FORMULIR LAYANAN JAMINAN SOSIAL / BPJS",
    }

    badge_map = {
        "faktur_pajak_ppn": "e-FAKTUR PPN",
        "invoice_b2b_kwitansi": "INVOICE B2B",
        "slip_gaji_pph21": "PAYROLL PPh 21",
        "nota_retribusi_pemda": "SKRD PEMDA",
        "surat_resmi_sk_disposisi": "SK ANGGARAN",
        "rekening_koran_mutasi": "MUTASI KREDIT",
        "surat_jalan_logistik": "DO / LOGISTIK",
        "formulir_layanan_bpjs_publik": "LAYANAN JKN / BPJS",
    }

    margin = 44
    # Header bar + genre badge pill
    draw.rectangle((margin, 38, w - margin, 114), fill=accent)
    doc_title = title_map[doc_type]
    title_fnt = _fit_font(draw, doc_title, w - 2 * margin - 36, fonts.title, fonts.h2)
    draw.text((margin + 18, 48), doc_title, fill=(255, 255, 255), font=title_fnt)
    draw.text((margin + 18, 82), f"Nomor Dokumen: {record['doc_number']}", fill=(226, 232, 240), font=fonts.small)

    badge_txt = badge_map[doc_type]
    bw = draw.textlength(badge_txt, font=fonts.small_bold) + 20
    bx2 = w - margin - 14
    bx1 = bx2 - bw
    badge_bg = tuple(min(255, c + 34) for c in accent)
    draw.rounded_rectangle((bx1, 77, bx2, 103), radius=6, fill=badge_bg, outline=(226, 232, 240), width=1)
    draw.text((bx1 + 10, 83), badge_txt, fill=(255, 255, 255), font=fonts.small_bold)

    # Issuer & Recipient two-column block
    party_labels = {
        "rekening_koran_mutasi": ("BANK PENERBIT / CABANG:", "PEMILIK REKENING:"),
        "surat_jalan_logistik": ("EKSPEDISI / PENGIRIM:", "TUJUAN / PENERIMA BARANG:"),
        "formulir_layanan_bpjs_publik": ("FASILITAS / UNIT LAYANAN:", "PESERTA / PEMOHON:"),
    }
    issuer_lbl, recip_lbl = party_labels.get(doc_type, ("PENERBIT / INSTANSI:", "KEPADA / PENERIMA:"))

    y = 136
    draw.rectangle((margin, y, w - margin, y + 118), outline=(203, 213, 225), width=1, fill=(248, 250, 252))
    col2 = w // 2 + 12
    left_w = col2 - 24 - (margin + 14)
    right_w = (w - margin - 12) - col2

    draw.text((margin + 14, y + 12), issuer_lbl, fill=muted, font=fonts.small)
    iss_fnt = _fit_font(draw, record["issuer_name"], left_w, fonts.h2, fonts.bold)
    draw.text((margin + 14, y + 33), record["issuer_name"], fill=ink, font=iss_fnt)
    draw.text((margin + 14, y + 58), f"ID/NPWP: {record['issuer_tax_or_reg_id']}", fill=ink, font=fonts.body)
    draw.text((margin + 14, y + 82), textwrap.shorten(meta["address"], width=42, placeholder="..."), fill=muted, font=fonts.small)

    draw.line([(col2 - 12, y + 10), (col2 - 12, y + 108)], fill=(203, 213, 225), width=1)
    draw.text((col2, y + 12), recip_lbl, fill=muted, font=fonts.small)
    rec_fnt = _fit_font(draw, record["recipient_name"], right_w, fonts.h2, fonts.bold)
    draw.text((col2, y + 33), record["recipient_name"], fill=ink, font=rec_fnt)
    draw.text((col2, y + 58), f"Tanggal: {record['doc_date']}", fill=ink, font=fonts.body)
    draw.text((col2, y + 82), "Mata Uang: IDR (Rupiah)", fill=muted, font=fonts.small)

    # Authentic genre metadata strip for new v2 genres
    if doc_type in ("rekening_koran_mutasi", "surat_jalan_logistik", "formulir_layanan_bpjs_publik"):
        ribbon_y = 260
        ribbon_bg = tuple(min(255, int(238 + (c / 255.0) * 14)) for c in accent)
        draw.rectangle((margin, ribbon_y, w - margin, ribbon_y + 24), fill=ribbon_bg, outline=(203, 213, 225), width=1)
        if doc_type == "rekening_koran_mutasi":
            ribbon_txt = (
                f"Periode Mutasi: {meta.get('period_label', record['doc_date'])}  |  "
                f"Rekening: {meta.get('account_mask', '****-101')}  |  Status: TERVERIFIKASI"
            )
        elif doc_type == "surat_jalan_logistik":
            ribbon_txt = (
                f"Armada: {meta.get('fleet', 'Truk Box CDE')}  |  "
                f"Rute: {meta.get('route', meta['city'])}  |  Dokumen Resmi Pengiriman"
            )
        else:
            ribbon_txt = (
                f"Segmen: {meta.get('service_tier', 'PBPU / Mandiri')}  |  "
                "Kanal: Layanan Terpadu JKN  |  Status: AKTIF"
            )
        draw.text((margin + 12, ribbon_y + 5), ribbon_txt, fill=accent, font=fonts.small_bold)

    # Table header with widened description column (col_qty = margin + 390)
    y = 292
    col_desc = margin + 12
    col_qty = margin + 390
    col_unit = margin + 444
    col_amt = w - margin - 12

    desc_hdr_map = {
        "rekening_koran_mutasi": "Uraian Transaksi / Mutasi Kredit",
        "surat_jalan_logistik": "Nama Muatan / Rincian Kargo",
        "formulir_layanan_bpjs_publik": "Jenis Layanan / Iuran Kepesertaan",
    }
    desc_hdr = desc_hdr_map.get(doc_type, "Uraian / Komponen")

    draw.rectangle((margin, y, w - margin, y + 34), fill=(226, 232, 240), outline=(148, 163, 184), width=1)
    draw.text((col_desc, y + 8), desc_hdr, fill=ink, font=fonts.bold)
    draw.text((col_qty, y + 8), "Qty", fill=ink, font=fonts.bold)
    draw.text((col_unit, y + 8), "Harga Satuan", fill=ink, font=fonts.bold)
    lbl_amt = "Jumlah (IDR)"
    draw.text((col_amt - draw.textlength(lbl_amt, font=fonts.bold), y + 8), lbl_amt, fill=ink, font=fonts.bold)

    y += 34
    with_dash = rng.random() < 0.35
    for idx, item in enumerate(record["line_items"]):
        row_h = 46
        bg = (255, 255, 255) if idx % 2 == 0 else (248, 250, 252)
        draw.rectangle((margin, y, w - margin, y + row_h), fill=bg, outline=(203, 213, 225), width=1)

        desc_lines = textwrap.wrap(item["description"], width=48)[:2]
        dy = y + 7 if len(desc_lines) > 1 else y + 14
        for dl in desc_lines:
            draw.text((col_desc, dy), dl, fill=ink, font=fonts.small if len(desc_lines) > 1 else fonts.body)
            dy += 16

        draw.text((col_qty + 8, y + 14), str(item["qty"]), fill=ink, font=fonts.body)
        unit_s = format_idr(item["unit_price_idr"], with_dash=False)
        draw.text((col_unit, y + 14), unit_s, fill=ink, font=fonts.body)
        amt_s = format_idr(item["amount_idr"], with_dash=with_dash)
        draw.text((col_amt - draw.textlength(amt_s, font=fonts.bold), y + 14), amt_s, fill=ink, font=fonts.bold)
        y += row_h

    # Summary financial box
    y += 24
    box_x1 = w // 2 - 20
    box_x2 = w - margin
    draw.rectangle((box_x1, y, box_x2, y + 124), outline=(148, 163, 184), width=1, fill=(248, 250, 252))

    summary_labels = {
        "rekening_koran_mutasi": ("Total Mutasi Kredit", "SALDO BERSIH MUTASI"),
        "surat_jalan_logistik": ("Subtotal Nilai Muatan", "TOTAL NILAI PENGIRIMAN"),
        "formulir_layanan_bpjs_publik": ("Subtotal Tagihan Layanan", "TOTAL PEMBAYARAN"),
    }
    sub_lbl, tot_lbl = summary_labels.get(doc_type, ("Subtotal Bruto", "TOTAL AKHIR"))

    prefix_tax = "-" if meta["is_deduction"] else ""
    summary_rows = [
        (sub_lbl, format_idr(record["subtotal_idr"], with_dash=with_dash), False),
        (meta["tax_label"], f"{prefix_tax}{format_idr(record['tax_or_deduction_idr'])}", False),
        (tot_lbl, format_idr(record["total_idr"], with_dash=with_dash), True),
    ]
    sy = y + 14
    for lbl, val, is_tot in summary_rows:
        fnt = fonts.h2 if is_tot else fonts.body
        if is_tot:
            draw.line([(box_x1 + 12, sy - 6), (box_x2 - 12, sy - 6)], fill=accent, width=2)
        draw.text((box_x1 + 14, sy), lbl, fill=accent if is_tot else ink, font=fnt)
        vw = draw.textlength(val, font=fnt)
        draw.text((box_x2 - 14 - vw, sy), val, fill=accent if is_tot else ink, font=fnt)
        sy += 36

    # QR Verification + Signature block at footer
    foot_y = 780
    _draw_qr_placeholder(draw, margin, foot_y, 92, seed=seed)
    draw.text((margin + 108, foot_y + 12), "Verifikasi Dokumen Digital (Sintetis)", fill=ink, font=fonts.bold)
    draw.text((margin + 108, foot_y + 36), f"Kode Hash: {seed % 1000000:06d}-{doc_type[:4].upper()}", fill=muted, font=fonts.small)

    stamp_box_map = {
        "rekening_koran_mutasi": "VALIDASI BANK",
        "surat_jalan_logistik": "SERAH TERIMA",
        "formulir_layanan_bpjs_publik": "OTORISASI JKN",
    }
    stamp_box_lbl = stamp_box_map.get(doc_type, "MATERAI")

    sig_x = w - margin - 220
    draw.text((sig_x, foot_y), f"{meta['city']}, {record['doc_date']}", fill=ink, font=fonts.small)
    box_w = max(92, int(draw.textlength(stamp_box_lbl, font=fonts.small) + 24))
    draw.rectangle((sig_x, foot_y + 24, sig_x + box_w, foot_y + 62), outline=(148, 163, 184), width=1)
    draw.text((sig_x + 12, foot_y + 36), stamp_box_lbl, fill=muted, font=fonts.small)
    draw.text((sig_x, foot_y + 76), meta["signatory"], fill=ink, font=fonts.bold)
    draw.line([(margin, 948), (w - margin, 948)], fill=(203, 213, 225), width=1)
    draw.text((margin, 960), "Dokumen sintetis clean-room untuk benchmark NusaDoc v2.0 OCR Indonesia (bebas PII nyata).", fill=muted, font=fonts.small)
    return img


_FONTS_CACHE: _Fonts | None = None


def generate_document_sample(
    split: str,
    genre: str,
    sample_idx: int,
    seed: int,
) -> tuple[Image.Image, dict[str, Any]]:
    """Generate one `(PIL.Image, dataset_row)` clean-room synthetic Indonesian document sample."""
    global _FONTS_CACHE
    if _FONTS_CACHE is None:
        _FONTS_CACHE = _Fonts()

    rng = random.Random(seed)
    record, meta = sample_structured_record(split=split, genre=genre, sample_idx=sample_idx, rng=rng)

    if genre == "struk_pos_umkm":
        raw_img = _render_thermal_receipt(record, meta, _FONTS_CACHE, seed=seed)
    else:
        raw_img = _render_a4_document(record, meta, _FONTS_CACHE, seed=seed, rng=rng)

    final_img, effects = apply_scan_degradation(raw_img, split=split, genre=genre, rng=rng)
    sample_id = f"{split}__{genre}__{sample_idx:04d}"
    row = {
        "id": sample_id,
        "split": split,
        "doc_type": genre,
        "issuer_name": record["issuer_name"],
        "doc_number": record["doc_number"],
        "ground_truth_json": meta["json_text"],
        "effects": effects,
        "width": final_img.width,
        "height": final_img.height,
        "seed": seed,
    }
    return final_img, row
