"""Disjoint 12-genre synthetic Indonesian document, handwritten form, lab report, and BPS chart schemas (NusaDoc v3.0)."""

from __future__ import annotations

import json
import random
from typing import Any

from .templates import (
    DOC_GENRES as V2_DOC_GENRES,
    _MONTHS_ID,
    format_idr,
    sample_structured_record as sample_v2_structured_record,
)

V3_VERSION = "3.0.0"

V3_SHARED_9_GENRES: tuple[str, ...] = V2_DOC_GENRES
V3_NEW_3_GENRES: tuple[str, ...] = (
    "formulir_tulisan_tangan",
    "hasil_lab_medis",
    "grafik_infografis_bps",
)
V3_DOC_GENRES: tuple[str, ...] = V3_SHARED_9_GENRES + V3_NEW_3_GENRES

V3_FINANCIAL_AND_FORM_GENRES: tuple[str, ...] = V3_SHARED_9_GENRES + ("formulir_tulisan_tangan",)

V3_SPLIT_SPEC: dict[str, dict[str, int]] = {
    "train": {g: 180 for g in V3_DOC_GENRES},
    "validation": {g: 24 for g in V3_DOC_GENRES},
    "test_clean": {g: 12 for g in V3_DOC_GENRES},
    "test_stamp_skew_degraded": {g: 12 for g in V3_DOC_GENRES},
    "test_camera_perspective_shadow": {g: 12 for g in V3_DOC_GENRES},
}

V3_ALL_SPLITS: tuple[str, ...] = tuple(V3_SPLIT_SPEC.keys())

V3_PROMPT_TEMPLATE = (
    "Ekstrak seluruh data dokumen, formulir tulisan tangan, hasil laboratorium medis, atau grafik infografis Indonesia ini "
    "ke SATU objek JSON ringkas satu baris (tanpa indentasi atau teks di luar JSON). "
    f"Kunci umum wajib: doc_type (salah satu dari {', '.join(V3_DOC_GENRES)}), "
    "issuer_name, issuer_tax_or_reg_id, doc_number (persis tanda titik/garis miring/strip pada dokumen), "
    "doc_date (persis format tanggal Indonesia pada dokumen), recipient_name, line_items, dan summary_markdown. "
    "Untuk 9 genre keuangan/administrasi serta formulir_tulisan_tangan: line_items berupa list objek "
    "{description, qty, unit_price_idr, amount_idr} integer IDR, ditambah subtotal_idr (integer), "
    "tax_or_deduction_idr (integer non-negatif), total_idr (integer), currency (\"IDR\")"
    " (serta form_category untuk formulir_tulisan_tangan). "
    "Untuk hasil_lab_medis: tambahkan patient_id, line_items berupa list objek "
    "{analyte, value, unit, ref_range, flag (\"L\"/\"H\"/\"normal\")}, serta summary_stats "
    "{total_analytes, abnormal_count, high_count, low_count}. "
    "Untuk grafik_infografis_bps: tambahkan chart_type (\"bar\"/\"line\"/\"pie\"), unit, "
    "line_items berupa list objek {series, label, value, unit}, serta summary_stats "
    "{total_or_sum, mean, min_label, min_value, max_label, max_value}."
)

_V3_PARTITIONS: dict[str, int] = {
    "train": 0,
    "validation": 1,
    "test_clean": 2,
    "test_stamp_skew_degraded": 3,
    "test_camera_perspective_shadow": 4,
}

_V2_SPLIT_ALIAS: dict[str, str] = {
    "train": "train",
    "validation": "validation",
    "test_clean": "test_clean_tables_idr",
    "test_stamp_skew_degraded": "test_stamp_skew_degraded",
    "test_camera_perspective_shadow": "test_camera_perspective_shadow",
}

_V3_CITIES: dict[int, list[str]] = {
    0: ["Bandung Barat", "Semarang Selatan", "Yogyakarta", "Malang", "Bekasi"],
    1: ["Cirebon", "Surakarta", "Sidoarjo"],
    2: ["Tangerang Selatan", "Bogor", "Denpasar"],
    3: ["Balikpapan", "Makassar", "Medan"],
    4: ["Palembang", "Pontianak", "Padang"],
}

_V3_SPLIT_ADDR_PREFIX: dict[int, str] = {0: "VA", 1: "VB", 2: "VC", 3: "VD", 4: "VE"}

# Disjoint template form-code variants across partitions (zero template overlap across splits)
_TEMPLATE_VARIANT_BANDS: dict[int, list[tuple[str, str]]] = {
    0: [("FORMAT ARSIP PRIMER", "ND3-A1"), ("STANDAR OPERASIONAL", "ND3-A2"), ("SERI REGISTRASI INTI", "ND3-A3")],
    1: [("FORMAT KENDALI MUTU", "ND3-B1"), ("SERI KALIBRASI DATA", "ND3-B2"), ("VERIFIKASI INTERNAL", "ND3-B3")],
    2: [("FORMAT EKSTRAKSI BERSIH", "ND3-C1"), ("SERI DOKUMEN BAKU", "ND3-C2"), ("ARSIP ELEKTRONIK", "ND3-C3")],
    3: [("FORMAT SALINAN RESMI", "ND3-D1"), ("SERI LEGALISIR UNIT", "ND3-D2"), ("DOKUMEN TERVALIDASI", "ND3-D3")],
    4: [("FORMAT REKAM LAPANGAN", "ND3-E1"), ("SERI BUKTI FISIK", "ND3-E2"), ("DOKUMEN MOBILITAS", "ND3-E3")],
}

# Genre 10: formulir_tulisan_tangan (strictly disjoint across partitions 0..4)
_HANDWRITTEN_UNITS: dict[int, list[tuple[str, str]]] = {
    0: [
        ("Klinik Pratama Sintetis Melati", "klinik"),
        ("SDN Harapan Nusantara 01", "sekolah"),
        ("Sentra UMKM Karya Mandiri", "umkm"),
        ("Kantor Desa Sukamaju Utara", "desa"),
    ],
    1: [
        ("Balai Pengobatan Harmoni Barat", "klinik"),
        ("SMK Bina Teknika Surakarta", "sekolah"),
        ("Paguyuban UMKM Tunas Mekar", "umkm"),
        ("Kantor Kelurahan Tirta Sari", "desa"),
    ],
    2: [
        ("Klinik Umum Cendana Timur", "klinik"),
        ("SMP Karya Bangsa 03 Bogor", "sekolah"),
        ("Koperasi UMKM Mulia Abadi", "umkm"),
        ("Kantor Desa Sumber Rezeki", "desa"),
    ],
    3: [
        ("Poskesdes Anggrek Selatan", "klinik"),
        ("SMA Prestasi Khatulistiwa", "sekolah"),
        ("Usaha Mikro Mitra Sejati", "umkm"),
        ("Kantor Desa Karang Indah", "desa"),
    ],
    4: [
        ("Klinik Utama Pelita Sabana", "klinik"),
        ("Madrasah Aliyah Baruna Jaya", "sekolah"),
        ("Sentra Kuliner Pangan Asri", "umkm"),
        ("Kantor Desa Mekar Sentosa", "desa"),
    ],
}

_HANDWRITTEN_APPLICANTS: dict[int, list[str]] = {
    0: ["Sdr. Bagus Pratama", "Sdri. Nadia Kusuma", "Sdr. Fajar Ramadhan", "Sdri. Kartika Wulandari"],
    1: ["Sdr. Ilham Saputra", "Sdri. Putri Maharani", "Sdr. Dimas Wijaya", "Sdri. Laila Rahmawati"],
    2: ["Sdr. Yoga Mahendra", "Sdri. Citra Lestari", "Sdr. Rendi Kurniawan", "Sdri. Melisa Permata"],
    3: ["Sdr. Arif Hidayat", "Sdri. Sekar Ayuningtyas", "Sdr. Galih Setiawan", "Sdri. Wulan Sari"],
    4: ["Sdr. Bayu Nugroho", "Sdri. Tania Oktaviani", "Sdr. Reza Pahlevi", "Sdri. Intan Puspita"],
}

_HANDWRITTEN_ITEMS: dict[int, dict[str, list[tuple[str, int]]]] = {
    0: {
        "klinik": [("Registrasi Pasien Rawat Jalan", 25000), ("Pemeriksaan Dokter Umum", 65000), ("Paket Obat Dasar 3 Hari", 45000)],
        "sekolah": [("Iuran Kegiatan Praktikum Semester", 120000), ("Modul LKS & Buku Kerja", 85000), ("Kartu Pelajar & Atribut", 35000)],
        "umkm": [("Pendaftaran Lapak Bazar Harian", 75000), ("Cetak Kemasan Stiker 100 lbr", 95000), ("Kurasi Produk Pangan Lokal", 50000)],
        "desa": [("Legalisasi Surat Pengantar Usaha", 15000), ("Administrasi Peta Bidang Warga", 40000), ("Iuran Kebersihan Lingkungan", 25000)],
    },
    1: {
        "klinik": [("Kartu Berobat & Skrining Tensi", 20000), ("Konsultasi Kesehatan Keluarga", 70000), ("Vitamin & Suplemen Harian", 55000)],
        "sekolah": [("Biaya Ujian Kompetensi Kejuruan", 150000), ("Seragam Olahraga Sekolah", 110000), ("Buku Panduan Praktek", 45000)],
        "umkm": [("Sewa Tenda Pameran Akhir Pekan", 90000), ("Pelatihan Pembukuan Kas Mikro", 60000), ("Label Halal & Kemasan Pouch", 80000)],
        "desa": [("Pencatatan Surat Keterangan Domisili", 10000), ("Verifikasi Berkas Ahli Waris", 35000), ("Retribusi Balai Pertemuan", 50000)],
    },
    2: {
        "klinik": [("Pendaftaran Poli Gigi Umum", 30000), ("Tindakan Pembersihan Karang", 140000), ("Obat Kumur Antiseptik", 38000)],
        "sekolah": [("Dana Kegiatan Ekstrakurikuler", 95000), ("Paket Buku Mata Pelajaran", 125000), ("Foto Rapor & Sampul", 30000)],
        "umkm": [("Registrasi Gerai Kuliner Rakyat", 85000), ("Kotak Kemasan Kraft 50 pcs", 70000), ("Sertifikasi Kebersihan Gerai", 55000)],
        "desa": [("Pengurusan Surat Izin Keramaian", 20000), ("Administrasi Keterangan Usaha", 25000), ("Swadaya Perawatan Jalan Desa", 45000)],
    },
    3: {
        "klinik": [("Pemeriksaan Ibu & Balita", 50000), ("Layanan Imunisasi Dasar", 45000), ("Kapsul Gizi & Tablet Tambah Darah", 30000)],
        "sekolah": [("Biaya Laboratorium Sains SMA", 130000), ("Paket Tryout Persiapan Ujian", 75000), ("Iuran Perpustakaan Tahunan", 40000)],
        "umkm": [("Sewa Booth Koperasi Wilayah", 100000), ("Kemasan Botol Kaca 40 pcs", 90000), ("Pendampingan Foto Produk", 65000)],
        "desa": [("Pencatatan Mutasi Warga Baru", 15000), ("Legalisasi Salinan Akta Tanah", 50000), ("Kontribusi Pos Keamanan Desa", 30000)],
    },
    4: {
        "klinik": [("Registrasi Unit Gawat Ringan", 35000), ("Perawatan Luka & Perban Steril", 85000), ("Resep Antibiotik Topikal", 48000)],
        "sekolah": [("Biaya Bimbingan Bahasa & Sains", 115000), ("Kit Alat Tulis Ujian Akhir", 55000), ("Iuran Karya Wisata Edukasi", 140000)],
        "umkm": [("Biaya Etalase Sentra Jajanan", 80000), ("Kardus Pengiriman 30 pcs", 65000), ("Uji Daya Simpan Kemasan", 75000)],
        "desa": [("Surat Keterangan Usaha Mikro", 15000), ("Pencatatan Sewa Lahan Kas Desa", 60000), ("Iuran Saluran Irigasi Warga", 35000)],
    },
}

_HANDWRITTEN_CODES = {0: "KLK", 1: "BRK", 2: "TIM", 3: "SLT", 4: "SBN"}

# Genre 11: hasil_lab_medis (zero real PII; synthetic patient IDs only)
_LAB_ISSUERS: dict[int, list[str]] = {
    0: ["Lab Klinik Sintetis Medika", "Laboratorium Diagnostik Nusantara", "Unit Lab RS Sintetis Utara"],
    1: ["Lab Klinik Pelita Cirebon", "Laboratorium Kesehatan Surakarta", "Unit Patologi Sidoarjo"],
    2: ["Lab Klinik Dharma Denpasar", "Laboratorium Utama Bogor", "Unit Lab Medika Tangerang"],
    3: ["Lab Klinik Khatulistiwa Balikpapan", "Laboratorium Prima Makassar", "Unit Lab Nusantara Medan"],
    4: ["Lab Klinik Sabana Palembang", "Laboratorium Baruna Pontianak", "Unit Patologi Padang"],
}

_LAB_CODES = {0: "LABA", 1: "LABB", 2: "LABC", 3: "LABD", 4: "LABE"}

_LAB_PATIENT_PREFIX = {0: "SYN-P1", 1: "SYN-P2", 2: "SYN-P3", 3: "SYN-P4", 4: "SYN-P5"}

_LAB_DOCTORS: dict[int, list[str]] = {
    0: ["dr. Danang Prasetyo, Sp.PK", "dr. Mira Handayani, Sp.PK"],
    1: ["dr. Bima Santoso, Sp.PK", "dr. Ratih Permatasari, Sp.PK"],
    2: ["dr. Hendra Gunawan, Sp.PK", "dr. Maya Puspitasari, Sp.PK"],
    3: ["dr. Rizaldy Hakim, Sp.PK", "dr. Lestari Wijaya, Sp.PK"],
    4: ["dr. Farhan Akbar, Sp.PK", "dr. Sari Anggraini, Sp.PK"],
}

# (analyte_name, unit, ref_low, ref_high, ref_str, low_choices, normal_choices, high_choices)
_LAB_PANEL_SPECS: list[tuple[str, str, float, float, str, list[float | int], list[float | int], list[float | int]]] = [
    ("Hemoglobin (Hb)", "g/dL", 13.0, 17.0, "13.0-17.0", [10.4, 11.2, 11.8], [13.8, 14.6, 15.4, 16.2], [17.9, 18.4, 19.1]),
    ("Leukosit (WBC)", "/uL", 4000, 10000, "4000-10000", [2900, 3300, 3600], [5400, 6800, 7900, 9100], [11800, 13400, 15200]),
    ("Trombosit (PLT)", "/uL", 150000, 400000, "150000-400000", [105000, 122000, 134000], [198000, 245000, 312000, 368000], [445000, 488000, 520000]),
    ("Glukosa Darah Puasa (GDP)", "mg/dL", 70, 100, "70-100", [54, 59, 63], [78, 86, 92, 96], [118, 136, 164]),
    ("Kolesterol Total", "mg/dL", 120, 200, "120-200", [98, 106, 112], [148, 166, 182, 192], [224, 246, 272]),
    ("Hematokrit (Ht)", "%", 40, 52, "40-52", [32, 35, 37], [42, 45, 48, 50], [55, 58, 61]),
    ("Asam Urat", "mg/dL", 3.5, 7.2, "3.5-7.2", [2.4, 2.8, 3.1], [4.2, 5.1, 6.0, 6.8], [8.1, 8.9, 9.6]),
]

# Genre 12: grafik_infografis_bps (strictly disjoint topics, series, labels across partitions 0..4)
_BPS_ISSUERS: dict[int, list[str]] = {
    0: ["BPS Wilayah Sintetis Utara", "Pusat Data Ekonomi Nusantara", "Divisi Riset Statistik Terpadu"],
    1: ["BPS Kabupaten Bukit Jaya", "Balai Statistik Daerah Solo", "Unit Data Regional Cirebon"],
    2: ["BPS Kota Pelabuhan Timur", "Pusat Indikator Niaga Bogor", "Divisi Statistik Bali Selatan"],
    3: ["BPS Provinsi Kalimantan Timur", "Balai Data Industri Makassar", "Pusat Statistik Sumatera Utara"],
    4: ["BPS Wilayah Sumatera Selatan", "Pusat Kajian Pangan Pontianak", "Divisi Data Ekonomi Padang"],
}

_BPS_CODES = {0: "BPSA", 1: "BPSB", 2: "BPSC", 3: "BPSD", 4: "BPSE"}

# Each entry: (title, target_region, allowed_chart_types, unit, series_name, labels, base_range, step_scale)
_BPS_TOPICS: dict[int, list[tuple[str, str, tuple[str, ...], str, str, list[str], tuple[int, int], int]]] = {
    0: [
        ("Produksi Beras Wilayah Sintetis (2021-2024)", "Koridor Pangan Utara", ("bar", "line"), "ribu ton", "Produksi Beras", ["2021", "2022", "2023", "2024"], (40, 95), 1),
        ("Realisasi Belanja Modal Triwulanan", "Pemerintah Kota Sintetis", ("bar", "line"), "juta Rp", "Belanja Modal", ["TW I", "TW II", "TW III", "TW IV"], (1200, 4800), 100),
        ("Komposisi Sektor Lapangan Usaha", "Ekonomi Wilayah Utara", ("pie",), "%", "Pangsa PDRB", ["Industri", "Dagang", "Tani", "Jasa"], (10, 40), 1),
        ("Distribusi Nilai Ekspor Komoditas", "Pelabuhan Sintetis Utama", ("bar", "line"), "Rp", "Nilai Ekspor", ["Kuartal 1", "Kuartal 2", "Kuartal 3", "Kuartal 4"], (150000, 450000), 5000),
        ("Pasokan Bahan Pangan Pokok Bulanan", "Pasar Induk Tengah", ("bar", "line"), "ton", "Pasokan Pangan", ["Jan", "Feb", "Mar", "Apr", "Mei"], (110, 260), 5),
        ("Pangsa Modal Kerja UMKM Binaan", "Klaster Mikro Utara", ("pie",), "%", "Alokasi Kredit", ["Kuliner", "Tekstil", "Kriya", "Agri"], (12, 38), 1),
    ],
    1: [
        ("Produksi Jagung Pipilan Kering Tahunan", "Sentra Tani Bukit Jaya", ("bar", "line"), "ribu ton", "Panen Jagung", ["Th 21", "Th 22", "Th 23", "Th 24"], (35, 88), 1),
        ("Realisasi Pendapatan Pajak Daerah", "Kabupaten Cirebon Raya", ("bar", "line"), "juta Rp", "Realisasi PAD", ["Triwulan 1", "Triwulan 2", "Triwulan 3", "Triwulan 4"], (900, 3600), 100),
        ("Struktur Tenaga Kerja Sektor Formal", "Wilayah Surakarta", ("pie",), "%", "Serapan Kerja", ["Manufaktur", "Ritel", "Logistik", "TI"], (12, 42), 1),
        ("Volume Angkutan Kereta Logistik", "Koridor Jawa Tengah", ("bar", "line"), "ton", "Muatan Kargo", ["Minggu 1", "Minggu 2", "Minggu 3", "Minggu 4"], (240, 620), 10),
    ],
    2: [
        ("Hasil Tangkapan Perikanan Laut Terukur", "Zona Pesisir Denpasar", ("bar", "line"), "ton", "Hasil Tangkap", ["Mei", "Jun", "Jul", "Agu"], (180, 480), 5),
        ("Penerimaan Retribusi Jasa Kepelabuhanan", "Kawasan Pelabuhan Timur", ("bar", "line"), "juta Rp", "Retribusi Jasa", ["Q1-25", "Q2-25", "Q3-25", "Q4-25"], (1400, 4200), 100),
        ("Bauran Energi Baru Terbarukan Daerah", "Jaringan Listrik Selatan", ("pie",), "%", "Bauran EBT", ["Surya", "Hidro", "Biomassa", "Angin"], (10, 44), 1),
        ("Volume Pengiriman Kopi & Kakao Ekspor", "Sentra Agribisnis Bogor", ("bar", "line"), "ribu ton", "Ekspor Perkebunan", ["Batch A", "Batch B", "Batch C", "Batch D"], (24, 78), 2),
    ],
    3: [
        ("Produksi Kelapa Sawit & Karet Rakyat", "Wilayah Balikpapan", ("bar", "line"), "ribu ton", "Produksi Kebun", ["Smt I-24", "Smt II-24", "Smt I-25", "Smt II-25"], (52, 130), 2),
        ("Penyaluran Kredit Usaha Mikro Regional", "Koperasi Makassar", ("bar", "line"), "juta Rp", "Plafon Kredit", ["Tahap 1", "Tahap 2", "Tahap 3", "Tahap 4"], (1600, 5200), 100),
        ("Distribusi Moda Angkutan Barang Sumatera", "Koridor Medan Raya", ("pie",), "%", "Pangsa Moda", ["Truk", "Kapal", "Kereta", "Udara"], (8, 48), 1),
        ("Tangkapan Ikan Pelagis Pelabuhan Timur", "Pangkalan Pesisir", ("bar", "line"), "ton", "Volume Ikan", ["Okt", "Nov", "Des", "Jan"], (210, 540), 10),
    ],
    4: [
        ("Produksi Garam & Rumput Laut Pesisir", "Kawasan Sabana Selatan", ("bar", "line"), "ton", "Produksi Pesisir", ["Periode 1", "Periode 2", "Periode 3", "Periode 4"], (140, 390), 5),
        ("Realisasi Anggaran Layanan Kesehatan", "Dinas Kesehatan Padang", ("bar", "line"), "juta Rp", "Serapan Dana", ["Bln 01", "Bln 02", "Bln 03", "Bln 04"], (1100, 3900), 100),
        ("Komposisi Pengguna Transportasi Publik", "Metropolitan Palembang", ("pie",), "%", "Proporsi Penumpang", ["Bus", "LRT", "Angkot", "Feri"], (10, 45), 1),
        ("Pasokan Kedelai & Tepung Industri", "Gudang Pangan Pontianak", ("bar", "line"), "ribu ton", "Stok Pangan", ["Zona 1", "Zona 2", "Zona 3", "Zona 4"], (28, 86), 2),
    ],
}


def _build_v3_markdown_summary(record: dict[str, Any]) -> str:
    dtype = record["doc_type"]
    if dtype == "hasil_lab_medis":
        st = record["summary_stats"]
        return (
            f"**{record['issuer_name']}** (`{record['doc_number']}`) · "
            f"Pasien `{record['patient_id']}` · {record['doc_date']} · "
            f"{st['total_analytes']} parameter ({st['abnormal_count']} abnormal)"
        )
    if dtype == "grafik_infografis_bps":
        st = record["summary_stats"]
        return (
            f"**{record['issuer_name']}** (`{record['doc_number']}`) · "
            f"Grafik {record['chart_type']} ({record['unit']}) · {record['doc_date']} · "
            f"Maks: **{st['max_label']}** ({st['max_value']} {record['unit']})"
        )
    if dtype == "formulir_tulisan_tangan":
        return (
            f"**{record['issuer_name']}** (`{record['doc_number']}`) · "
            f"Formulir {record['form_category']} · {record['doc_date']} · "
            f"Total: **{format_idr(record['total_idr'])}**"
        )
    return (
        f"**{record['issuer_name']}** (`{record['doc_number']}`) · "
        f"{record['doc_date']} · {len(record['line_items'])} item · "
        f"Total: **{format_idr(record['total_idr'])}**"
    )


def _sample_handwritten_record(
    part: int,
    sample_idx: int,
    doc_date: str,
    month_idx: int,
    city: str,
    address: str,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    issuer, form_category = rng.choice(_HANDWRITTEN_UNITS[part])
    recipient = rng.choice(_HANDWRITTEN_APPLICANTS[part])
    pool = rng.sample(_HANDWRITTEN_ITEMS[part][form_category], k=rng.randint(2, 3))
    line_items = []
    for desc, price in pool:
        qty = rng.randint(1, 3)
        amt = qty * price
        line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})

    subtotal = sum(x["amount_idr"] for x in line_items)
    admin_fee = rng.choice([0, 5000, 10000, 15000])
    total = subtotal + admin_fee
    doc_number = f"FRM/{_HANDWRITTEN_CODES[part]}/2025/{month_idx:02d}/{1000 + part * 2000 + sample_idx:04d}"
    reg_id = f"REG-{part + 1:02d}-{rng.randint(10000, 99999)}"
    applicant_id = f"SYN-FRM-{part + 1}{100 + sample_idx:04d}"

    record: dict[str, Any] = {
        "doc_type": "formulir_tulisan_tangan",
        "issuer_name": issuer,
        "issuer_tax_or_reg_id": reg_id,
        "doc_number": doc_number,
        "doc_date": doc_date,
        "recipient_name": recipient,
        "form_category": form_category,
        "line_items": line_items,
        "subtotal_idr": subtotal,
        "tax_or_deduction_idr": admin_fee,
        "total_idr": total,
        "currency": "IDR",
    }
    record["summary_markdown"] = _build_v3_markdown_summary(record)

    meta = {
        "address": address,
        "city": city,
        "tax_label": "Biaya Formulir & Materai",
        "signatory": recipient.replace("Sdr. ", "").replace("Sdri. ", ""),
        "officer": rng.choice(["Petugas Loket Sintetis", "Admin Layanan Lapangan", "Sekretaris Unit"]),
        "applicant_id": applicant_id,
        "is_deduction": False,
        "pen_theme": rng.choice(["blue_ballpoint", "navy_fountain", "dark_gel"]),
        "notes": rng.choice([
            "Diisi manual oleh pemohon di loket layanan.",
            "Verifikasi berkas asli telah dicocokkan.",
            "Pembayaran tunai diterima sesuai rincian.",
        ]),
    }
    return record, meta


def _sample_lab_record(
    part: int,
    sample_idx: int,
    doc_date: str,
    month_idx: int,
    city: str,
    address: str,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    issuer = rng.choice(_LAB_ISSUERS[part])
    doctor = rng.choice(_LAB_DOCTORS[part])
    patient_id = f"{_LAB_PATIENT_PREFIX[part]}-{1000 + sample_idx:04d}"
    gender = rng.choice(["L", "P"])
    age = rng.randint(21, 68)
    recipient_name = f"{patient_id} ({gender}, {age} Th)"
    doc_number = f"LAB/{_LAB_CODES[part]}/2025/{month_idx:02d}/{1000 + part * 2000 + sample_idx:04d}"
    reg_id = f"LABREG-{part + 1:02d}-{rng.randint(10000, 99999)}"

    # Always include the 5 core analytes (Hb, Leukosit, Trombosit, GDP, Kolesterol Total) + optional 6th
    n_extra = rng.choice([0, 1])
    selected = list(_LAB_PANEL_SPECS[:5])
    if n_extra:
        selected.append(rng.choice(_LAB_PANEL_SPECS[5:]))

    line_items: list[dict[str, Any]] = []
    high_count = 0
    low_count = 0
    for name, unit, ref_low, ref_high, ref_str, lows, normals, highs in selected:
        bucket = rng.choices(["normal", "H", "L"], weights=[0.55, 0.25, 0.20])[0]
        if bucket == "L":
            val = rng.choice(lows)
        elif bucket == "H":
            val = rng.choice(highs)
        else:
            val = rng.choice(normals)

        # Derive flag mathematically from value vs reference bounds
        if float(val) < float(ref_low):
            flag = "L"
            low_count += 1
        elif float(val) > float(ref_high):
            flag = "H"
            high_count += 1
        else:
            flag = "normal"

        line_items.append(
            {
                "analyte": name,
                "value": val,
                "unit": unit,
                "ref_range": ref_str,
                "flag": flag,
            }
        )

    summary_stats = {
        "total_analytes": len(line_items),
        "abnormal_count": high_count + low_count,
        "high_count": high_count,
        "low_count": low_count,
    }
    record: dict[str, Any] = {
        "doc_type": "hasil_lab_medis",
        "issuer_name": issuer,
        "issuer_tax_or_reg_id": reg_id,
        "doc_number": doc_number,
        "doc_date": doc_date,
        "recipient_name": recipient_name,
        "patient_id": patient_id,
        "line_items": line_items,
        "summary_stats": summary_stats,
    }
    record["summary_markdown"] = _build_v3_markdown_summary(record)

    meta = {
        "address": address,
        "city": city,
        "signatory": doctor,
        "specimen": rng.choice(["Darah Vena EDTA + Serum", "Darah Puasa 10 Jam", "Sampel Darah Lengkap"]),
        "is_deduction": False,
    }
    return record, meta


def _generate_exact_chart_values(
    n_points: int,
    chart_type: str,
    low: int,
    high: int,
    step_scale: int,
    rng: random.Random,
) -> list[int]:
    """Generate distinct integer values whose mean is exact to <= 2 decimal places (pie sums to 100)."""
    if chart_type == "pie":
        # Pick n_points distinct positive integers summing to 100 (for n=4 -> exact mean 25.0)
        while True:
            raw = [rng.randint(low, high) for _ in range(n_points - 1)]
            rem = 100 - sum(raw)
            if rem >= 8:
                vals = raw + [rem]
                if len(set(vals)) == n_points:
                    rng.shuffle(vals)
                    return vals

    # For bar/line, enforce unique values and total divisible by n_points so mean is an exact integer or .5!
    while True:
        units = [rng.randint(max(1, low // step_scale), max(2, high // step_scale)) for _ in range(n_points)]
        rem = sum(units) % n_points
        if rem != 0:
            adj = n_points - rem
            units[-1] += adj
        if len(set(units)) == n_points:
            return [u * step_scale for u in units]


def _sample_bps_chart_record(
    part: int,
    sample_idx: int,
    doc_date: str,
    month_idx: int,
    rng: random.Random,
    city: str,
    address: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    issuer = rng.choice(_BPS_ISSUERS[part])
    topics = _BPS_TOPICS[part]
    topic_idx = sample_idx % len(topics)
    title, target_region, allowed_types, unit, series_name, labels, (lo, hi), step_scale = topics[topic_idx]
    chart_type = allowed_types[(sample_idx + sample_idx // len(topics)) % len(allowed_types)]

    vals = _generate_exact_chart_values(len(labels), chart_type, lo, hi, step_scale, rng)
    line_items = [
        {"series": series_name, "label": lbl, "value": val, "unit": unit}
        for lbl, val in zip(labels, vals)
    ]

    total_sum = sum(vals)
    mean_val = round(total_sum / len(vals), 2)
    if float(mean_val).is_integer():
        mean_val = int(mean_val)
    min_item = min(line_items, key=lambda x: x["value"])
    max_item = max(line_items, key=lambda x: x["value"])

    doc_number = f"INF/{_BPS_CODES[part]}/2025/{month_idx:02d}/{1000 + part * 2000 + sample_idx:04d}"
    reg_id = f"BPSREG-{part + 1:02d}-{rng.randint(10000, 99999)}"

    summary_stats = {
        "total_or_sum": total_sum,
        "mean": mean_val,
        "min_label": min_item["label"],
        "min_value": min_item["value"],
        "max_label": max_item["label"],
        "max_value": max_item["value"],
    }
    record: dict[str, Any] = {
        "doc_type": "grafik_infografis_bps",
        "issuer_name": issuer,
        "issuer_tax_or_reg_id": reg_id,
        "doc_number": doc_number,
        "doc_date": doc_date,
        "recipient_name": target_region,
        "chart_type": chart_type,
        "unit": unit,
        "line_items": line_items,
        "summary_stats": summary_stats,
    }
    record["summary_markdown"] = _build_v3_markdown_summary(record)

    meta = {
        "address": address,
        "city": city,
        "chart_title": title,
        "series_name": series_name,
        "signatory": rng.choice(["Tim Publikasi Statistik", "Kepala Bidang Data Regional", "Koordinator Infografis"]),
        "is_deduction": False,
    }
    return record, meta


def sample_structured_record_v3(
    split: str,
    genre: str,
    sample_idx: int,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one clean-room 12-genre structured ground-truth JSON record + visual layout metadata."""
    part = _V3_PARTITIONS[split]
    variant_label, variant_code = _TEMPLATE_VARIANT_BANDS[part][sample_idx % len(_TEMPLATE_VARIANT_BANDS[part])]

    if genre in V3_SHARED_9_GENRES:
        v2_split = _V2_SPLIT_ALIAS[split]
        record, meta = sample_v2_structured_record(split=v2_split, genre=genre, sample_idx=sample_idx, rng=rng)
        template_sig = f"{genre}::{variant_code}"
        meta["template_variant_label"] = variant_label
        meta["template_variant_code"] = variant_code
        meta["template_signature"] = template_sig
        meta["json_text"] = json.dumps(record, ensure_ascii=False)
        return record, meta

    city = rng.choice(_V3_CITIES[part])
    day = rng.randint(1, 28)
    month_idx = rng.randint(1, 12)
    doc_date = f"{day:02d} {_MONTHS_ID[month_idx - 1]} 2025"
    addr_prefix = _V3_SPLIT_ADDR_PREFIX[part]
    address = f"Jl. Nusantara {addr_prefix}-{rng.randint(10, 199)} No. {rng.randint(1, 88)}, {city}"

    if genre == "formulir_tulisan_tangan":
        record, meta = _sample_handwritten_record(part, sample_idx, doc_date, month_idx, city, address, rng)
        template_sig = f"{genre}::{record['form_category']}::{variant_code}"
    elif genre == "hasil_lab_medis":
        record, meta = _sample_lab_record(part, sample_idx, doc_date, month_idx, city, address, rng)
        template_sig = f"{genre}::{len(record['line_items'])}p::{variant_code}"
    elif genre == "grafik_infografis_bps":
        record, meta = _sample_bps_chart_record(part, sample_idx, doc_date, month_idx, rng, city, address)
        template_sig = f"{genre}::{record['chart_type']}::{meta['chart_title']}::{variant_code}"
    else:
        raise ValueError(f"Unsupported NusaDoc v3 genre: {genre!r}")

    meta["template_variant_label"] = variant_label
    meta["template_variant_code"] = variant_code
    meta["template_signature"] = template_sig
    meta["json_text"] = json.dumps(record, ensure_ascii=False)
    return record, meta
