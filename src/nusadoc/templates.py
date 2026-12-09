"""Disjoint synthetic Indonesian document schemas and entity pools across splits (zero leakage)."""

from __future__ import annotations

import json
import random
from typing import Any

DOC_GENRES: tuple[str, ...] = (
    "faktur_pajak_ppn",
    "invoice_b2b_kwitansi",
    "struk_pos_umkm",
    "slip_gaji_pph21",
    "nota_retribusi_pemda",
    "surat_resmi_sk_disposisi",
    "rekening_koran_mutasi",
    "surat_jalan_logistik",
    "formulir_layanan_bpjs_publik",
)

SPLIT_SPEC: dict[str, dict[str, int]] = {
    "train": {g: 200 for g in DOC_GENRES},
    "validation": {g: 20 for g in DOC_GENRES},
    "test_clean_tables_idr": {g: 12 for g in DOC_GENRES},
    "test_stamp_skew_degraded": {g: 12 for g in DOC_GENRES},
    "test_camera_perspective_shadow": {g: 12 for g in DOC_GENRES},
}

ALL_SPLITS: tuple[str, ...] = tuple(SPLIT_SPEC.keys())

PROMPT_TEMPLATE = (
    "Ekstrak seluruh data dokumen pindaian atau foto kamera Indonesia ini ke SATU objek JSON ringkas satu baris "
    "(tanpa indentasi atau teks di luar JSON). Kunci wajib: "
    f"doc_type (salah satu dari {', '.join(DOC_GENRES)}), "
    "issuer_name, issuer_tax_or_reg_id, doc_number "
    "(persis tanda titik/garis miring/strip pada dokumen), doc_date (persis format tanggal Indonesia pada dokumen), "
    "recipient_name, line_items (list objek {description, qty, unit_price_idr, amount_idr} integer IDR), "
    "subtotal_idr (integer), tax_or_deduction_idr (integer non-negatif), total_idr (integer), currency (\"IDR\"), "
    "dan summary_markdown (ringkasan Markdown 1 baris singkat berisi penerbit, nomor, tanggal, dan total)."
)

_PARTITIONS: dict[str, int] = {
    "train": 0,
    "validation": 1,
    "test_clean_tables_idr": 2,
    "test_stamp_skew_degraded": 3,
    "test_camera_perspective_shadow": 4,
}

_SPLIT_ADDR_PREFIX: dict[str, str] = {
    "train": "A",
    "validation": "B",
    "test_clean_tables_idr": "C",
    "test_stamp_skew_degraded": "D",
    "test_camera_perspective_shadow": "E",
}

_ROMAN_MONTHS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

# Strictly disjoint synthetic company names (zero real entities, zero split overlap)
_COMPANIES: dict[int, list[str]] = {
    0: [
        "PT Karya Nusantara Logistik", "PT Sinar Prima Teknika", "CV Andalan Jaya Abadi",
        "PT Cakrawala Pangan Sentosa", "PT Mitra Elektronika Mandiri", "CV Bintang Timur Medika",
        "PT Nusa Konstruksi Sejahtera", "PT Graha Kemasan Sukses", "PT Dharma Energi Pratama",
        "CV Serasi Komputindo",
    ],
    1: [
        "PT Samudra Niaga Perkasa", "PT Pelita Farmasi Indonesia", "CV Harmoni Kertas Jaya",
        "PT Wira Automotif Persada", "PT Surya Alat Berat Utama", "CV Cemerlang Distribusi",
    ],
    2: [
        "PT Mega Artha Indosistem", "PT Citra Presisi Manufaktur", "CV Lintas Benua Kargo",
        "PT Bahari Coldchain Prima", "PT Aksara Solusi Digital", "CV Mulia Bahan Bangunan",
    ],
    3: [
        "PT Mandala Sarana Energi", "PT Inti Logam Nusantara", "CV Rukun Tekstil Abadi",
        "PT Tunas Agung Agroindustri", "PT Semesta Jaringan Global", "CV Panca Jasa Teknik",
    ],
    4: [
        "PT Cahaya Instrumentasi Barat", "PT Kencana Plastik Indonesia", "CV Satria Peralatan Medis",
        "PT Gemilang Baja Utama", "PT Tirta Kemas Nusantara", "CV Adi Cipta Konsultan",
    ],
}

_UMKM_SHOPS: dict[int, list[str]] = {
    0: ["Warung Kopi Merapi", "Toko ATK Cahaya Baru", "Apotek Sehat Sentosa", "Minimarket Berkah Jaya", "Bakery Roti Harum"],
    1: ["Kedai Soto Bambu", "Toko Listrik Terang", "Apotek Prima Medika", "Mart Sinar Pagi"],
    2: ["Waroeng Bakmi Klasik", "Toko Komputer Delta", "Apotek Keluarga Kita", "Kios Bahan Kue Lestari"],
    3: ["Kedai Teh Pegunungan", "Toko Baut Jaya", "Apotek Nusa Indah", "Minimarket Pelangi"],
    4: ["Depot Mie Kenangan", "Toko Buku Cendekia", "Apotek Rakyat Mandiri", "Mart Harmoni Dua"],
}

_PEMDA_UNITS: dict[int, list[str]] = {
    0: ["Bapenda Kota Sintetis Utara", "Dinas Perhubungan Kab. Arga", "UPTD Pasar Induk Tirta", "BKD Kota Lembah Hijau"],
    1: ["Bapenda Kab. Bukit Jaya", "Dinas Lingkungan Kab. Purnama", "UPTD Terminal Barat"],
    2: ["Bapenda Kota Pelabuhan Timur", "Dinas Penanaman Modal Kab. Telaga", "UPTD Parkir Terpadu Raya"],
    3: ["Bapenda Kab. Serambi Selatan", "Dinas Perdagangan Kab. Kencana", "UPTD Taman Niaga"],
    4: ["Bapenda Kota Sabana Indah", "Dinas PU & Tata Ruang Kab. Baruna", "UPTD Metrologi Daerah"],
}

_SK_ISSUERS: dict[int, list[str]] = {
    0: ["Sekretariat Daerah Kota Sintetis", "Inspektorat Wilayah Tengah", "Balai Riset Pangan Terpadu"],
    1: ["Biro Umum Layanan Publik", "Direktorat Standar Mutu Daerah", "Balai Diklat Teknis Barat"],
    2: ["Sekretariat Komisi Pengadaan", "Balai Pengembangan UMKM Selatan", "Kantor Arsip Wilayah Timur"],
    3: ["Direktorat Tata Kelola Digital", "Balai Pengujian Kualitas Air", "Lembaga Sertifikasi Vokasi"],
    4: ["Sekretariat Dewan Transportasi", "Balai Pengawas Konstruksi", "Pusat Layanan Perizinan Terpadu"],
}

_BANK_ISSUERS: dict[int, list[str]] = {
    0: ["Bank Nusantara Niaga Cab. Bandung", "PT Bank Sentra Artha Tbk", "BPD Syariah Lembah Hijau", "Bank Prima Dana Mandiri"],
    1: ["Bank Samudra Raya Cab. Cirebon", "PT Bank Pelita Karya Tbk", "BPD Artha Utama Surakarta"],
    2: ["Bank Bahari Nusantara Cab. Denpasar", "PT Bank Cakra Digital Tbk", "BPD Surya Kencana Bogor"],
    3: ["Bank Khatulistiwa Cab. Balikpapan", "PT Bank Inti Makmur Tbk", "BPD Tirta Sejahtera Medan"],
    4: ["Bank Sabana Niaga Cab. Palembang", "PT Bank Gemilang Utama Tbk", "BPD Baruna Jaya Padang"],
}

_LOGISTICS_ISSUERS: dict[int, list[str]] = {
    0: ["PT Ekspedisi Lintas Nusantara", "CV Kargo Cepat Sentosa", "PT Armada Logistik Terpadu", "CV Trans Mitra Utama"],
    1: ["PT Samudra Kargo Ekspres", "CV Laju Kirim Persada", "PT Surya Rantai Pasok"],
    2: ["PT Bahari Logistik Mandiri", "CV Gerak Cepat Distribusi", "PT Citra Angkutan Prima"],
    3: ["PT Mandala Kargo Timur", "CV Tunas Ekspedisi Raya", "PT Inti Distribusi Darat"],
    4: ["PT Cahaya Kurir Barat", "CV Satria Trans Borneo", "PT Gemilang Logistik Jaya"],
}

_BPJS_PUBLIK_ISSUERS: dict[int, list[str]] = {
    0: ["UPT Layanan Jaminan Sosial Sintetis", "RSUD Harapan Sehat Kota Utara", "Klinik Pratama Medika Sentosa", "Balai Pelayanan Kesehatan Terpadu"],
    1: ["Kantor Layanan JKN Kab. Bukit", "RSUD Pelita Husada Surakarta", "Klinik Utama Sehat Harmoni"],
    2: ["UPT Jaminan Publik Pelabuhan", "RSUD Dharma Bhakti Denpasar", "Klinik Pratama Bakti Nusantara"],
    3: ["Kantor Layanan BPJS Wilayah Timur", "RSUD Bina Medika Makassar", "Klinik Kesehatan Rakyat Kencana"],
    4: ["UPT Layanan Kesehatan Sabana", "RSUD Cendrawasih Indah Padang", "Klinik Pratama Mitra Sehat"],
}

_CITIES: dict[int, list[str]] = {
    0: ["Bandung Barat", "Semarang Selatan", "Yogyakarta", "Malang", "Bekasi"],
    1: ["Cirebon", "Surakarta", "Sidoarjo"],
    2: ["Tangerang Selatan", "Bogor", "Denpasar"],
    3: ["Balikpapan", "Makassar", "Medan"],
    4: ["Palembang", "Pontianak", "Padang"],
}

_RECIPIENTS: dict[int, list[str]] = {
    0: ["PT Mitra Pembeli Utama", "Dinas Operasional Pusat", "CV Karya Pemesan", "Sdr. Adi Nugroho"],
    1: ["PT Sinergi Niaga Barat", "Bagian Pengadaan Cabang", "Sdri. Ratna Sari"],
    2: ["PT Global Konsumen Abadi", "Unit Layanan Keuangan", "Sdr. Hendra Wijaya"],
    3: ["PT Utama Distribusi Timika", "Sekretariat Proyek II", "Sdri. Dewi Kartika"],
    4: ["PT Sentra Koperasi Jaya", "Kepala Subbagian Umum", "Sdr. Budi Santoso"],
}

_MONTHS_ID = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]

_ITEMS_B2B: dict[int, list[tuple[str, int]]] = {
    0: [
        ("Lisensi Perangkat Lunak Akuntansi Tahunan", 4500000),
        ("Jasa Integrasi API Pajak & Pelaporan", 3200000),
        ("Server Rack Unit 2U Enterprise", 8500000),
        ("Kertas Thermal & Pita Printer Gudang", 250000),
        ("Paket Pemeliharaan Jaringan Bulanan", 1800000),
        ("Modem Industrial VPN Gateway", 2100000),
        ("Jasa Kalibrasi Alat Ukur Digital", 1250000),
    ],
    1: [
        ("Sensor IoT Pemantau Suhu Gudang", 950000),
        ("Kontrak Dukungan Teknis SLA 24/7", 5400000),
        ("Unit UPS Online 3000VA", 4200000),
        ("Pemasangan Kabel Fiber Optik Gedung", 3600000),
    ],
    2: [
        ("Modul Pembaca Kartu Pintar USB", 650000),
        ("Paket Audit Keamanan Infrastruktur", 6800000),
        ("Printer Label Barcode Industri", 2950000),
        ("Switch Jaringan Managed 24-Port", 3100000),
    ],
    3: [
        ("Panel Surya Industri 450Wp", 2400000),
        ("Inverter Hibrida Tiga Fasa", 9200000),
        ("Jasa Inspeksi Mekanik Berkala", 1750000),
        ("Katup Kontrol Tekanan Baja", 850000),
    ],
    4: [
        ("Alat Uji Kelembaban Digital", 1350000),
        ("Paket Pelatihan Operator Produksi", 3900000),
        ("Komponen Filter Industri HEPA", 750000),
        ("Stasiun Kerja Monitor Ganda", 5800000),
    ],
}

_ITEMS_POS: dict[int, list[tuple[str, int]]] = {
    0: [("Kopi Susu Gula Aren", 22000), ("Roti Bakar Cokelat", 18000), ("Air Mineral 600ml", 5000), ("Kertas HVS A4 70gr", 54000), ("Pulpen Gel Hitam", 6000)],
    1: [("Teh Tarik Dingin", 16000), ("Nasi Goreng Spesial", 32000), ("Masker Medis Kotak", 28000), ("Baterai Alkaline AA", 24000)],
    2: [("Matcha Latte Cup", 26000), ("Croissant Mentega", 24000), ("Buku Tulis 58 Lembar", 8000), ("Tisu Wajah 250s", 14000)],
    3: [("Jus Jeruk Segar", 19000), ("Mie Ayam Bakso", 25000), ("Lakban Bening 2 Inci", 13000), ("Handsanitizer 100ml", 15000)],
    4: [("Es Cokelat Klasik", 21000), ("Dimsum Ayam 4pcs", 22000), ("Map Dokumen Plastik", 7000), ("Kopi Hitam Tubruk", 12000)],
}

_ITEMS_PEMDA: dict[int, list[tuple[str, int]]] = {
    0: [("Retribusi Kebersihan Kawasan Niaga", 150000), ("Retribusi Parkir Berlangganan", 75000), ("Biaya Pelayanan Tera Ulang", 120000)],
    1: [("Retribusi Izin Reklame Insidentil", 350000), ("Retribusi Penggunaan Kios Pasar", 200000), ("Biaya Uji Emisi Kendaraan", 85000)],
    2: [("Retribusi Tambat Labuh Perahu", 180000), ("Retribusi Pengolahan Limbah Cair", 275000), ("Biaya Pengecekan Hydrant", 160000)],
    3: [("Retribusi Sewa Lapak Harian", 90000), ("Retribusi Angkutan Barang Daerah", 225000), ("Biaya Legalisasi Dokumen", 50000)],
    4: [("Retribusi Pengujian Konstruksi", 450000), ("Retribusi Izin Trayek Lokal", 300000), ("Biaya Pemeriksaan Instalasi", 190000)],
}

_ITEMS_BANK: dict[int, list[tuple[str, int]]] = {
    0: [
        ("Setoran Kliring Pembayaran Faktur Mitra", 3500000),
        ("Transfer Masuk RTGS Pelunasan Proyek", 6200000),
        ("Pembayaran Virtual Account Pelanggan", 1450000),
        ("Penerimaan Termin Kontrak Tahap II", 4800000),
        ("Kredit Jasa Giro Rekening Bulanan", 420000),
    ],
    1: [
        ("Transfer Masuk SKNBI Setoran Cabang", 2850000),
        ("Pelunasan Tagihan Distributor Regional", 5100000),
        ("Setoran Tunai Kas Operasional Harian", 1750000),
        ("Kredit Bagi Hasil Deposito Giro", 580000),
    ],
    2: [
        ("Transfer Masuk BI-FAST Pembayaran B2B", 3150000),
        ("Penerimaan Dana Settlement Merchant", 4400000),
        ("Setoran Kliring Tagihan Kontrak", 2600000),
        ("Kredit Bunga Rekening Bisnis", 390000),
    ],
    3: [
        ("Transfer Masuk RTGS Mitra Kawasan", 5900000),
        ("Pembayaran Invoice via Virtual Account", 2250000),
        ("Setoran Giro Pembayaran Logistik", 3300000),
        ("Kredit Jasa Rekening Korporasi", 460000),
    ],
    4: [
        ("Transfer Masuk Kliring Wilayah Barat", 4100000),
        ("Pelunasan Piutang Mitra Strategis", 5450000),
        ("Setoran Tunai Penjualan Regional", 1950000),
        ("Kredit Imbal Hasil Giro Bulanan", 510000),
    ],
}

_ITEMS_LOGISTIK: dict[int, list[tuple[str, int]]] = {
    0: [
        ("Palet Kayu Komponen Mesin Industri", 1450000),
        ("Karton Kertas Kemasan Ekspor 40x60cm", 280000),
        ("Drum Pelumas Hidrolik Kapasitas 200L", 1850000),
        ("Kontainer Plastik Arsip Gudang Logistik", 195000),
        ("Gulungan Plastik Wrapping Industri Roll", 240000),
    ],
    1: [
        ("Koli Suku Cadang Kendaraan Niaga", 920000),
        ("Karton Obat & Alat Kesehatan Steril", 1250000),
        ("Peti Kayu Peralatan Panel Kontrol", 1650000),
        ("Karung Bahan Baku Kemasan Pangan", 310000),
    ],
    2: [
        ("Box Perangkat Elektronik Gudang Dingin", 1550000),
        ("Koli Material Baja Ringan Konstruksi", 880000),
        ("Karton Label Barcode & Kertas Termal", 265000),
        ("Unit Palet Pendingin Logistik Rantai", 1750000),
    ],
    3: [
        ("Peti Modul Pembangkit Tenaga Surya", 1800000),
        ("Karung Tekstil Gulungan Bahan Pabrik", 640000),
        ("Karton Pipa Katup & Sambungan Baja", 720000),
        ("Box Instrumen Inspeksi Mekanik", 1120000),
    ],
    4: [
        ("Koli Filter Udara HEPA Ruangan Bersih", 960000),
        ("Peti Monitor Kerja & Stasiun Operator", 1680000),
        ("Karton Alat Ukur Kelembaban Digital", 840000),
        ("Palet Bahan Kemasan Plastik Industri", 450000),
    ],
}

_ITEMS_BPJS: dict[int, list[tuple[str, int]]] = {
    0: [
        ("Iuran Kepesertaan JKN Segmen PBPU Kelas I", 150000),
        ("Layanan Rawat Jalan Poli Spesialis Terpadu", 220000),
        ("Pemeriksaan Laboratorium Darah Lengkap", 185000),
        ("Biaya Penerbitan Kartu Kepesertaan Aktif", 45000),
        ("Konsultasi Medis & Paket Obat Dasar", 125000),
    ],
    1: [
        ("Iuran Jaminan Kesehatan Pekerja Non-Upah", 100000),
        ("Tindakan Rehabilitasi Medik Berkala", 275000),
        ("Pemeriksaan Radiologi Rontgen Toraks", 240000),
        ("Layanan Administrasi Rujukan Berjenjang", 50000),
    ],
    2: [
        ("Iuran Kepesertaan JKN Segmen Kelas II", 100000),
        ("Layanan Pemeriksaan Kesehatan Ibu & Anak", 195000),
        ("Paket Pemeriksaan Kimia Klinik Lengkap", 310000),
        ("Biaya Legalisasi Surat Keterangan Sehat", 40000),
    ],
    3: [
        ("Iuran Jaminan Sosial Ketenagakerjaan JKK", 168000),
        ("Pelayanan Poli Gigi & Perawatan Dasar", 210000),
        ("Pemeriksaan Elektrokardiogram Diagnostik", 260000),
        ("Biaya Verifikasi Berkas Klaim Layanan", 55000),
    ],
    4: [
        ("Iuran Kepesertaan Jaminan Pensiun Bulanan", 180000),
        ("Layanan Terapi Rawat Jalan Terjadwal", 230000),
        ("Pemeriksaan Fungsi Hati & Ginjal Lengkap", 340000),
        ("Biaya Pendaftaran Ulang Kepesertaan", 35000),
    ],
}

_INV_BRANCH_CODES: dict[int, list[str]] = {
    0: ["JKT", "BDG"],
    1: ["SBY", "SLO"],
    2: ["TGR", "DPS"],
    3: ["BPN", "MKS"],
    4: ["PLG", "PDG"],
}

_PEMDA_DOC_CODES = {0: "PEMDA", 1: "BKD", 2: "BAPENDA", 3: "DINAS", 4: "UPTD"}
_SK_PREFIXES = {0: "800", 1: "810", 2: "820", 3: "840", 4: "850"}
_SLIP_DEPT_CODES = {0: "HRD", 1: "SDM", 2: "PAY", 3: "FIN", 4: "KEU"}
_LOG_CODES = {0: "LOG", 1: "EXP", 2: "KRG", 3: "DST", 4: "ARM"}
_BPJS_CODES = {0: "JKN", 1: "KIS", 2: "BPJ", 3: "YAN", 4: "PKM"}


def format_idr(amount: int, prefix: str = "Rp ", with_dash: bool = False) -> str:
    """Format an integer amount in Indonesian Rupiah punctuation (`1.250.000`)."""
    sign = "-" if amount < 0 else ""
    digits = f"{abs(int(amount)):,}".replace(",", ".")
    tail = ",-" if with_dash else ""
    return f"{sign}{prefix}{digits}{tail}"


def _build_markdown_summary(record: dict[str, Any]) -> str:
    return (
        f"**{record['issuer_name']}** (`{record['doc_number']}`) · "
        f"{record['doc_date']} · {len(record['line_items'])} item · "
        f"Total: **{format_idr(record['total_idr'])}**"
    )


def sample_structured_record(
    split: str,
    genre: str,
    sample_idx: int,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one clean-room structured ground-truth JSON record + auxiliary visual layout metadata."""
    part = _PARTITIONS[split]
    addr_tag = _SPLIT_ADDR_PREFIX[split]
    city = rng.choice(_CITIES[part])
    day = rng.randint(1, 28)
    month_idx = rng.randint(1, 12)
    doc_date = f"{day:02d} {_MONTHS_ID[month_idx - 1]} 2025"

    # Synthetic 99-prefixed tax / registration ID partitioned strictly by split index
    npwp = f"99.{part}{rng.randint(10, 99):02d}.{rng.randint(100, 999):03d}.{sample_idx % 9}-0{part}{rng.randint(1, 9)}.000"
    reg_id = f"REG-{part + 1:02d}-{rng.randint(10000, 99999)}"
    recipient = rng.choice(_RECIPIENTS[part])
    address = f"Jl. Nusantara {addr_tag}-{rng.randint(10, 199)} No. {rng.randint(1, 88)}, {city}"

    line_items: list[dict[str, Any]] = []
    tax_or_deduction = 0
    tax_label = "PPN (11%)"
    is_deduction = False
    extra_meta: dict[str, Any] = {}

    if genre in ("faktur_pajak_ppn", "invoice_b2b_kwitansi"):
        issuer = rng.choice(_COMPANIES[part])
        pool = rng.sample(_ITEMS_B2B[part], k=rng.randint(2, min(4, len(_ITEMS_B2B[part]))))
        for desc, price in pool:
            qty = rng.randint(1, 5)
            amt = qty * price
            line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = (subtotal * 11) // 100
        total = subtotal + tax_or_deduction
        if genre == "faktur_pajak_ppn":
            tx_code = rng.choice(["010", "020", "030", "040"])
            branch = f"{part * 10 + rng.randint(1, 9):03d}"
            serial = 120000 + part * 200000 + sample_idx * 13 + rng.randint(0, 11)
            doc_number = f"{tx_code}.{branch}-25.{serial:08d}"
        else:
            inv_code = rng.choice(_INV_BRANCH_CODES[part])
            doc_number = f"INV/{inv_code}/2025/{1000 + part * 2000 + sample_idx:04d}"
        tax_or_reg = npwp
    elif genre == "struk_pos_umkm":
        issuer = rng.choice(_UMKM_SHOPS[part])
        pool = rng.sample(_ITEMS_POS[part], k=rng.randint(3, min(4, len(_ITEMS_POS[part]))))
        for desc, price in pool:
            qty = rng.randint(1, 4)
            amt = qty * price
            line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        apply_pb1 = rng.choice([True, False])
        tax_or_deduction = (subtotal * 10) // 100 if apply_pb1 else 0
        tax_label = "PB1 Resto (10%)" if apply_pb1 else "Pajak (0%)"
        total = subtotal + tax_or_deduction
        doc_number = f"POS/{part + 1:02d}/{month_idx:02d}25/{1000 + part * 2000 + sample_idx:04d}"
        tax_or_reg = reg_id
    elif genre == "slip_gaji_pph21":
        issuer = rng.choice(_COMPANIES[part])
        base_salary = rng.choice([6500000, 8000000, 9500000, 12000000, 15000000])
        t_jab = rng.choice([1000000, 1500000, 2500000])
        t_makan = rng.choice([600000, 750000, 900000])
        t_trans = rng.choice([500000, 650000])
        line_items = [
            {"description": "Gaji Pokok Bulanan", "qty": 1, "unit_price_idr": base_salary, "amount_idr": base_salary},
            {"description": "Tunjangan Jabatan", "qty": 1, "unit_price_idr": t_jab, "amount_idr": t_jab},
            {"description": "Tunjangan Konsumsi & Harian", "qty": 1, "unit_price_idr": t_makan, "amount_idr": t_makan},
            {"description": "Tunjangan Transportasi", "qty": 1, "unit_price_idr": t_trans, "amount_idr": t_trans},
        ]
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = (subtotal * 5) // 100
        tax_label = "Potongan PPh 21 & BPJS"
        is_deduction = True
        total = subtotal - tax_or_deduction
        doc_number = f"SLP/{_SLIP_DEPT_CODES[part]}/2025/{month_idx:02d}/{1000 + part * 2000 + sample_idx:04d}"
        tax_or_reg = npwp
    elif genre == "nota_retribusi_pemda":
        issuer = rng.choice(_PEMDA_UNITS[part])
        pool = rng.sample(_ITEMS_PEMDA[part], k=rng.randint(2, len(_ITEMS_PEMDA[part])))
        for desc, price in pool:
            qty = rng.randint(1, 3)
            amt = qty * price
            line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = rng.choice([0, 10000, 25000])
        tax_label = "Biaya Administrasi SKRD"
        total = subtotal + tax_or_deduction
        doc_number = f"SKRD/{_PEMDA_DOC_CODES[part]}/{1000 + part * 2000 + sample_idx:04d}/2025"
        tax_or_reg = reg_id
    elif genre == "surat_resmi_sk_disposisi":
        issuer = rng.choice(_SK_ISSUERS[part])
        pool = rng.sample(_ITEMS_B2B[part], k=2)
        for desc, price in pool:
            qty = rng.randint(1, 3)
            amt = qty * price
            line_items.append({"description": f"Anggaran {desc}", "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = 0
        tax_label = "Potongan / Pajak Anggaran"
        total = subtotal
        doc_number = f"{_SK_PREFIXES[part]}/SK-{1000 + part * 2000 + sample_idx:04d}/{_ROMAN_MONTHS[month_idx - 1]}/2025"
        tax_or_reg = reg_id
    elif genre == "rekening_koran_mutasi":
        issuer = rng.choice(_BANK_ISSUERS[part])
        pool = rng.sample(_ITEMS_BANK[part], k=rng.randint(3, min(4, len(_ITEMS_BANK[part]))))
        for desc, price in pool:
            qty = rng.randint(1, 2)
            amt = qty * price
            line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = rng.choice([15000, 25000, 35000])
        tax_label = "Biaya Admin & Pajak Giro"
        is_deduction = True
        total = subtotal - tax_or_deduction
        doc_number = f"MUT/2025/{month_idx:02d}/{10000 + part * 15000 + sample_idx:05d}"
        tax_or_reg = npwp
        extra_meta["period_label"] = f"{_MONTHS_ID[month_idx - 1]} 2025"
        extra_meta["account_mask"] = f"****-{part + 1}{rng.randint(100, 999)}"
    elif genre == "surat_jalan_logistik":
        issuer = rng.choice(_LOGISTICS_ISSUERS[part])
        pool = rng.sample(_ITEMS_LOGISTIK[part], k=rng.randint(2, min(4, len(_ITEMS_LOGISTIK[part]))))
        for desc, price in pool:
            qty = rng.randint(2, 10)
            amt = qty * price
            line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = rng.choice([0, 50000, 100000, 150000])
        tax_label = "Asuransi & Bongkar Muat"
        total = subtotal + tax_or_deduction
        doc_number = f"SJ/{_LOG_CODES[part]}-2025/{100 + sample_idx:04d}"
        tax_or_reg = npwp
        extra_meta["fleet"] = rng.choice(["Truk Box CDE", "Wingbox 40ft", "Armada Fuso Cargo"])
        extra_meta["route"] = f"Hub {city} -> Tujuan"
    else:  # formulir_layanan_bpjs_publik
        issuer = rng.choice(_BPJS_PUBLIK_ISSUERS[part])
        pool = rng.sample(_ITEMS_BPJS[part], k=rng.randint(2, min(4, len(_ITEMS_BPJS[part]))))
        for desc, price in pool:
            qty = rng.randint(1, 3)
            amt = qty * price
            line_items.append({"description": desc, "qty": qty, "unit_price_idr": price, "amount_idr": amt})
        subtotal = sum(x["amount_idr"] for x in line_items)
        tax_or_deduction = rng.choice([0, 10000, 15000])
        tax_label = "Biaya Administrasi Layanan"
        total = subtotal + tax_or_deduction
        doc_number = f"FMP/{_BPJS_CODES[part]}/2025/{month_idx:02d}/{100 + sample_idx:04d}"
        tax_or_reg = reg_id
        extra_meta["service_tier"] = rng.choice(["PBPU / Mandiri", "PPU Badan Usaha", "Layanan Faskes Terpadu"])

    record: dict[str, Any] = {
        "doc_type": genre,
        "issuer_name": issuer,
        "issuer_tax_or_reg_id": tax_or_reg,
        "doc_number": doc_number,
        "doc_date": doc_date,
        "recipient_name": recipient,
        "line_items": line_items,
        "subtotal_idr": subtotal,
        "tax_or_deduction_idr": tax_or_deduction,
        "total_idr": total,
        "currency": "IDR",
    }
    record["summary_markdown"] = _build_markdown_summary(record)

    meta = {
        "address": address,
        "city": city,
        "tax_label": tax_label,
        "signatory": rng.choice(["Ahmad Fauzi, S.E.", "Siti Aminah, M.Ak.", "Teguh Prasetyo", "Rina Kusuma"]),
        "is_deduction": is_deduction,
        "json_text": json.dumps(record, ensure_ascii=False),
        **extra_meta,
    }
    return record, meta
