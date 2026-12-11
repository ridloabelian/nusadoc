#!/usr/bin/env python3
"""Stage and publish `nusadoc-v3-bench` (12 genres, Parquet + JSONL + audit + dataset card) to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "ridloabelian/nusadoc-v3-bench"


def build_dataset_card(audit: dict) -> str:
    sc = audit["split_counts"]
    return f"""---
language:
  - id
  - en
license: apache-2.0
task_categories:
  - image-to-text
  - document-question-answering
tags:
  - nusadoc
  - nusadoc-v3
  - nusastack
  - indonesian
  - document-ai
  - ocr
  - handwriting
  - lab-report
  - chart-extraction
  - bps
  - synthetic-documents
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*.parquet
      - split: validation
        path: data/validation-*.parquet
      - split: test_clean
        path: data/test_clean-*.parquet
      - split: test_stamp_skew_degraded
        path: data/test_stamp_skew_degraded-*.parquet
      - split: test_camera_perspective_shadow
        path: data/test_camera_perspective_shadow-*.parquet
---

# NusaDoc v3.0 Benchmark (`{REPO_ID}`)

**`nusadoc-v3-bench`** adalah tolok ukur dan korpus dokumen visual Indonesia clean-room generasi ke-3 untuk ekosistem **[NusaStack](https://github.com/ridloabelian/nusastack)** yang mencakup **`12` genre visual** (`9` genre keuangan/administrasi v2.0 + **`3` genre frontier baru**):

### Shared 9 Genre (v2.0)
1. `faktur_pajak_ppn` — e-Faktur PPN Indonesia
2. `invoice_b2b_kwitansi` — Invoice B2B & Kwitansi komersial
3. `struk_pos_umkm` — Struk termal POS UMKM
4. `slip_gaji_pph21` — Slip gaji karyawan & potongan PPh 21
5. `nota_retribusi_pemda` — Surat Ketetapan Retribusi Daerah (SKRD)
6. `surat_resmi_sk_disposisi` — Surat Keputusan anggaran / disposisi instansi
7. `rekening_koran_mutasi` — Rekening koran & mutasi transaksi bank
8. `surat_jalan_logistik` — Surat jalan pengiriman logistik & kargo
9. `formulir_layanan_bpjs_publik` — Formulir layanan publik & jaminan sosial BPJS/JKN

### New 3 Frontier Genre (v3.0)
10. `formulir_tulisan_tangan` — Formulir klinik, sekolah, UMKM, dan desa bergaya tulisan tangan (italic/script jitter, garis buku tulis, kotak centang pena, tinta biru/gel, dan tanda tangan kurva)
11. `hasil_lab_medis` — Laporan hasil pemeriksaan laboratorium klinik sintetis (ID pasien fiktif `SYN-*`, nol PII nyata; analit terstruktur Hb, Leukosit, Trombosit, GDP, Kolesterol Total, dll. lengkap dengan nilai, satuan, rentang rujukan, dan flag `L`/`H`/`normal`)
12. `grafik_infografis_bps` — Grafik statistik & infografis BPS/bisnis Indonesia (`bar`, `line`, `pie`) lengkap dengan judul, sumbu, legenda, satuan (`Rp`, `juta Rp`, `ton`, `ribu ton`, `%`), titik data seri, dan ringkasan statistik eksak (`total_or_sum`, `mean`, `min`, `max`)

## Pembagian Split & Audit Nol-Kebocoran (`Zero Leakage`)

- **Total Sampel:** `{audit['total_samples']:,}` dokumen visual selaras kelipatan 32 (`Qwen3-VL` native patch grid)
  - `train`: `{sc['train']:,}` (`180` × `12` genre)
  - `validation`: `{sc['validation']:,}` (`24` × `12` genre)
  - `test_clean`: `{sc['test_clean']:,}` (`12` × `12` genre — dokumen bersih)
  - `test_stamp_skew_degraded`: `{sc['test_stamp_skew_degraded']:,}` (`12` × `12` genre — stempel basah, lipatan kertas, derau sensor, kemiringan scanner, blur)
  - `test_camera_perspective_shadow`: `{sc['test_camera_perspective_shadow']:,}` (`12` × `12` genre — foto kamera smartphone 3D, latar meja kayu, bayangan tangan/ponsel, gelombang kertas, dan *flash sheen*)
- **Total Set Uji Unseen:** `432` dokumen (`36` × `12` genre × `3` kondisi visual)
- **`test.jsonl` SHA-256:** `{audit['test_sha256']}`
- **Cross-Split Issuer Overlap:** `{audit['cross_split_issuer_overlap_count']}`
- **Cross-Split Recipient Overlap:** `{audit['cross_split_recipient_overlap_count']}`
- **Cross-Split Doc Number Overlap:** `{audit['cross_split_doc_number_overlap_count']}`
- **Cross-Split Template Overlap:** `{audit['cross_split_template_overlap_count']}`
- **Cross-Split Ground Truth Overlap:** `{audit['cross_split_ground_truth_overlap_count']}`
- **Synthetic PII Only:** `{audit['synthetic_pii_only']}`
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage and publish nusadoc-v3-bench to Hugging Face Hub")
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "artifacts_v3" / "out_nusadoc_v3_bench")
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "artifacts_v3" / "hf_dataset_stage")
    args = parser.parse_args()

    bench_dir = args.bench_dir.resolve()
    stage_dir = args.stage_dir.resolve()
    audit_path = bench_dir / "dataset_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing dataset_audit.json in {bench_dir}")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "data").mkdir(parents=True, exist_ok=True)

    pq_files = sorted((bench_dir / "hf_dataset" / "data").glob("*.parquet"))
    if len(pq_files) != 5:
        raise RuntimeError(f"Expected 5 Parquet files in {bench_dir / 'hf_dataset' / 'data'}, found {len(pq_files)}")
    for pq_file in pq_files:
        shutil.copy2(pq_file, stage_dir / "data" / pq_file.name)

    for fn in (
        "dataset_audit.json",
        "showcase_manifest.json",
        "train.jsonl",
        "validation.jsonl",
        "test_clean.jsonl",
        "test_stamp_skew_degraded.jsonl",
        "test_camera_perspective_shadow.jsonl",
        "test.jsonl",
    ):
        src = bench_dir / fn
        if not src.is_file():
            raise FileNotFoundError(f"Missing manifest file: {src}")
        shutil.copy2(src, stage_dir / fn)

    (stage_dir / "README.md").write_text(build_dataset_card(audit), encoding="utf-8")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or get_token()
    if not token:
        raise RuntimeError("HF token missing; run via /usr/local/bin/vault-env")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Upload clean-room 12-genre nusadoc-v3-bench (2,880 samples, 0 cross-split leakage)",
    )
    print(f"[publish_dataset_v3_hf] Uploaded https://huggingface.co/datasets/{REPO_ID} test_sha256={audit['test_sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
