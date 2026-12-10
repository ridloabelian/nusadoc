# NusaDoc v2.0 — Indonesian 9-Genre & 3D Smartphone Document OCR Extractor

[![Dataset v2](https://img.shields.io/badge/HF%20Dataset-ridloabelian%2Fnusadoc--v2--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusadoc-v2-bench)
[![Model v2](https://img.shields.io/badge/HF%20Model-ridloabelian%2Fnusadoc--v2--qwen3--vl--4b--lora-green)](https://huggingface.co/ridloabelian/nusadoc-v2-qwen3-vl-4b-lora)
[![Space](https://img.shields.io/badge/HF%20Space-nusadoc--playground-orange)](https://huggingface.co/spaces/ridloabelian/nusadoc-playground)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaDoc v2.0** adalah komponen Stage-0 dari ekosistem **[NusaStack v2.0](https://github.com/ridloabelian/nusastack)** untuk mengekstrak dokumen pindaian maupun **foto kamera smartphone 3D** berbahasa Indonesia lintas **`9` genre** menjadi JSON terstruktur yang siap diaudit dalam pipeline RAG berdaulat.

*(Rilis v1.0 sebelumnya tetap tersedia di [`ridloabelian/nusadoc-bench`](https://huggingface.co/datasets/ridloabelian/nusadoc-bench) dan [`ridloabelian/nusadoc-qwen3-vl-4b-lora`](https://huggingface.co/ridloabelian/nusadoc-qwen3-vl-4b-lora).)*

---

## Ringkasan Benchmark v2.0 Unseen (`n = 324` Dokumen × 9 Genre × 3 Kondisi)

Dilatih di **NVIDIA L4 (22 GB VRAM, `native_bf16_lora`, `torch.bfloat16`, `LoRA r=32, lora_alpha=64`)**, `2` epoch (`225` optimizer step, `effective_bs=16`, `lr=1.2e-4`, waktu training `7,283.5s`, `val_loss=0.0012`) pada `1,800` dokumen clean-room (`0` kebocoran lintas split penerbit, nomor dokumen, maupun target JSON).

| Cakupan Uji | Count | Base Exact Record | **NusaDoc v2.0 Exact Record** | Base Field Acc | **NusaDoc v2.0 Field Acc** | Base Line Items | **NusaDoc v2.0 Line Items** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`9` Genre)** | 324 | 73.46% | **80.86%** (+7.40 pp) | 96.64% | **97.81%** | 87.96% | **94.44%** |
| **Shared `6` Genre** | 216 | 80.09% | **81.48%** (+1.39 pp) | 97.58% | **97.84%** | 89.35% | **93.52%** |
| **New `3` Genre** | 108 | 60.19% | **79.63%** (**+19.44 pp**) | 94.75% | **97.74%** | 85.19% | **96.30%** |
| `test_clean_tables_idr` | 108 | 79.63% | 75.93% | 97.12% | **97.33%** | 92.59% | **94.44%** |
| `test_stamp_skew_degraded` | 108 | 80.56% | **87.96%** (+7.40 pp) | 97.84% | **98.66%** | 90.74% | **94.44%** |
| **`test_camera_perspective_shadow`** | 108 | 60.19% | **78.70%** (**+18.51 pp**) | 94.96% | **97.43%** | 80.56% | **94.44%** |

Sorotan per genre (`n = 36` / genre):
- **`faktur_pajak_ppn`**: Exact match `77.78% -> 94.44%`
- **`surat_resmi_sk_disposisi`**: Exact match `50.00% -> 86.11%` (`+36.11 pp`)
- **`rekening_koran_mutasi`**: Exact match `75.00% -> 94.44%` (`doc_number_ok 100.0%`)
- **`surat_jalan_logistik`**: Exact match `58.33% -> 83.33%` (`+25.00 pp`)
- **`formulir_layanan_bpjs_publik`**: Exact match `47.22% -> 61.11%` (`line_items_ok 100.0%`)
- **`slip_gaji_pph21`**: `100.0%` exact; **`struk_pos_umkm`**: `97.22%` exact

---

## Struktur Repositori

- `src/nusadoc/`:
  - [`templates.py`](./src/nusadoc/templates.py) — Skema JSON **9 genre** dokumen Indonesia (`+ rekening_koran_mutasi`, `surat_jalan_logistik`, `formulir_layanan_bpjs_publik`) & isolasi 5-split.
  - [`degradations.py`](./src/nusadoc/degradations.py) — Generator scanner skew/stempel serta degradasi **3D smartphone camera perspective warp, directional cast shadow, paper crumple, dan flash glare**.
  - [`generator.py`](./src/nusadoc/generator.py) — Renderer dokumen dengan pembungkus kolom deskripsi presisi & nomor NSFP/SKRD berformat baku.
- [`scripts/build_dataset.py`](./scripts/build_dataset.py) — Penghasil dataset clean-room `nusadoc-v2-bench` (`2,304` sampel) + Parquet + audit kebocoran nol.
- [`colab_jobs/phase2_nusadoc_v2_qwen3_vl.py`](./colab_jobs/phase2_nusadoc_v2_qwen3_vl.py) — Pipeline training `native_bf16_lora` (`r=32, alpha=64`) + evaluasi Base vs NusaDoc v2.0 pada Google Colab L4.
- [`logs/nusadoc_v2_training.ipynb`](./logs/nusadoc_v2_training.ipynb) — Notebook rekaman pelatihan, kurva loss (`val_loss = 0.0012`), & tabel evaluasi v2.0.
- [`space_playground/`](./space_playground/) — Kode static Hugging Face Space interaktif (`ridloabelian/nusadoc-playground`, 18 sampel × 9 genre).

---

## Uji Lokal & Pemaketan

```bash
pip install -e ".[dev]"
python -m compileall -q src scripts tests
pytest -v
```

---

## Lisensi & Ekosistem Terkait

Seluruh kode, dataset `nusadoc-v2-bench`, dan bobot adapter LoRA dirilis di bawah lisensi **Apache-2.0**.

- **Unified SDK & Pipeline:** [github.com/ridloabelian/nusastack](https://github.com/ridloabelian/nusastack) · [github.com/ridloabelian/nusastack-starter-kit](https://github.com/ridloabelian/nusastack-starter-kit) · [nusastack-playground](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
- **Ecosystem Hub:** [ridloabelian/ecosystem-hub](https://huggingface.co/spaces/ridloabelian/ecosystem-hub)
