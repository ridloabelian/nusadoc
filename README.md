# NusaDoc v1.0 — Indonesian Scanned Document OCR & Structured Extractor

[![Dataset](https://img.shields.io/badge/HF%20Dataset-ridloabelian%2Fnusadoc--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusadoc-bench)
[![Model](https://img.shields.io/badge/HF%20Model-ridloabelian%2Fnusadoc--qwen3--vl--4b--lora-green)](https://huggingface.co/ridloabelian/nusadoc-qwen3-vl-4b-lora)
[![Space](https://img.shields.io/badge/HF%20Space-nusadoc--playground-orange)](https://huggingface.co/spaces/ridloabelian/nusadoc-playground)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaDoc v1.0** adalah komponen Stage-0 dari ekosistem **[NusaStack](https://github.com/ridloabelian/nusastack)** untuk mengekstrak dokumen pindaian berbahasa Indonesia ke objek JSON terstruktur yang siap diaudit dalam pipeline RAG berdaulat (`NusaDoc -> TamengNusa -> NusaRAG -> NusaVerif`).

---

## Ringkasan Benchmark Unseen (`n = 360` Dokumen)

Dievaluasi deterministik (`do_sample=False`, `max_new_tokens=768`, `use_cache=True`) pada 3 split uji yang 100% terpisah dari data latih (`0` tumpang tindih penerbit, nomor dokumen, maupun target JSON):

| Metrik | Untuned Base (`Qwen/Qwen3-VL-4B-Instruct`) | **NusaDoc LoRA** | Delta |
| --- | ---: | ---: | ---: |
| Valid JSON Rate | 100.0% | **100.0%** | 0.0 pp |
| Tax / Deduction IDR Exact (`PPN`, `PB1`, `PPh 21`) | 84.72% | **99.72%** | **+15.00 pp** |
| All Line Items Exact Match | 86.67% | **89.44%** | **+2.77 pp** |
| Macro Field Accuracy (9 Fields) | 95.03% | **97.10%** | **+2.07 pp** |
| **Full Record 100% Exact Match** | **59.17%** | **75.00%** | **+15.83 pp** |

Sorotan per kondisi & genre:
- `test_clean_tables_idr` (`120`): Exact match naik **`34.17% -> 70.00%`** (`+35.83 pp`), `tax_ok` mencapai **`100.0%`**.
- `test_stamp_skew_degraded` (`120` dokumen dengan stempel, skew ±4,2°, lipatan, noise, & blur): Exact match naik **`69.17% -> 80.00%`**.
- `slip_gaji_pph21`: Base sering gagal membaca potongan PPh 21 (`10.0%` exact), sedangkan **NusaDoc LoRA** mencapai **`100.0%` `tax_ok`** dan **`90.0%` exact record**.

---

## Struktur Repositori

- `src/nusadoc/`:
  - [`templates.py`](./src/nusadoc/templates.py) — Skema JSON 6 genre dokumen Indonesia dengan isolasi entitas 5-split bebas PII nyata.
  - [`degradations.py`](./src/nusadoc/degradations.py) — Generator artefak fisik pindaian (stempel "LUNAS"/"SAH", skew, pencahayaan tak merata, lipatan kertas, blur, pudar termal).
  - [`generator.py`](./src/nusadoc/generator.py) — Renderer gambar resolusi kelipatan 32 (`768×1024` dokumen A4 & `544×960` struk termal).
- [`scripts/build_dataset.py`](./scripts/build_dataset.py) — Penghasil dataset JSONL + Parquet Hugging Face + audit kebocoran nol.
- [`colab_jobs/phase1_nusadoc_qwen3_vl.py`](./colab_jobs/phase1_nusadoc_qwen3_vl.py) — Skrip training native `bfloat16` LoRA (`r=16, alpha=32`) + evaluasi Base vs Fine-Tuned pada Google Colab L4.
- [`logs/nusadoc_training.ipynb`](./logs/nusadoc_training.ipynb) — Notebook rekaman pelatihan, kurva loss (`val_loss = 0.0022`), & tabel evaluasi akhir.
- [`space_playground/`](./space_playground/) — Kode static Hugging Face Space interaktif (`ridloabelian/nusadoc-playground`).

---

## Lisensi & Ekosistem Terkait

Seluruh kode, dataset `nusadoc-bench`, dan bobot adapter LoRA dirilis di bawah lisensi **Apache-2.0**.

- **Unified SDK & Pipeline:** [github.com/ridloabelian/nusastack](https://github.com/ridloabelian/nusastack) · [nusastack-playground](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
- **Ecosystem Hub:** [ridloabelian/ecosystem-hub](https://huggingface.co/spaces/ridloabelian/ecosystem-hub)
