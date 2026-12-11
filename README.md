# NusaDoc v3.0 — Indonesian 12-Genre Document, Handwriting, Lab & BPS Infographic Extractor

[![Dataset v3](https://img.shields.io/badge/HF%20Dataset-ridloabelian%2Fnusadoc--v3--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusadoc-v3-bench)
[![Model v3 LoRA](https://img.shields.io/badge/HF%20LoRA-ridloabelian%2Fnusadoc--v3--qwen3--vl--8b--lora-green)](https://huggingface.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-lora)
[![Model v3 GGUF](https://img.shields.io/badge/HF%20GGUF-ridloabelian%2Fnusadoc--v3--qwen3--vl--8b--gguf-purple)](https://huggingface.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf)
[![Space](https://img.shields.io/badge/HF%20Space-nusadoc--playground-orange)](https://huggingface.co/spaces/ridloabelian/nusadoc-playground)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaDoc v3.0** adalah pembaruan generasi ke-3 Stage-0 untuk ekosistem **[NusaStack](https://github.com/ridloabelian/nusastack)** di atas **`Qwen/Qwen3-VL-8B-Instruct` (`Apache-2.0`)** untuk mengekstrak dokumen pindaian, foto kamera smartphone 3D, **formulir tulisan tangan**, **laporan hasil laboratorium medis**, serta **grafik & infografis BPS/bisnis Indonesia** lintas **`12` genre visual** menjadi JSON terstruktur satu baris — dilengkapi bobot **Multimodal GGUF (`Q4_K_M` + `mmproj` F16)** yang diverifikasi langsung dengan `llama-mtmd-cli`.

*(Rilis sebelumnya tetap dipertahankan penuh: v2.0 di [`ridloabelian/nusadoc-v2-bench`](https://huggingface.co/datasets/ridloabelian/nusadoc-v2-bench) & [`ridloabelian/nusadoc-v2-qwen3-vl-4b-lora`](https://huggingface.co/ridloabelian/nusadoc-v2-qwen3-vl-4b-lora), serta v1.0 di [`ridloabelian/nusadoc-bench`](https://huggingface.co/datasets/ridloabelian/nusadoc-bench) & [`ridloabelian/nusadoc-qwen3-vl-4b-lora`](https://huggingface.co/ridloabelian/nusadoc-qwen3-vl-4b-lora).)*

---

## Ringkasan Benchmark v3.0 Unseen (`n = 432` Dokumen × 12 Genre × 3 Kondisi)

Dilatih di **NVIDIA A100-SXM4-40GB (`39.5 GB VRAM`, `native_bf16_lora`, `torch.bfloat16`, `LoRA r=32, lora_alpha=64`, `max_pixels=573440`)**, `2` epoch (`270` optimizer step, `effective_bs=16`, `lr=1e-4`, waktu training `3,244.9s`, `val_loss=0.0007`) pada `2,160` dokumen clean-room (`288` validasi, `432` uji unseen, `0` kebocoran lintas split pada penerbit, penerima, nomor dokumen, template, maupun target JSON).

- **HF Hub `test.jsonl` Parity (`test_sha256`):** `e70ad43b4e7588e5d46d29ee356b510ea50cdd75f271e1c1d840c58d5d927cba`

| Cakupan Uji | Sampel | Base Exact Record | **NusaDoc v3.0 Exact Record** | Base Field Acc | **NusaDoc v3.0 Field Acc** | Base Line Items | **NusaDoc v3.0 Line Items** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`12` Genre)** | 432 | 3.01% | **95.14%** (+92.13 pp) | 70.91% | **99.52%** (+28.61 pp) | 92.82% | **99.31%** (+6.49 pp) |
| **Shared `9` Genre (v2 Parity)** | 324 | 2.78% | **94.44%** (+91.66 pp) | 69.85% | **99.44%** (+29.59 pp) | 96.60% | **99.07%** (+2.47 pp) |
| **New `3` Genre (v3 Frontier)** | 108 | 3.70% | **97.22%** (+93.52 pp) | 74.11% | **99.73%** (+25.62 pp) | 81.48% | **100.00%** (+18.52 pp) |
| `test_clean` | 144 | 3.47% | **99.31%** (+95.84 pp) | 71.42% | **99.93%** | 94.44% | **100.00%** |
| `test_stamp_skew_degraded` | 144 | 3.47% | **96.53%** (+93.06 pp) | 71.14% | **99.65%** | 90.97% | **98.61%** |
| `test_camera_perspective_shadow` | 144 | 2.08% | **89.58%** (+87.50 pp) | 70.17% | **98.96%** | 93.06% | **99.31%** |

### Rincian Per 12 Genre (`n = 36` / genre)

| Genre | Kohort | Base Exact | **NusaDoc v3.0 Exact** | Base Field Acc | **NusaDoc v3.0 Field Acc** | Base Line Items | **NusaDoc v3.0 Line Items** |
|---|---|---:|---:|---:|---:|---:|---:|
| `faktur_pajak_ppn` | Shared-9 | 0.00% | **94.44%** | 69.72% | **99.44%** | 97.22% | **100.00%** |
| `invoice_b2b_kwitansi` | Shared-9 | 0.00% | **97.22%** | 70.00% | **99.72%** | 100.00% | **100.00%** |
| `struk_pos_umkm` | Shared-9 | 19.44% | **75.00%** | 76.11% | **97.50%** | 94.44% | **97.22%** |
| `slip_gaji_pph21` | Shared-9 | 2.78% | **100.00%** | 67.22% | **100.00%** | 80.56% | **100.00%** |
| `nota_retribusi_pemda` | Shared-9 | 2.78% | **100.00%** | 70.56% | **100.00%** | 100.00% | **100.00%** |
| `surat_resmi_sk_disposisi` | Shared-9 | 0.00% | **100.00%** | 69.44% | **100.00%** | 100.00% | **100.00%** |
| `rekening_koran_mutasi` | Shared-9 | 0.00% | **100.00%** | 69.72% | **100.00%** | 97.22% | **100.00%** |
| `surat_jalan_logistik` | Shared-9 | 0.00% | **91.67%** | 68.06% | **99.17%** | 100.00% | **94.44%** |
| `formulir_layanan_bpjs_publik` | Shared-9 | 0.00% | **91.67%** | 67.78% | **99.17%** | 100.00% | **100.00%** |
| **`formulir_tulisan_tangan`** | **New-3** | 0.00% | **97.22%** | 54.55% | **99.75%** | 100.00% | **100.00%** |
| **`hasil_lab_medis`** | **New-3** | 2.78% | **100.00%** | 86.39% | **100.00%** | 83.33% | **100.00%** |
| **`grafik_infografis_bps`** | **New-3** | 8.33% | **94.44%** | 81.39% | **99.44%** | 61.11% | **100.00%** |

### Perbandingan Generasi: NusaDoc v2.0 vs NusaDoc v3.0

| Aspek | NusaDoc v2.0 | NusaDoc v3.0 |
|---|---|---|
| Base Model | `Qwen/Qwen3-VL-4B-Instruct` | **`Qwen/Qwen3-VL-8B-Instruct`** |
| Cakupan Genre | 9 Genre Keuangan & Administrasi | **12 Genre (+ Tulisan Tangan, Lab Medis, Grafik BPS)** |
| Ukuran Benchmark Unseen | 324 Dokumen (`36 × 9`) | **432 Dokumen (`36 × 12`)** |
| Overall Exact Record | 80.86% (Base 73.46%) | **95.14%** (Base 3.01%) |
| Macro Field Accuracy | 97.81% (Base 96.64%) | **99.52%** (Base 70.91%) |
| Line Items / Payload Accuracy | 94.44% (Base 87.96%) | **99.31%** (Base 92.82%) |
| Distribusi GGUF Multimodal | LoRA Adapter Saja | **`Q4_K_M` (4.68 GB) + `mmproj` F16 (1.08 GB) + `Modelfile`** |

---

## Multimodal GGUF & Ollama (`ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf`)

Diekspor menggunakan **`llama.cpp` `b13097`** dan diverifikasi langsung dengan **`llama-mtmd-cli`** pada gambar formulir tulisan tangan unseen (`test_clean__formulir_tulisan_tangan__0108.png`: `json_valid=1.0`, `field_acc=100.00%`, `exact_record_ok=100.00%`, `139.12s`, lihat `gguf_smoke_test.json`):

| Artefak | Ukuran | SHA-256 |
|---|---:|---|
| `nusadoc-v3-qwen3-vl-8b-Q4_K_M.gguf` | 4,794.87 MB | `db5cd3933cc3c785f0b55ad9224327ca9e5245b9dd2c9f5cb54922b24d6bc8d7` |
| `mmproj-nusadoc-v3-qwen3-vl-8b-f16.gguf` | 1,105.34 MB | `a9a73ff2bd14b64e3c80392e423c382896248c52578b5607598576c747b3a4a7` |

```bash
# Unduh bobot multimodal GGUF + Modelfile
hf download ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf --local-dir ./nusadoc-v3-gguf
cd ./nusadoc-v3-gguf

# Jalankan via Ollama
ollama create nusadoc-v3 -f Modelfile
ollama run nusadoc-v3 "Ekstrak seluruh data dokumen ini ke SATU objek JSON ringkas." --image ./sample.png

# Atau langsung via llama.cpp (llama-mtmd-cli)
llama-mtmd-cli -m nusadoc-v3-qwen3-vl-8b-Q4_K_M.gguf --mmproj mmproj-nusadoc-v3-qwen3-vl-8b-f16.gguf \
  --image ./sample.png -p "Ekstrak seluruh data dokumen ini ke SATU objek JSON ringkas." --temp 0.0 -n 512
```

---

## Struktur Repositori

- `src/nusadoc/`:
  - v2 kompatibel penuh (utuh): [`templates.py`](./src/nusadoc/templates.py), [`degradations.py`](./src/nusadoc/degradations.py), [`generator.py`](./src/nusadoc/generator.py)
  - v3 12-genre baru: [`templates_v3.py`](./src/nusadoc/templates_v3.py), [`degradations_v3.py`](./src/nusadoc/degradations_v3.py), [`generator_v3.py`](./src/nusadoc/generator_v3.py), [`evaluator_v3.py`](./src/nusadoc/evaluator_v3.py)
- `scripts/`: [`build_dataset_v3.py`](./scripts/build_dataset_v3.py), [`publish_dataset_v3_hf.py`](./scripts/publish_dataset_v3_hf.py), [`publish_space_v3_hf.py`](./scripts/publish_space_v3_hf.py) (serta [`build_dataset.py`](./scripts/build_dataset.py) & [`export_gguf.py`](./scripts/export_gguf.py) v2 utuh)
- `colab_jobs/`: [`phase3_nusadoc_v3_qwen3_vl.py`](./colab_jobs/phase3_nusadoc_v3_qwen3_vl.py) (serta `phase1`/`phase2` utuh)
- `tests/`: [`test_nusadoc.py`](./tests/test_nusadoc.py) (14 unit test v2 utuh) + [`test_nusadoc_v3.py`](./tests/test_nusadoc_v3.py) (25 unit test v3)
- `space_playground/`: Kode static HF Space [`ridloabelian/nusadoc-playground`](https://huggingface.co/spaces/ridloabelian/nusadoc-playground) (24 sampel × 12 genre + tabel v2 vs v3 + panduan Ollama multimodal)

---

## Uji Lokal & Pemaketan

```bash
pip install -e ".[dev]"
python -B -m compileall -q src scripts tests
PYTHONDONTWRITEBYTECODE=1 pytest -v
PYTHONPATH=src python -B scripts/build_dataset_v3.py --audit-only
```

---

## Lisensi & Ekosistem Terkait

Seluruh kode, dataset `nusadoc-v3-bench`, adapter LoRA, dan bobot multimodal GGUF dirilis di bawah lisensi **Apache-2.0**.

- **Unified SDK & Pipeline:** [github.com/ridloabelian/nusastack](https://github.com/ridloabelian/nusastack) · [github.com/ridloabelian/nusastack-starter-kit](https://github.com/ridloabelian/nusastack-starter-kit) · [nusastack-playground](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
- **Ecosystem Hub:** [ridloabelian/ecosystem-hub](https://huggingface.co/spaces/ridloabelian/ecosystem-hub)
