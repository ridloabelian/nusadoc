/* NusaDoc v2.0 Showcase UI */
(function () {
  "use strict";

  const ALL_GENRES = [
    "faktur_pajak_ppn",
    "invoice_b2b_kwitansi",
    "struk_pos_umkm",
    "slip_gaji_pph21",
    "nota_retribusi_pemda",
    "surat_resmi_sk_disposisi",
    "rekening_koran_mutasi",
    "surat_jalan_logistik",
    "formulir_layanan_bpjs_publik",
  ];

  const CANONICAL_SPLITS = [
    "test_clean_tables_idr",
    "test_stamp_skew_degraded",
    "test_camera_perspective_shadow",
  ];

  const SPLIT_LABELS = {
    all: "Semua Split",
    test_clean_tables_idr: "Clean Tables IDR",
    test_stamp_skew_degraded: "Stamp & Skew Scanner",
    test_camera_perspective_shadow: "3D Camera Perspective",
    test_public_forms_sk: "Public Forms SK (v1)",
  };

  const $ = (id) => document.getElementById(id);
  let samples = [];
  let activeSplit = "all";
  let activeGenre = "all";
  let activeIdx = 0;
  let viewMode = "json";

  function pct(v) {
    if (v === undefined || v === null || Number.isNaN(Number(v))) return "–";
    return `${(Number(v) * 100).toFixed(1)}%`;
  }

  function deltaCell(base, ft) {
    if (base === undefined || ft === undefined) return "<td>–</td>";
    const diff = (Number(ft || 0) - Number(base || 0)) * 100;
    const sign = diff >= 0 ? "+" : "";
    return `<td class="${diff >= 0 ? "delta-pos" : ""}">${sign}${diff.toFixed(1)} pp</td>`;
  }

  function renderBadges(el, sc) {
    if (!sc) {
      el.innerHTML = "";
      return;
    }
    const items = [
      ["JSON", sc.json_valid === 1],
      ["No. Dok", sc.doc_number_ok === 1],
      ["Total IDR", sc.total_ok === 1],
      ["Line Items", sc.line_items_ok === 1],
      [`Exact ${(sc.exact_record_ok * 100).toFixed(0)}%`, sc.exact_record_ok === 1],
    ];
    el.innerHTML = items.map(([lbl, ok]) => `<span class="tag ${ok ? "ok" : "bad"}">${lbl}</span>`).join("");
  }

  function formatOutput(obj) {
    if (!obj) return "(Tidak ada output)";
    if (viewMode === "markdown") {
      return obj.summary_markdown || "(Kolom summary_markdown tidak tersedia)";
    }
    if (viewMode === "fields") {
      return [
        `doc_type     : ${obj.doc_type ?? "-"}`,
        `issuer_name  : ${obj.issuer_name ?? "-"}`,
        `tax_or_reg   : ${obj.issuer_tax_or_reg_id ?? "-"}`,
        `doc_number   : ${obj.doc_number ?? "-"}`,
        `doc_date     : ${obj.doc_date ?? "-"}`,
        `recipient    : ${obj.recipient_name ?? "-"}`,
        `items_count  : ${Array.isArray(obj.line_items) ? obj.line_items.length : 0}`,
        `subtotal_idr : ${obj.subtotal_idr ?? "-"}`,
        `tax_idr      : ${obj.tax_or_deduction_idr ?? "-"}`,
        `total_idr    : ${obj.total_idr ?? "-"}`,
      ].join("\n");
    }
    return JSON.stringify(obj, null, 2);
  }

  function filteredIndices() {
    return samples
      .map((s, i) => ({ s, i }))
      .filter(
        (x) =>
          (activeSplit === "all" || x.s.split === activeSplit) &&
          (activeGenre === "all" || x.s.doc_type === activeGenre)
      )
      .map((x) => x.i);
  }

  function renderSample() {
    const visible = filteredIndices();
    if (!visible.length) {
      $("sample-pills").innerHTML = `<span class="tag bad">0 sampel untuk filter aktif</span>`;
      $("doc-image").removeAttribute("src");
      $("doc-meta").textContent = `Tidak ada sampel untuk split="${activeSplit}" dan genre="${activeGenre}".`;
      $("gt-view").textContent = "(Tidak ada sampel untuk kombinasi filter ini)";
      $("base-view").textContent = "(Tidak ada sampel untuk kombinasi filter ini)";
      $("ft-view").textContent = "(Tidak ada sampel untuk kombinasi filter ini)";
      renderBadges($("base-badges"), null);
      renderBadges($("ft-badges"), null);
      return;
    }

    if (!visible.includes(activeIdx)) activeIdx = visible[0];

    $("sample-pills").innerHTML = visible
      .map((idx) => {
        const s = samples[idx];
        return `<button type="button" class="pill ${idx === activeIdx ? "active" : ""}" data-idx="${idx}">${s.doc_type} · ${s.split}</button>`;
      })
      .join("");

    Array.from($("sample-pills").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeIdx = Number(btn.dataset.idx);
        renderSample();
      });
    });

    const item = samples[activeIdx];
    $("doc-image").src = `./samples/${item.image_filename}`;
    $("doc-meta").textContent = `ID: ${item.id} | Split: ${item.split} | Efek Scan: ${(item.effects || []).join(", ")}`;
    $("gt-view").textContent = formatOutput(item.ground_truth);
    $("base-view").textContent = formatOutput(item.base_output);
    $("ft-view").textContent = formatOutput(item.finetuned_output);
    renderBadges($("base-badges"), item.base_scores);
    renderBadges($("ft-badges"), item.finetuned_scores);
  }

  function renderFilterStrips() {
    const splitSet = new Set(CANONICAL_SPLITS);
    samples.forEach((s) => splitSet.add(s.split));
    const splits = ["all", ...Array.from(splitSet)];
    $("split-filter").innerHTML = splits
      .map((sp) => {
        const count = sp === "all" ? samples.length : samples.filter((s) => s.split === sp).length;
        const label = SPLIT_LABELS[sp] || sp;
        return `<button type="button" class="pill ${sp === activeSplit ? "active" : ""}" data-sp="${sp}">${label} (${count})</button>`;
      })
      .join("");

    Array.from($("split-filter").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSplit = btn.dataset.sp;
        Array.from($("split-filter").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderSample();
      });
    });

    const genreSet = new Set(ALL_GENRES);
    samples.forEach((s) => genreSet.add(s.doc_type));
    const genres = ["all", ...Array.from(genreSet)];
    $("genre-filter").innerHTML = genres
      .map((g) => {
        const count = g === "all" ? samples.length : samples.filter((s) => s.doc_type === g).length;
        const label = g === "all" ? `Semua Genre (${count})` : `${g} (${count})`;
        return `<button type="button" class="pill ${g === activeGenre ? "active" : ""}" data-g="${g}">${label}</button>`;
      })
      .join("");

    Array.from($("genre-filter").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeGenre = btn.dataset.g;
        Array.from($("genre-filter").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderSample();
      });
    });
  }

  function renderTables(metrics) {
    const bo = metrics.base.overall;
    const fo = metrics.finetuned.overall;
    const verLabel = metrics.version ? `v${metrics.version}` : "v2.0";
    $("overall-heading").textContent = `Skor Keseluruhan Test Suite (${fo.count} Dokumen Unseen · Base vs NusaDoc ${verLabel} LoRA)`;

    const rows = [
      ["Valid JSON Rate", "json_valid"],
      ["Doc Type Accuracy", "doc_type_ok"],
      ["Issuer Name Exact", "issuer_ok"],
      ["NPWP / Reg ID Exact", "reg_id_ok"],
      ["Doc Number Exact", "doc_number_ok"],
      ["Total IDR Exact Match", "total_ok"],
      ["All Line Items Exact Match", "line_items_ok"],
      ["Macro Field Accuracy (9 Fields)", "field_acc"],
      ["Full Record 100% Exact Match", "exact_record_ok"],
    ];
    $("bench-overall-table").innerHTML = rows
      .map(([lbl, k]) => `<tr><td>${lbl}</td><td>${pct(bo[k])}</td><td><strong>${pct(fo[k])}</strong></td>${deltaCell(bo[k], fo[k])}</tr>`)
      .join("");

    const splitKeys = Array.from(
      new Set([...CANONICAL_SPLITS.filter((k) => metrics.finetuned.per_split[k]), ...Object.keys(metrics.finetuned.per_split)])
    );
    const splitRows = splitKeys.map((sp) => {
      const b = metrics.base.per_split[sp] || {};
      const f = metrics.finetuned.per_split[sp] || {};
      return `<tr><td>${sp}</td><td>${f.count ?? 0}</td><td>${pct(b.field_acc)}</td><td><strong>${pct(f.field_acc)}</strong></td><td>${pct(b.exact_record_ok)}</td><td><strong>${pct(f.exact_record_ok)}</strong></td></tr>`;
    });

    if (metrics.finetuned.shared_6_genres && metrics.base.shared_6_genres) {
      const b6 = metrics.base.shared_6_genres;
      const f6 = metrics.finetuned.shared_6_genres;
      splitRows.push(
        `<tr><td>shared_6_genres (v1 Parity)</td><td>${f6.count}</td><td>${pct(b6.field_acc)}</td><td><strong>${pct(f6.field_acc)}</strong></td><td>${pct(b6.exact_record_ok)}</td><td><strong>${pct(f6.exact_record_ok)}</strong></td></tr>`
      );
    }
    if (metrics.finetuned.new_3_genres && metrics.base.new_3_genres) {
      const b3 = metrics.base.new_3_genres;
      const f3 = metrics.finetuned.new_3_genres;
      splitRows.push(
        `<tr><td>new_3_genres (v2 Expansion)</td><td>${f3.count}</td><td>${pct(b3.field_acc)}</td><td><strong>${pct(f3.field_acc)}</strong></td><td>${pct(b3.exact_record_ok)}</td><td><strong>${pct(f3.exact_record_ok)}</strong></td></tr>`
      );
    }
    $("bench-split-table").innerHTML = splitRows.join("");

    const genreKeys = Array.from(new Set([...ALL_GENRES, ...Object.keys(metrics.finetuned.per_genre || {})]));
    $("bench-genre-table").innerHTML = genreKeys
      .map((g) => {
        const b = (metrics.base.per_genre || {})[g];
        const f = (metrics.finetuned.per_genre || {})[g];
        if (!f || !b) {
          return `<tr><td>${g}</td><td>0</td><td>–</td><td><strong>–</strong></td><td>–</td><td><strong>–</strong></td></tr>`;
        }
        return `<tr><td>${g}</td><td>${f.count}</td><td>${pct(b.total_ok)}</td><td><strong>${pct(f.total_ok)}</strong></td><td>${pct(b.exact_record_ok)}</td><td><strong>${pct(f.exact_record_ok)}</strong></td></tr>`;
      })
      .join("");
  }

  async function init() {
    Array.from($("view-tabs").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        viewMode = btn.dataset.mode;
        Array.from($("view-tabs").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderSample();
      });
    });

    const [sResp, mResp] = await Promise.all([
      fetch("./data/showcase_samples.json"),
      fetch("./data/eval_metrics.json"),
    ]);
    samples = await sResp.json();
    const metrics = await mResp.json();

    renderFilterStrips();
    renderSample();
    renderTables(metrics);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
