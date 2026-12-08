/* NusaDoc v1.0 Showcase UI */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  let samples = [];
  let activeGenre = "all";
  let activeIdx = 0;
  let viewMode = "json";

  function pct(v) {
    return `${(Number(v || 0) * 100).toFixed(1)}%`;
  }

  function deltaCell(base, ft) {
    const diff = (Number(ft || 0) - Number(base || 0)) * 100;
    const sign = diff >= 0 ? "+" : "";
    return `<td class="${diff >= 0 ? "delta-pos" : ""}">${sign}${diff.toFixed(1)} pp</td>`;
  }

  function renderBadges(el, sc) {
    if (!sc) { el.innerHTML = ""; return; }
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
      .filter((x) => activeGenre === "all" || x.s.doc_type === activeGenre)
      .map((x) => x.i);
  }

  function renderSample() {
    const visible = filteredIndices();
    if (!visible.length) return;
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

  function renderTables(metrics) {
    const bo = metrics.base.overall;
    const fo = metrics.finetuned.overall;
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

    $("bench-split-table").innerHTML = Object.keys(metrics.finetuned.per_split)
      .map((sp) => {
        const b = metrics.base.per_split[sp];
        const f = metrics.finetuned.per_split[sp];
        return `<tr><td>${sp}</td><td>${f.count}</td><td>${pct(b.field_acc)}</td><td><strong>${pct(f.field_acc)}</strong></td><td>${pct(b.exact_record_ok)}</td><td><strong>${pct(f.exact_record_ok)}</strong></td></tr>`;
      })
      .join("");

    $("bench-genre-table").innerHTML = Object.keys(metrics.finetuned.per_genre)
      .map((g) => {
        const b = metrics.base.per_genre[g];
        const f = metrics.finetuned.per_genre[g];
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

    const genres = ["all", ...Array.from(new Set(samples.map((s) => s.doc_type)))];
    $("genre-filter").innerHTML = genres
      .map((g) => `<button type="button" class="pill ${g === "all" ? "active" : ""}" data-g="${g}">${g === "all" ? "Semua Genre (12)" : g}</button>`)
      .join("");
    Array.from($("genre-filter").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeGenre = btn.dataset.g;
        Array.from($("genre-filter").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderSample();
      });
    });

    renderSample();
    renderTables(metrics);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
