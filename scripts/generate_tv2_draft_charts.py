"""
generate_tv2_draft_charts.py - Sinh 4 biểu đồ khoa học chất lượng cao (300 DPI, nền trắng sắc nét)
trực tiếp từ tệp JSON thực nghiệm gốc của Nhánh 2 (Pretrained PLM) để dùng cho
Báo cáo ACL cuối kỳ (report/acl_latex/full_report.tex) và Slide thuyết trình nhóm (report/slides/slides.pdf).

Các biểu đồ xuất ra tại outputs/figures/tv2_draft/:
  1. tv2_ablation_overview.png   : Tổng hợp 6 cấu hình cắt bỏ trên VLSP 2016 (Micro/Macro-F1 & Per-type)
  2. tv2_pareto_efficiency.png   : Đánh đổi Pareto Micro-F1 vs Peak VRAM (GB) & Thời gian huấn luyện (s)
  3. tv2_per_entity_heatmap.png  : Heatmap F1 theo 4 lớp VLSP 2016 & 10 lớp PhoNER_COVID19
  4. tv2_bootstrap_forest.png    : Biểu đồ Forest Plot khoảng tin cậy 95% Paired Bootstrap (1.000 lần)
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "figures" / "tv2_draft"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Phong cách xuất bản khoa học nền trắng, độ tương phản cao (tối ưu cả in ấn và chiếu bảng trắng)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
})

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#B91C1C"
SLATE = "#64748B"


def load_json(rel_path: str):
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def plot_ablation_overview():
    """Biểu đồ 1: So sánh 6 cấu hình cắt bỏ trên VLSP 2016 (Micro-F1, Macro-F1 & Per-type F1)."""
    comp = load_json("outputs/tables/plm_experiment_comparison.json")
    order = [
        ("exp03_phobert_freeze_backbone", "PhoBERT\nĐóng băng thân\n(exp03)"),
        ("exp02_xlmr_baseline", "XLM-R\nBaseline Syl\n(exp02)"),
        ("exp05_phobert_freeze_embeddings", "PhoBERT\nĐóng băng Emb\n(exp05)"),
        ("exp08_phobert_sched_cosine", "PhoBERT\nLịch Cosine\n(exp08)"),
        ("exp01_phobert_baseline", "PhoBERT\nBaseline last\n(exp01)"),
        ("exp10_phobert_pooling_concat4", "PhoBERT\nconcat_4 (Đỉnh)\n(exp10)"),
    ]
    by_id = {r["id"]: r for r in comp}
    labels = [lbl for _, lbl in order]
    micro = [by_id[eid]["test_f1"] * 100 for eid, _ in order]
    macro = [by_id[eid]["test_macro_f1"] * 100 for eid, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Micro-F1 & Macro-F1 (focus on full-finetuning vs frozen)
    x = np.arange(len(labels))
    w = 0.36
    colors_micro = [SLATE, AMBER, "#3B82F6", "#2563EB", NAVY, TEAL]
    bars1 = ax1.bar(x - w / 2, micro, width=w, color=colors_micro, edgecolor="#0F172A", linewidth=0.6, label="Micro-F1 (%)")
    bars2 = ax1.bar(x + w / 2, macro, width=w, color="#CBD5E1", edgecolor="#334155", linewidth=0.6, hatch="///", label="Macro-F1 (%)")

    for b, val in zip(bars1, micro):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.1, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b, val in zip(bars2, macro):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.1, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, color="#334155")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Entity-level F1 (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Tổng quan 6 Cấu hình Cắt bỏ trên VLSP 2016", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)
    ax1.set_axisbelow(True)

    # Panel B: Zoom per-type F1 cho 4 cấu hình tinh chỉnh tiêu biểu (exp02, exp05, exp01, exp10)
    ent_types = ["PER", "LOC", "MISC", "ORG"]
    focus_exps = [
        ("exp02_xlmr_baseline", "XLM-R Syl (exp02)", AMBER),
        ("exp05_phobert_freeze_embeddings", "PhoBERT Freeze Emb (exp05)", "#60A5FA"),
        ("exp01_phobert_baseline", "PhoBERT last (exp01)", NAVY),
        ("exp10_phobert_pooling_concat4", "PhoBERT concat_4 (exp10)", TEAL),
    ]
    x2 = np.arange(len(ent_types))
    w2 = 0.19
    for idx, (eid, lbl, col) in enumerate(focus_exps):
        vals = [by_id[eid]["per_type_f1"][et] * 100 for et in ent_types]
        offset = (idx - 1.5) * w2
        bars = ax2.bar(x2 + offset, vals, width=w2, color=col, edgecolor="#0F172A", linewidth=0.5, label=lbl)
        if eid in ("exp01_phobert_baseline", "exp10_phobert_pooling_concat4"):
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if eid == "exp10_phobert_pooling_concat4" else "normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ent_types, fontsize=10, fontweight="bold")
    ax2.set_ylim(72, 102)
    ax2.set_ylabel("Per-Entity F1 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Cải thiện Theo Từng Loại Thực thể (Zoom 72%–102%)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    ax2.set_axisbelow(True)

    fig.suptitle("Thí nghiệm Cắt bỏ (Ablation Study) Nhánh 2 trên Tập Kiểm thử VLSP 2016 (1.872 câu)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = OUT_DIR / "tv2_ablation_overview.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_p}")


def plot_pareto_efficiency():
    """Biểu đồ 2: Đánh đổi Pareto giữa Micro-F1 với Thời gian huấn luyện (s) và Đỉnh VRAM (GB)."""
    gc = load_json("outputs/tables/granularity_comparison_summary.json")
    exps = gc["plm_experiments"]
    # Bổ sung exp10 (PhoBERT concat_4 VLSP) để đường biên Pareto phản ánh đầy đủ đỉnh VLSP
    exp10_sum = load_json("outputs/logs/exp10_phobert_pooling_concat4/summary.json")
    exp10_tm = load_json("outputs/tables/exp10_phobert_pooling_concat4_test_metrics.json")
    exp10_lines = [json.loads(l) for l in (ROOT / "outputs/logs/exp10_phobert_pooling_concat4/metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    exp10_vram = max(l["metrics"]["gpu/max_memory_mb"] for l in exp10_lines if "gpu/max_memory_mb" in l.get("metrics", {}))

    points = []
    for e in exps:
        points.append({
            "id": e["exp_id"],
            "short": f"{'PhoBERT' if 'phobert' in e['exp_id'] else 'XLM-R'} ({'Word' if e['granularity']=='word' else 'Syl'})",
            "dataset": "VLSP 2016" if e["dataset"] == "vlsp" else "PhoNER",
            "model": "PhoBERT" if "phobert" in e["exp_id"] else "XLM-R",
            "gran": e["granularity"],
            "f1": e["metrics"]["overall"]["f1"] * 100,
            "time_min": e["resources"]["runtime_s"] / 60.0,
            "vram_gb": e["resources"]["max_gpu_memory_mb"] / 1024.0,
        })
    points.append({
        "id": "exp10_phobert_pooling_concat4",
        "short": "PhoBERT concat_4 (Word)",
        "dataset": "VLSP 2016",
        "model": "PhoBERT",
        "gran": "word",
        "f1": exp10_tm["overall"]["f1"] * 100,
        "time_min": exp10_sum["total_training_time_s"] / 60.0,
        "vram_gb": exp10_vram / 1024.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=300, sharey=True)

    # Offset nhãn thủ công tránh chồng lấn chữ
    offsets_time = {
        "exp01_phobert_baseline": (1.8, -0.06),
        "exp10_phobert_pooling_concat4": (1.8, 0.04),
        "exp13_phobert_vlsp_syllable": (1.8, -0.14),
        "exp02_xlmr_baseline": (1.6, 0.06),
        "exp14_xlmr_vlsp_word": (-12.5, -0.22),
        "exp15_phobert_phoner_word": (1.8, 0.05),
        "exp16_phobert_phoner_syllable": (1.8, 0.05),
        "exp17_xlmr_phoner_syllable": (1.6, 0.08),
        "exp18_xlmr_phoner_word": (-13.5, -0.22),
    }
    offsets_vram = {
        "exp01_phobert_baseline": (0.18, -0.05),
        "exp10_phobert_pooling_concat4": (0.18, 0.04),
        "exp13_phobert_vlsp_syllable": (0.18, -0.14),
        "exp02_xlmr_baseline": (-1.55, 0.14),
        "exp14_xlmr_vlsp_word": (-0.65, 0.18),
        "exp15_phobert_phoner_word": (0.18, 0.08),
        "exp16_phobert_phoner_syllable": (-0.35, 0.20),
        "exp17_xlmr_phoner_syllable": (-1.55, 0.24),
        "exp18_xlmr_phoner_word": (-1.75, -0.34),
    }

    for p in points:
        is_vlsp = (p["dataset"] == "VLSP 2016")
        col = NAVY if (p["model"] == "PhoBERT" and is_vlsp) else (
              TEAL if (p["model"] == "PhoBERT" and not is_vlsp) else (
              AMBER if is_vlsp else CORAL))
        marker = "o" if p["gran"] == "word" else "^"
        size = 150 if p["id"] in ("exp10_phobert_pooling_concat4", "exp17_xlmr_phoner_syllable") else 95
        edge = "#0F172A"

        ax1.scatter(p["time_min"], p["f1"], s=size, c=col, marker=marker, edgecolors=edge, linewidths=1.1, zorder=4)
        dx, dy = offsets_time[p["id"]]
        tag = f"{p['short']} [{p['dataset'][:4]}]\n{p['f1']:.2f}%"
        ax1.annotate(tag, (p["time_min"], p["f1"]), xytext=(p["time_min"] + dx, p["f1"] + dy),
                     fontsize=7.6, fontweight="bold" if size > 100 else "normal", color="#0F172A")

        ax2.scatter(p["vram_gb"], p["f1"], s=size, c=col, marker=marker, edgecolors=edge, linewidths=1.1, zorder=4)
        dx2, dy2 = offsets_vram[p["id"]]
        need_arrow = abs(dx2) > 0.3 or abs(dy2) > 0.14
        ax2.annotate(
            tag, (p["vram_gb"], p["f1"]), xytext=(p["vram_gb"] + dx2, p["f1"] + dy2),
            fontsize=7.5, fontweight="bold" if size > 100 else "normal", color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7} if need_arrow else None,
        )

    # Đánh dấu ngưỡng VRAM phần cứng 8 GB của RTX 4060 Laptop
    ax2.axvline(8.0, color=CORAL, linestyle=":", linewidth=1.4, zorder=2)
    ax2.text(8.08, 92.35, "Ngưỡng 8 GB VRAM\n(RTX 4060 Laptop)", fontsize=8.0, color=CORAL, fontweight="bold")

    ax1.set_xlabel("Tổng thời gian huấn luyện (phút)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Test Micro-F1 (%)", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, 66)
    ax1.set_ylim(92.2, 95.15)
    ax1.set_title("(a) Hiệu năng (Micro-F1) vs. Thời gian Huấn luyện", fontsize=11, fontweight="bold", pad=10)

    ax2.set_xlabel("Đỉnh bộ nhớ GPU (GB VRAM)", fontsize=10, fontweight="bold")
    ax2.set_xlim(3.5, 11.4)
    ax2.set_title("(b) Hiệu năng (Micro-F1) vs. Đỉnh Bộ nhớ GPU", fontsize=11, fontweight="bold", pad=10)

    # Legend gọn, rõ ràng
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="PhoBERT — VLSP (Word)", markerfacecolor=NAVY, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="^", color="w", label="PhoBERT — VLSP (Syl)", markerfacecolor=NAVY, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="PhoBERT — PhoNER (Word)", markerfacecolor=TEAL, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="^", color="w", label="PhoBERT — PhoNER (Syl)", markerfacecolor=TEAL, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="^", color="w", label="XLM-R — VLSP (Syl)", markerfacecolor=AMBER, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="XLM-R — VLSP (Word)", markerfacecolor=AMBER, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="^", color="w", label="XLM-R — PhoNER (Syl)", markerfacecolor=CORAL, markeredgecolor="#0F172A", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="XLM-R — PhoNER (Word)", markerfacecolor=CORAL, markeredgecolor="#0F172A", markersize=8),
    ]
    ax1.legend(handles=legend_elems, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)

    fig.suptitle("Biểu đồ Đánh đổi Pareto: Độ chính xác NER vs. Chi phí Huấn luyện (RTX 4060 Laptop 8 GB)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = OUT_DIR / "tv2_pareto_efficiency.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_p}")


def plot_per_entity_heatmap():
    """Biểu đồ 3: Heatmap F1 theo từng loại thực thể trên VLSP 2016 (4 lớp) & PhoNER_COVID19 (10 lớp)."""
    gc = load_json("outputs/tables/granularity_comparison_summary.json")
    by_id = {e["exp_id"]: e for e in gc["plm_experiments"]}
    exp10_tm = load_json("outputs/tables/exp10_phobert_pooling_concat4_test_metrics.json")

    # VLSP matrix
    vlsp_types = ["PER", "LOC", "MISC", "ORG"]
    vlsp_models = [
        ("PhoBERT\nconcat_4\n(Word)", exp10_tm["per_type"]),
        ("PhoBERT\nlast\n(Word)", by_id["exp01_phobert_baseline"]["metrics"]["per_type"]),
        ("PhoBERT\nlast\n(Syl)", by_id["exp13_phobert_vlsp_syllable"]["metrics"]["per_type"]),
        ("XLM-R\nlast\n(Syl)", by_id["exp02_xlmr_baseline"]["metrics"]["per_type"]),
        ("XLM-R\nlast\n(Word)", by_id["exp14_xlmr_vlsp_word"]["metrics"]["per_type"]),
    ]
    vlsp_mat = np.array([[m[t]["f1"] * 100 for _, m in vlsp_models] for t in vlsp_types])

    # PhoNER matrix (sắp theo độ khó giảm dần để dễ quan sát)
    phoner_types = ["DATE", "PATIENT_ID", "GENDER", "AGE", "LOCATION", "TRANSPORTATION", "NAME", "SYMPTOM_AND_DISEASE", "ORGANIZATION", "JOB"]
    phoner_short = ["DATE", "PATIENT_ID", "GENDER", "AGE", "LOCATION", "TRANSPORT.", "NAME", "SYMPTOM", "ORG", "JOB"]
    phoner_models = [
        ("PhoBERT\n(Word)", by_id["exp15_phobert_phoner_word"]["metrics"]["per_type"]),
        ("PhoBERT\n(Syl)", by_id["exp16_phobert_phoner_syllable"]["metrics"]["per_type"]),
        ("XLM-R\n(Syl)", by_id["exp17_xlmr_phoner_syllable"]["metrics"]["per_type"]),
        ("XLM-R\n(Word)", by_id["exp18_xlmr_phoner_word"]["metrics"]["per_type"]),
    ]
    phoner_mat = np.array([[m[t]["f1"] * 100 for _, m in phoner_models] for t in phoner_types])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.15]})

    for ax, mat, row_labels, col_labels, title, vmin in [
        (ax1, vlsp_mat, vlsp_types, [n for n, _ in vlsp_models], "(a) VLSP 2016 — 4 Loại Thực thể (1.872 câu)", 75.0),
        (ax2, phoner_mat, phoner_short, [n for n, _ in phoner_models], "(b) PhoNER_COVID19 — 10 Loại Thực thể (3.000 câu)", 50.0),
    ]:
        ax.grid(False)
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=100.0)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_xticklabels(col_labels, fontsize=8.8, fontweight="bold")
        ax.set_yticklabels(row_labels, fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

        for i in range(mat.shape[0]):
            row_max = mat[i].max()
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if val > (vmin + (100 - vmin) * 0.62) else "#0F172A"
                weight = "bold" if abs(val - row_max) < 1e-6 else "normal"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.6, fontweight=weight)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="F1 (%)")

    fig.suptitle("Bản đồ Nhiệt F1 (%) theo Từng Loại Thực thể — Nhánh 2 (In đậm = Tốt nhất từng hàng)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = OUT_DIR / "tv2_per_entity_heatmap.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_p}")


def plot_bootstrap_forest():
    """Biểu đồ 4: Forest Plot kiểm định Paired Bootstrap 95% CI cho 6 cặp đối chứng Nhánh 2."""
    gc = load_json("outputs/tables/granularity_comparison_summary.json")
    boot = gc["paired_bootstrap"]

    pairs = [
        ("vlsp_phobert_word_vs_syllable", "VLSP 2016 | PhoBERT (Word) − PhoBERT (Syl)"),
        ("phoner_phobert_word_vs_syllable", "PhoNER | PhoBERT (Word) − PhoBERT (Syl)"),
        ("vlsp_xlmr_syllable_vs_word", "VLSP 2016 | XLM-R (Syl) − XLM-R (Word)"),
        ("phoner_xlmr_syllable_vs_word", "PhoNER | XLM-R (Syl) − XLM-R (Word)"),
        ("vlsp_phobert_word_vs_xlmr_syllable", "VLSP 2016 | PhoBERT (Word) − XLM-R (Syl)"),
        ("phoner_phobert_word_vs_xlmr_syllable", "PhoNER | PhoBERT (Word) − XLM-R (Syl)"),
    ]

    fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=300)
    y_pos = np.arange(len(pairs))[::-1]

    ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.2, zorder=1)
    ax.axvspan(-0.9, 0.0, color="#FEF2F2", alpha=0.45, zorder=0)
    ax.axvspan(0.0, 2.8, color="#F0FDFA", alpha=0.45, zorder=0)

    for y, (key, label) in zip(y_pos, pairs):
        b = boot[key]
        delta = b["delta_f1"] * 100
        lo = b["ci95_low"] * 100
        hi = b["ci95_high"] * 100
        pval = b["p_value_two_sided"]
        sig = b["significant_005"]

        col = TEAL if sig else SLATE
        ax.errorbar(
            delta, y, xerr=[[delta - lo], [hi - delta]],
            fmt="o", color=col, ecolor=col, elinewidth=2.6, capsize=6, markersize=9,
            markeredgecolor="#0F172A", markeredgewidth=0.8, zorder=3,
        )
        sig_str = (
            "p < 0.001 (Có ý nghĩa)"
            if pval == 0.0
            else (f"p = {pval:.3f} (Có ý nghĩa)" if sig else f"p = {pval:.3f} (Chưa có ý nghĩa)")
        )
        ax.text(
            hi + 0.08, y,
            f"{delta:+.2f}%  [{lo:+.2f}%, {hi:+.2f}%]  |  {sig_str}",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if sig else "normal",
            color=TEAL if sig else "#334155",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in pairs], fontsize=9.2, fontweight="bold")
    ax.set_xlim(-1.0, 5.15)
    ax.set_xlabel("Chênh lệch Δ Micro-F1 (%) cùng Khoảng tin cậy 95% (Paired Bootstrap, 1.000 lần, seed=42)", fontsize=9.8, fontweight="bold")
    ax.set_title("Kiểm định Ý nghĩa Thống kê (Paired Bootstrap) cho 6 Cặp Đối chứng Nhánh 2", fontsize=11.8, fontweight="bold", pad=10)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_p = OUT_DIR / "tv2_bootstrap_forest.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_p}")


if __name__ == "__main__":
    plot_ablation_overview()
    plot_pareto_efficiency()
    plot_per_entity_heatmap()
    plot_bootstrap_forest()
    print("Hoàn tất sinh 4 biểu đồ 300 DPI cho báo cáo draft & slide landscape!")
