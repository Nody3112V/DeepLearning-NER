# -*- coding: utf-8 -*-
"""
generate_report_figures.py
Vẽ lại và Việt hóa đồng bộ toàn bộ 11 biểu đồ cho báo cáo ACL (report/acl_latex/full_report.tex).
- Lưu vào report/acl_latex/figures/ (và figures/attention/), KHÔNG chỉnh sửa src/, scripts/, outputs/.
- Chuẩn hóa dấu phẩy thập phân (,), dấu chấm hàng nghìn (.), đơn vị VRAM chuẩn nhị phân GiB (MiB / 1024).
- Khắc phục: đường gập ngược exp08 ở Hình 4, làm tròn fertility 1,04× ở Hình 6, viết hoa PHOBERT/XLMR ở Hình 2,
  tên tệp/hàm mã nguồn ở Hình 1, nhãn TV1 ở Hình 5, và đè chữ ở Hình 11.
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
LOGS_DIR = REPO_ROOT / "outputs" / "logs"
ATTN_SRC_DIR = REPO_ROOT / "outputs" / "figures" / "attention"

FIG_OUT_DIR = HERE / "figures"
ATTN_OUT_DIR = FIG_OUT_DIR / "attention"

FONT_REG_PATH = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="normal"))
FONT_BOLD_PATH = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
})


def fmt_vn(val: float, decimals: int = 2) -> str:
    """Định dạng số kiểu Việt (dấu phẩy thập phân) với làm tròn ROUND_HALF_UP."""
    q = Decimal("1") if decimals == 0 else Decimal(f"1e-{decimals}")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d}"
    if "." in s:
        ip, fp = s.split(".")
        return f"{ip},{fp}"
    return s


def vn_axis_formatter(decimals: int = 1) -> FuncFormatter:
    def _fmt(x: float, _pos: Any) -> str:
        if abs(x) < 1e-12:
            x = 0.0
        return fmt_vn(x, decimals)
    return FuncFormatter(_fmt)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# =============================================================================
# Hình 1: Sơ đồ kiến trúc BiLSTM-CharLSTM-CRF (gỡ sạch tên tệp/hàm mã nguồn)
# =============================================================================
def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#2c3e50",
    fontsize: float = 9.0,
    bold: bool = True,
    text_color: str = "#1a252f",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.35,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        zorder=4,
    )


def draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#34495e") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.4, color=color),
        zorder=2,
    )


def build_fig1_bilstm_arch() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 6.4))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    tokens = ["Bệnh_nhân", "18", "tại", "Hà_Nội"]
    out_tags = ["O", "B-PATIENT_ID", "O", "B-LOCATION"]
    xs = [1.05, 3.25, 5.45, 7.65]
    bw = 1.85

    for x, tag in zip(xs, out_tags):
        fc = "#d5f5e3" if tag != "O" else "#ecf0f1"
        ec = "#1e8449" if tag != "O" else "#7f8c8d"
        draw_box(ax, x, 5.65, bw, 0.48, tag, facecolor=fc, edgecolor=ec, fontsize=9.0)

    draw_box(
        ax,
        0.75,
        4.60,
        9.10,
        0.70,
        "Tầng Linear-chain CRF tự cài đặt\n"
        + r"Ma trận chuyển tiếp $\mathbf{A} \in \mathbb{R}^{|\mathcal{Y}|\times|\mathcal{Y}|}$  |  Huấn luyện: Forward Log-Sum-Exp NLL  |  Suy luận: Viterbi ràng buộc BIO",
        facecolor="#fdebd0",
        edgecolor="#ca6f1e",
        fontsize=8.4,
    )
    for x in xs:
        draw_arrow(ax, x + bw / 2, 5.36, x + bw / 2, 5.62)

    draw_box(
        ax,
        1.25,
        3.72,
        8.10,
        0.54,
        r"Dropout đầu ra ($p = 0{,}5$)  $\to$  Chiếu tuyến tính ($256 \to |\mathcal{Y}|$)  $\to$  Điểm phát xạ $\mathbf{P} \in \mathbb{R}^{B \times T \times |\mathcal{Y}|}$",
        facecolor="#ebdef0",
        edgecolor="#7d3c98",
        fontsize=8.6,
    )
    draw_arrow(ax, 5.30, 4.32, 5.30, 4.57)

    draw_box(
        ax,
        0.75,
        2.68,
        9.10,
        0.72,
        "Tầng mã hóa ngữ cảnh BiLSTM hai chiều (đóng gói chuỗi đệm động)\n"
        + r"Ghép nối [LSTM thuận (128 chiều) ; LSTM nghịch (128 chiều)]  $\to$  Ngữ cảnh trái–phải $\mathbf{h}_t \in \mathbb{R}^{256}$",
        facecolor="#d6eaf8",
        edgecolor="#2471a3",
        fontsize=8.7,
    )
    draw_arrow(ax, 5.30, 3.46, 5.30, 3.69)

    draw_box(
        ax,
        2.65,
        2.06,
        5.30,
        0.34,
        r"Ghép nối $[\mathbf{e}_{\mathrm{word}} ; \mathbf{e}_{\mathrm{char}}] \in \mathbb{R}^{200}$  $\to$  Dropout đầu vào ($p = 0{,}5$)",
        facecolor="#ffffff",
        edgecolor="#2c3e50",
        fontsize=8.2,
    )
    draw_arrow(ax, 5.30, 2.46, 5.30, 2.65)

    draw_box(
        ax,
        0.75,
        0.96,
        4.30,
        0.80,
        "Tầng nhúng từ (học từ đầu)\n"
        "Giữ phân biệt chữ hoa/thường\n"
        + r"$\mathbf{e}_{\mathrm{word}} \in \mathbb{R}^{100}$  (mã đệm = 0)",
        facecolor="#e8f8f5",
        edgecolor="#148f77",
        fontsize=8.4,
    )
    draw_box(
        ax,
        5.55,
        0.96,
        4.30,
        0.80,
        "Bộ mã hóa ký tự (Char-LSTM / Char-CNN)\n"
        + r"Nhúng ký tự (30 chiều) $\to$ BiLSTM hai chiều ($50 \times 2$)"
        + "\n"
        + r"$\mathbf{e}_{\mathrm{char}} \in \mathbb{R}^{100}$  (che mặt nạ <PAD>)",
        facecolor="#fef9e7",
        edgecolor="#b7950b",
        fontsize=8.4,
    )

    draw_arrow(ax, 3.25, 1.82, 4.10, 2.03)
    draw_arrow(ax, 7.35, 1.82, 6.50, 2.03)

    for x, tok in zip(xs, tokens):
        draw_box(ax, x, 0.16, bw, 0.48, tok, facecolor="#f4f6f7", edgecolor="#566573", fontsize=9.2)

    draw_arrow(ax, 2.85, 0.70, 2.85, 0.93)
    draw_arrow(ax, 7.75, 0.70, 7.75, 0.93)

    plt.tight_layout()
    fig.savefig(FIG_OUT_DIR / "bilstm_crf_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_OUT_DIR / "bilstm_crf_architecture.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Hình 3: BiLSTM-CharLSTM-CRF mức từ vs. mức âm tiết
# =============================================================================
def build_fig3_bilstm_word_vs_syl() -> None:
    files = {
        "phoner_word": TABLES_DIR / "ablation_bilstm_char_lstm_crf_test_metrics.json",
        "phoner_syl": TABLES_DIR / "w5_bilstm_char_lstm_crf_phoner_syllable_test_metrics.json",
        "vlsp_word": TABLES_DIR / "w5_bilstm_char_lstm_crf_vlsp_word_test_metrics.json",
        "vlsp_syl": TABLES_DIR / "w5_bilstm_char_lstm_crf_vlsp_syllable_test_metrics.json",
    }
    data = {k: load_json(p) for k, p in files.items()}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.45]}
    )
    color_word = "#1f77b4"
    color_syl = "#ff7f0e"

    labels_p1 = [
        "PhoNER\nMicro-F1",
        "PhoNER\nMacro-F1",
        "VLSP 2016\nMicro-F1",
        "VLSP 2016\nMacro-F1",
    ]
    word_vals = [
        data["phoner_word"]["overall"]["f1"] * 100,
        data["phoner_word"]["macro_f1"] * 100,
        data["vlsp_word"]["overall"]["f1"] * 100,
        data["vlsp_word"]["macro_f1"] * 100,
    ]
    syl_vals = [
        data["phoner_syl"]["overall"]["f1"] * 100,
        data["phoner_syl"]["macro_f1"] * 100,
        data["vlsp_syl"]["overall"]["f1"] * 100,
        data["vlsp_syl"]["macro_f1"] * 100,
    ]

    x1 = np.arange(len(labels_p1))
    w1 = 0.36
    b1 = ax1.bar(x1 - w1 / 2, word_vals, w1, label="Mức từ", color=color_word, edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x1 + w1 / 2, syl_vals, w1, label="Mức âm tiết", color=color_syl, edgecolor="black", linewidth=0.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                fmt_vn(h, 2),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_p1, fontsize=9.2)
    ax1.set_ylim(80, 98.2)
    ax1.yaxis.set_major_formatter(vn_axis_formatter(1))
    ax1.set_ylabel("F1 mức thực thể (%)", fontsize=10)
    ax1.set_title("(a) Tổng quan mức từ và mức âm tiết (BiLSTM-CharLSTM-CRF)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)

    phoner_types = sorted(
        data["phoner_word"]["per_type"].keys(),
        key=lambda t: data["phoner_word"]["per_type"][t]["f1"],
        reverse=True,
    )
    vlsp_types = sorted(
        data["vlsp_word"]["per_type"].keys(),
        key=lambda t: data["vlsp_word"]["per_type"][t]["f1"],
        reverse=True,
    )
    short_names = {
        "SYMPTOM_AND_DISEASE": "SYMPTOM",
        "TRANSPORTATION": "TRANSP.",
        "ORGANIZATION": "ORG (PhoNER)",
        "PATIENT_ID": "PATIENT_ID",
        "LOCATION": "LOCATION",
        "GENDER": "GENDER",
        "DATE": "DATE",
        "AGE": "AGE",
        "NAME": "NAME",
        "JOB": "JOB",
        "PER": "PER (VLSP)",
        "LOC": "LOC (VLSP)",
        "MISC": "MISC (VLSP)",
        "ORG": "ORG (VLSP)",
    }
    ent_labels = [short_names.get(t, t) for t in phoner_types] + [short_names.get(t, t) for t in vlsp_types]
    ent_word = (
        [data["phoner_word"]["per_type"][t]["f1"] * 100 for t in phoner_types]
        + [data["vlsp_word"]["per_type"][t]["f1"] * 100 for t in vlsp_types]
    )
    ent_syl = (
        [data["phoner_syl"]["per_type"][t]["f1"] * 100 for t in phoner_types]
        + [data["vlsp_syl"]["per_type"][t]["f1"] * 100 for t in vlsp_types]
    )

    n_phoner = len(phoner_types)
    gap = 1.5
    y2 = np.concatenate([
        np.arange(n_phoner, dtype=float),
        np.arange(n_phoner, len(ent_labels), dtype=float) + gap,
    ])
    h2 = 0.38
    ax2.barh(y2 - h2 / 2, ent_word, h2, label="Mức từ", color=color_word, edgecolor="black", linewidth=0.4)
    ax2.barh(y2 + h2 / 2, ent_syl, h2, label="Mức âm tiết", color=color_syl, edgecolor="black", linewidth=0.4)

    sep_y = n_phoner - 0.5 + gap / 2
    ax2.axhline(sep_y, color="#555555", linestyle=":", linewidth=1.2)
    ax2.text(56, sep_y - 0.14, "PhoNER_COVID19", fontsize=8.3, color="#444444", style="italic", va="bottom")
    ax2.text(56, sep_y + 0.14, "VLSP 2016", fontsize=8.3, color="#444444", style="italic", va="top")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ent_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(55, 102)
    ax2.xaxis.set_major_formatter(vn_axis_formatter(0))
    ax2.set_xlabel("F1 mức thực thể (%)", fontsize=10)
    ax2.set_title("(b) So sánh chi tiết theo từng loại thực thể", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(FIG_OUT_DIR / "bilstm_word_vs_syllable_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Hình 4: Đường cong hội tụ Nhánh 2 (khắc phục gập ngược ở exp08 + Việt hóa)
# =============================================================================
def build_fig4_training_convergence() -> None:
    specs = [
        ("exp01_phobert_baseline", "PhoBERT cơ sở (tầng cuối)", "#1f77b4", "o"),
        ("exp02_xlmr_baseline", "XLM-RoBERTa cơ sở (âm tiết)", "#ff7f0e", "s"),
        ("exp03_phobert_freeze_backbone", "PhoBERT đóng băng encoder", "#7f7f7f", "^"),
        ("exp05_phobert_freeze_embeddings", "PhoBERT đóng băng tầng nhúng", "#2ca02c", "v"),
        ("exp08_phobert_sched_cosine", "PhoBERT (lịch cosine)", "#d62728", "D"),
        ("exp10_phobert_pooling_concat4", "PhoBERT (ghép 4 tầng cuối)", "#9467bd", "P"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    for exp_id, label, color, marker in specs:
        by_epoch: Dict[int, Tuple[float, float]] = {}
        log_path = LOGS_DIR / exp_id / "metrics.jsonl"
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line).get("metrics", {})
            if "epoch" in m and "train/epoch_loss" in m and "dev/f1_micro" in m:
                ep = int(m["epoch"])
                by_epoch[ep] = (float(m["dev/f1_micro"]) * 100.0, float(m["train/epoch_loss"]))
        epochs = sorted(by_epoch.keys())
        assert epochs == [1, 2, 3, 4], f"{exp_id} epochs={epochs}"
        dev_f1s = [by_epoch[e][0] for e in epochs]
        losses = [by_epoch[e][1] for e in epochs]

        ax1.plot(epochs, dev_f1s, label=label, color=color, marker=marker, linewidth=2.0, markersize=6.5)
        ax2.plot(epochs, losses, label=label, color=color, marker=marker, linewidth=2.0, markersize=6.5)

    ax1.set_title("Hội tụ Micro-F1 trên tập thẩm định (Dev)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Dev Micro-F1 (%)", fontsize=10)
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_ylim(-2, 102)
    ax1.yaxis.set_major_formatter(vn_axis_formatter(0))
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.5)

    ax2.set_title("Diễn biến mất mát huấn luyện theo epoch", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Mất mát (Cross-Entropy)", fontsize=10)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.yaxis.set_major_formatter(vn_axis_formatter(1))
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_OUT_DIR / "training_convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Hình 5, 6, 7: Ma trận đối chứng mức từ – âm tiết (Việt hóa, GiB, ROUND_HALF_UP)
# =============================================================================
def build_figs_5_6_7_granularity() -> None:
    gc = load_json(TABLES_DIR / "granularity_comparison_summary.json")
    by_id = {r["exp_id"]: r for r in gc["plm_experiments"]}
    tv1_by_id = {r["exp_id"]: r for r in gc["tv1_bilstm_experiments"]}

    # --- Hình 5: So sánh F1 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=False)
    vlsp_order = [
        ("exp01_phobert_baseline", "PhoBERT\n(Từ)"),
        ("exp13_phobert_vlsp_syllable", "PhoBERT\n(Âm tiết)"),
        ("exp02_xlmr_baseline", "XLM-R\n(Âm tiết)"),
        ("exp14_xlmr_vlsp_word", "XLM-R\n(Từ)"),
    ]
    x = np.arange(len(vlsp_order))
    w = 0.35
    v_micro = [by_id[eid]["metrics"]["overall"]["f1"] * 100 for eid, _ in vlsp_order]
    v_macro = [by_id[eid]["metrics"]["macro_f1"] * 100 for eid, _ in vlsp_order]

    b1 = axes[0].bar(x - w / 2, v_micro, w, label="Micro-F1", color="#1f77b4", edgecolor="black", linewidth=0.6)
    b2 = axes[0].bar(x + w / 2, v_macro, w, label="Macro-F1", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    axes[0].set_title("VLSP 2016 (1.872 câu kiểm thử | 4 loại thực thể)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in vlsp_order], fontsize=9.2)
    axes[0].set_ylabel("F1 mức thực thể (%)", fontsize=10)
    axes[0].set_ylim(82, 98)
    axes[0].yaxis.set_major_formatter(vn_axis_formatter(0))
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(loc="lower right", fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, h + 0.25, fmt_vn(h, 2),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    phoner_order = [
        ("tv1", "baseline_bilstm_word", "BiLSTM\n(Từ)"),
        ("tv1", "ablation_bilstm_char_lstm_crf", "BiLSTM-CRF\n(Từ)"),
        ("plm", "exp15_phobert_phoner_word", "PhoBERT\n(Từ)"),
        ("plm", "exp16_phobert_phoner_syllable", "PhoBERT\n(Âm tiết)"),
        ("plm", "exp17_xlmr_phoner_syllable", "XLM-R\n(Âm tiết)"),
        ("plm", "exp18_xlmr_phoner_word", "XLM-R\n(Từ)"),
    ]
    x2 = np.arange(len(phoner_order))
    p_micro, p_macro = [], []
    for src_kind, eid, _ in phoner_order:
        rec = tv1_by_id[eid] if src_kind == "tv1" else by_id[eid]
        p_micro.append(rec["metrics"]["overall"]["f1"] * 100)
        p_macro.append(rec["metrics"]["macro_f1"] * 100)

    b3 = axes[1].bar(x2 - w / 2, p_micro, w, label="Micro-F1", color="#2ca02c", edgecolor="black", linewidth=0.6)
    b4 = axes[1].bar(x2 + w / 2, p_macro, w, label="Macro-F1", color="#d62728", edgecolor="black", linewidth=0.6)
    axes[1].axvline(1.5, color="gray", linestyle=":", linewidth=1.2)
    axes[1].set_title("PhoNER_COVID19 (3.000 câu kiểm thử | 10 loại thực thể)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([lbl for _, _, lbl in phoner_order], fontsize=8.8)
    axes[1].set_ylabel("F1 mức thực thể (%)", fontsize=10)
    axes[1].set_ylim(80, 98)
    axes[1].yaxis.set_major_formatter(vn_axis_formatter(0))
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="lower right", fontsize=9)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2, h + 0.25, fmt_vn(h, 2),
                ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            )

    fig.suptitle("So sánh F1 mức thực thể giữa mức từ và mức âm tiết", fontsize=13.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_OUT_DIR / "granularity_f1_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Trục x chung cho Hình 6 & Hình 7
    all_plm_plot = [
        ("exp01_phobert_baseline", "VLSP\nPhoBERT\n(Từ)"),
        ("exp13_phobert_vlsp_syllable", "VLSP\nPhoBERT\n(Âm tiết)"),
        ("exp02_xlmr_baseline", "VLSP\nXLM-R\n(Âm tiết)"),
        ("exp14_xlmr_vlsp_word", "VLSP\nXLM-R\n(Từ)"),
        ("exp15_phobert_phoner_word", "PhoNER\nPhoBERT\n(Từ)"),
        ("exp16_phobert_phoner_syllable", "PhoNER\nPhoBERT\n(Âm tiết)"),
        ("exp17_xlmr_phoner_syllable", "PhoNER\nXLM-R\n(Âm tiết)"),
        ("exp18_xlmr_phoner_word", "PhoNER\nXLM-R\n(Từ)"),
    ]
    xp = np.arange(len(all_plm_plot))
    colors = ["#1f77b4", "#6baed6", "#ff7f0e", "#fdae6b"] * 2
    xt_labels = [lbl for _, lbl in all_plm_plot]

    # --- Hình 6: Độ dài chuỗi & hệ số tách từ phụ ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    raw_toks = [by_id[eid]["test_seq_stats"]["avg_tokens"] for eid, _ in all_plm_plot]
    avg_sws = [by_id[eid]["test_seq_stats"]["avg_subwords"] for eid, _ in all_plm_plot]
    ferts = [by_id[eid]["test_seq_stats"]["subword_fertility"] for eid, _ in all_plm_plot]

    w3 = 0.36
    b_raw = axes[0].bar(xp - w3 / 2, raw_toks, w3, label="Token đầu vào trung bình", color="#9467bd", edgecolor="black", linewidth=0.6)
    b_sw = axes[0].bar(xp + w3 / 2, avg_sws, w3, label="Chuỗi từ phụ trung bình", color="#17becf", edgecolor="black", linewidth=0.6)
    axes[0].axvline(3.5, color="gray", linestyle="--", linewidth=1.1)
    axes[0].set_title("Độ dài token gốc và chuỗi từ phụ (tập kiểm thử)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(xt_labels, fontsize=8.3)
    axes[0].set_ylabel("Độ dài trung bình / câu", fontsize=10)
    axes[0].set_ylim(0, 68)
    axes[0].yaxis.set_major_formatter(vn_axis_formatter(0))
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(loc="upper left", fontsize=8.8)
    for bars in (b_raw, b_sw):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, h + 0.7, fmt_vn(h, 1),
                ha="center", va="bottom", fontsize=7.8,
            )

    bars_f = axes[1].bar(xp, ferts, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axvline(3.5, color="gray", linestyle="--", linewidth=1.1)
    axes[1].axhline(1.0, color="black", linestyle=":", linewidth=1.1, label="Tỷ lệ lý tưởng 1,0 từ phụ/token")
    axes[1].set_title("Hệ số tách từ phụ (từ phụ / token)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(xt_labels, fontsize=8.3)
    axes[1].set_ylabel("Từ phụ / token", fontsize=10)
    axes[1].set_ylim(0.8, 2.3)
    axes[1].yaxis.set_major_formatter(vn_axis_formatter(1))
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper left", fontsize=8.8)
    for bar in bars_f:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, h + 0.03, fmt_vn(h, 2) + "×",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold",
        )

    fig.suptitle(
        "Ảnh hưởng của mức biểu diễn và bộ tách từ phụ lên độ dài chuỗi đầu vào",
        fontsize=13.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_OUT_DIR / "granularity_sequence_length.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Hình 7: Thời gian huấn luyện và VRAM (GiB) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    runtimes = [by_id[eid]["resources"]["runtime_s"] / 60.0 for eid, _ in all_plm_plot]
    vrams_gib = [by_id[eid]["resources"]["max_gpu_memory_mb"] / 1024.0 for eid, _ in all_plm_plot]

    bars_t = axes[0].bar(xp, runtimes, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].axvline(3.5, color="gray", linestyle="--", linewidth=1.1)
    axes[0].set_title("Tổng thời gian huấn luyện (phút)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(xt_labels, fontsize=8.3)
    axes[0].set_ylabel("Thời gian huấn luyện (phút)", fontsize=10)
    axes[0].set_ylim(0, 68)
    axes[0].yaxis.set_major_formatter(vn_axis_formatter(0))
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    for bar in bars_t:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, h + 0.7, fmt_vn(h, 1),
            ha="center", va="bottom", fontsize=8.3, fontweight="bold",
        )

    bars_m = axes[1].bar(xp, vrams_gib, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axvline(3.5, color="gray", linestyle="--", linewidth=1.1)
    axes[1].axhline(8.0, color="#d62728", linestyle=":", linewidth=1.4, label="Giới hạn VRAM vật lý RTX 4060 (8,0 GiB)")
    axes[1].set_title("Bộ nhớ GPU đỉnh (GiB)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(xt_labels, fontsize=8.3)
    axes[1].set_ylabel("Bộ nhớ GPU đỉnh (GiB)", fontsize=10)
    axes[1].set_ylim(0, 11.8)
    axes[1].yaxis.set_major_formatter(vn_axis_formatter(0))
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper left", fontsize=8.8)
    for bar in bars_m:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, h + 0.16, fmt_vn(h, 2),
            ha="center", va="bottom", fontsize=8.3, fontweight="bold",
        )

    fig.suptitle(
        "Chi phí thời gian huấn luyện và bộ nhớ GPU theo mô hình và mức biểu diễn",
        fontsize=13.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_OUT_DIR / "granularity_runtime_memory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Hình 8: Đường cong few-shot LLM + độ trễ
# =============================================================================
def build_fig8_llm_sweep() -> None:
    res = load_json(TABLES_DIR / "llm_fewshot_sweep.json")
    rows = res["rows"]
    zs = next((r for r in rows if r["n_shot"] == 0), None)

    label_map = {"bm25": "BM25", "random": "Ngẫu nhiên"}
    order = ["bm25", "random"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for sel in order:
        pts = ([zs] if zs else []) + sorted(
            (r for r in rows if r["selection"] == sel),
            key=lambda r: r["n_shot"],
        )
        ks = [r["n_shot"] for r in pts]
        f1 = [100.0 * r["f1"] for r in pts]
        err = [
            [max(0.0, 100.0 * (r["f1"] - r["f1_ci95"][0])) for r in pts],
            [max(0.0, 100.0 * (r["f1_ci95"][1] - r["f1"])) for r in pts],
        ]
        ax1.errorbar(ks, f1, yerr=err, marker="o", capsize=3.5, linewidth=1.8, label=label_map[sel])
        lat = [r["median_latency_s"] for r in pts]
        ax2.plot(ks, lat, marker="o", linewidth=1.8, label=label_map[sel])

    ax1.set_title("Micro-F1 theo số ví dụ ngữ cảnh k (CI 95%)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Số ví dụ ngữ cảnh k", fontsize=9.5)
    ax1.set_ylabel("Micro-F1 (%)", fontsize=9.5)
    ax1.set_xticks([0, 2, 4, 6, 8, 10])
    ax1.set_ylim(83.2, 97.6)
    ax1.yaxis.set_major_formatter(vn_axis_formatter(0))
    ax1.grid(alpha=0.35, linestyle="--")
    ax1.legend(loc="upper left", fontsize=9)

    ax2.set_title("Độ trễ suy luận trung vị", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Số ví dụ ngữ cảnh k", fontsize=9.5)
    ax2.set_ylabel("Thời gian (giây / câu)", fontsize=9.5)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.yaxis.set_major_formatter(vn_axis_formatter(1))
    ax2.grid(alpha=0.35, linestyle="--")
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    fig.savefig(FIG_OUT_DIR / "llm_fewshot_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Hình 9: Ma trận nhầm lẫn 5 mô hình (100 câu PhoNER_COVID19)
# =============================================================================
def build_fig9_cross_confusion() -> None:
    res = load_json(TABLES_DIR / "cross_branch_subset100.json")
    names = res["models"]
    labels = res["labels"]
    short_type = {
        "PATIENT_ID": "PID",
        "LOCATION": "LOC",
        "ORGANIZATION": "ORG",
        "SYMPTOM_AND_DISEASE": "SYMPTOM",
        "TRANSPORTATION": "TRANSP",
    }
    disp_map = {
        "BiLSTM-CRF": "BiLSTM-CRF",
        "PhoBERT": "PhoBERT",
        "XLM-R": "XLM-R",
        "LLM-0shot": "LLM 0 mẫu",
        "LLM-10shot-BM25": "LLM 10 mẫu BM25",
    }
    short = [short_type.get(t, t) for t in labels]

    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.6), squeeze=False)
    for ax, n in zip(axes[0], names):
        cm = np.array(res["per_model"][n]["confusion"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(
                        j, i, int(cm[i, j]), ha="center", va="center", fontsize=6.8,
                        color="white" if norm[i, j] > 0.6 else "black",
                    )
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(short, rotation=90, fontsize=7.2)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(short, fontsize=7.2)
        ax.set_xlabel("Dự đoán", fontsize=8.5)
        f1_val = 100.0 * res["per_model"][n]["f1"]
        ax.set_title(f"{disp_map.get(n, n)} (F1 {fmt_vn(f1_val, 1)}%)", fontsize=9.2, fontweight="bold")
    axes[0][0].set_ylabel("Nhãn vàng", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_OUT_DIR / "cross_branch_confusion_subset100.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Hình 2, 10, 11: Việt hóa sạch các bản đồ chú ý (giữ 100% pixel heatmap gốc)
# =============================================================================
def _load_pil_fonts(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, size)


def _detect_cb_ticks(arr: np.ndarray, cb_right: int, y1: int, y2: int) -> List[int]:
    """Trả về tọa độ y của các vạch chia thanh màu theo thứ tự từ dưới lên trên."""
    dark = arr.max(axis=2) < 80
    col = dark[y1 - 5 : y2 + 6, cb_right + 5]
    idx = np.where(col)[0]
    ticks: List[int] = []
    if len(idx) > 0:
        splits = np.where(np.diff(idx) > 2)[0] + 1
        for seg in np.split(idx, splits):
            ticks.append(int(round(y1 - 5 + seg.mean())))
    return sorted(ticks, reverse=True)


def _draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_top: float,
    lines: Sequence[Tuple[str, ImageFont.FreeTypeFont]],
    line_gap: int = 8,
    fill: str = "#111827",
) -> None:
    y = y_top
    for text, font in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw / 2, y - bbox[1]), text, font=font, fill=fill)
        y += th + line_gap


def _replace_cb_ticks(
    im: Image.Image,
    arr: np.ndarray,
    cb_right: int,
    y1: int,
    y2: int,
    labels: Sequence[str],
    font_size: int,
    erase_width: int = 128,
) -> None:
    ticks = _detect_cb_ticks(arr, cb_right, y1, y2)
    assert len(ticks) == len(labels), f"Tick mismatch at cb_right={cb_right}: got {len(ticks)} vs {len(labels)}"
    draw = ImageDraw.Draw(im)
    draw.rectangle([cb_right + 20, y1 - 35, cb_right + 20 + erase_width, y2 + 35], fill="#FFFFFF")
    font = _load_pil_fonts(font_size, bold=False)
    for ty, lbl in zip(ticks, labels):
        draw.text((cb_right + 26, ty), lbl, font=font, fill="#111827", anchor="lm")


def _paste_rotated_text(
    im: Image.Image,
    text: str,
    cx: int,
    cy: int,
    font_size: int,
    bold: bool = True,
) -> None:
    font = _load_pil_fonts(font_size, bold=bold)
    tmp = Image.new("RGB", (1200, 140), "#FFFFFF")
    dtmp = ImageDraw.Draw(tmp)
    bbox = dtmp.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0] + 16, bbox[3] - bbox[1] + 16
    card = Image.new("RGB", (tw, th), "#FFFFFF")
    dcard = ImageDraw.Draw(card)
    dcard.text((8 - bbox[0], 8 - bbox[1]), text, font=font, fill="#111827")
    rot = card.rotate(90, expand=True)
    im.paste(rot, (cx - rot.width // 2, cy - rot.height // 2))


def build_fig2_attention_compare() -> None:
    src = ATTN_SRC_DIR / "phobert_vs_xlmr_phoner_test_00277_L12_Hmean_word.png"
    im = Image.open(src).convert("RGB")
    arr = np.array(im)
    draw = ImageDraw.Draw(im)

    # Xóa suptitle và 2 tiêu đề con
    draw.rectangle([0, 0, im.width, 336], fill="#FFFFFF")
    # Xóa nhãn Query Token (trái và phải)
    draw.rectangle([15, 340, 86, 1605], fill="#FFFFFF")
    draw.rectangle([2320, 340, 2386, 1605], fill="#FFFFFF")
    # Xóa nhãn Key Token phía dưới x-ticks (trái: y>=1990; phải: y>=1922)
    draw.rectangle([500, 1990, 2100, im.height], fill="#FFFFFF")
    draw.rectangle([2700, 1922, 4200, im.height], fill="#FFFFFF")

    f_sup = _load_pil_fonts(49, bold=True)
    _draw_centered_multiline(
        draw, im.width / 2, 34,
        [("Đối chiếu tự chú ý: PhoBERT và XLM-RoBERTa (Key=tổng, Query=trung bình, chuẩn hóa hàng)", f_sup)],
    )

    f_sub1 = _load_pil_fonts(38, bold=True)
    f_sub2 = _load_pil_fonts(35, bold=True)
    _draw_centered_multiline(
        draw, (564 + 1823) / 2, 212,
        [
            ("PhoBERT-base-v2 (mức từ, câu kiểm thử #277)", f_sub1),
            ("Tầng 12 | TB 12 đầu | 15 từ → 17 từ phụ (hố chú ý 43,0%)", f_sub2),
        ],
        line_gap=10,
    )
    _draw_centered_multiline(
        draw, (2774 + 4034) / 2, 212,
        [
            ("XLM-RoBERTa-base (mức âm tiết, câu kiểm thử #277)", f_sub1),
            ("Tầng 12 | TB 12 đầu | 20 âm tiết → 27 từ phụ (hố chú ý 46,7%)", f_sub2),
        ],
        line_gap=10,
    )

    _paste_rotated_text(im, "Từ truy vấn (Query)", 50, (343 + 1602) // 2, font_size=36, bold=True)
    _paste_rotated_text(im, "Từ truy vấn (Query)", 2354, (343 + 1602) // 2, font_size=36, bold=True)

    f_ax = _load_pil_fonts(36, bold=True)
    _draw_centered_multiline(draw, (564 + 1823) / 2, 2002, [("Từ được chú ý (Key)", f_ax)])
    _draw_centered_multiline(draw, (2774 + 4034) / 2, 1938, [("Từ được chú ý (Key)", f_ax)])

    _replace_cb_ticks(im, arr, 1927, 343, 1602, ["0,0", "0,1", "0,2", "0,3", "0,4", "0,5", "0,6", "0,7"], font_size=34, erase_width=115)
    _replace_cb_ticks(im, arr, 4137, 343, 1602, ["0,0", "0,2", "0,4", "0,6", "0,8"], font_size=34, erase_width=115)

    im.save(ATTN_OUT_DIR / "phobert_vs_xlmr_phoner_test_00277_L12_Hmean_word.png", dpi=(300, 300))


def build_fig10_attn_layers() -> None:
    src = ATTN_SRC_DIR / "phobert_vlsp_word_test_00627_L1_4_8_12_Hmean_word.png"
    im = Image.open(src).convert("RGB")
    arr = np.array(im)
    draw = ImageDraw.Draw(im)

    draw.rectangle([0, 0, im.width, 200], fill="#FFFFFF")
    draw.rectangle([200, 365, 3420, 432], fill="#FFFFFF")
    draw.rectangle([200, 1848, 3420, 1912], fill="#FFFFFF")

    f_sup1 = _load_pil_fonts(46, bold=True)
    f_sup2 = _load_pil_fonts(42, bold=True)
    _draw_centered_multiline(
        draw, im.width / 2, 30,
        [
            ("Diễn biến tự chú ý qua các tầng — PhoBERT-base-v2 (câu VLSP #627)", f_sup1),
            ("(Key=tổng, Query=trung bình, mức từ)", f_sup2),
        ],
        line_gap=10,
    )

    f_sub = _load_pil_fonts(38, bold=True)
    _draw_centered_multiline(draw, (365 + 1495) / 2, 376, [("Tầng 1/12 (TB 12 đầu) | Khối lượng <s>/</s> = 19,9%", f_sub)])
    _draw_centered_multiline(draw, (2083 + 3213) / 2, 376, [("Tầng 4/12 (TB 12 đầu) | Khối lượng <s>/</s> = 62,6%", f_sub)])
    _draw_centered_multiline(draw, (365 + 1495) / 2, 1856, [("Tầng 8/12 (TB 12 đầu) | Khối lượng <s>/</s> = 62,0%", f_sub)])
    _draw_centered_multiline(draw, (2083 + 3213) / 2, 1856, [("Tầng 12/12 (TB 12 đầu) | Khối lượng <s>/</s> = 53,5%", f_sub)])

    _replace_cb_ticks(im, arr, 1575, 442, 1562, ["0,00", "0,05", "0,10", "0,15", "0,20", "0,25"], font_size=34, erase_width=130)
    _replace_cb_ticks(im, arr, 3293, 442, 1562, ["0,00", "0,05", "0,10", "0,15", "0,20", "0,25"], font_size=34, erase_width=130)
    _replace_cb_ticks(im, arr, 1575, 1922, 3042, ["0,0", "0,1", "0,2", "0,3", "0,4", "0,5"], font_size=34, erase_width=115)
    _replace_cb_ticks(im, arr, 3293, 1922, 3042, ["0,0", "0,2", "0,4", "0,6", "0,8"], font_size=34, erase_width=115)

    im.save(ATTN_OUT_DIR / "phobert_vlsp_word_test_00627_L1_4_8_12_Hmean_word.png", dpi=(300, 300))


def build_fig11_attn_heads() -> None:
    """Chống đè chữ hàng 1–2 bằng cách chèn khoảng trắng và tái sử dụng phần nhãn x-tick sạch từ hàng 2."""
    src = ATTN_SRC_DIR / "phobert_vlsp_word_test_00627_L12_Hheads_0_2_4_6_8_11_word.png"
    orig = Image.open(src).convert("RGB")
    arr_orig = np.array(orig)

    # Đầu tiên chuẩn hóa colorbar ticks trên bản gốc theo đúng tọa độ gốc
    _replace_cb_ticks(orig, arr_orig, 1566, 390, 1533, ["0,0", "0,2", "0,4", "0,6", "0,8"], font_size=34, erase_width=110)
    _replace_cb_ticks(orig, arr_orig, 3034, 390, 1533, ["0,0", "0,2", "0,4", "0,6", "0,8"], font_size=34, erase_width=110)
    _replace_cb_ticks(orig, arr_orig, 4502, 390, 1533, ["0,0", "0,1", "0,2", "0,3", "0,4", "0,5", "0,6", "0,7", "0,8"], font_size=34, erase_width=110)
    _replace_cb_ticks(orig, arr_orig, 1566, 1783, 2927, ["0,0", "0,2", "0,4", "0,6", "0,8"], font_size=34, erase_width=110)
    _replace_cb_ticks(orig, arr_orig, 3034, 1783, 2927, ["0,0", "0,1", "0,2", "0,3", "0,4", "0,5", "0,6", "0,7"], font_size=34, erase_width=110)
    _replace_cb_ticks(orig, arr_orig, 4502, 1783, 2927, ["0,0", "0,2", "0,4", "0,6", "0,8"], font_size=34, erase_width=110)

    # Trích 2 băng hình sạch hoàn toàn:
    # - Hàng 1: từ đỉnh khung heatmap (y=388) tới đáy khung heatmap (y=1535)
    # - Hàng 2: từ đỉnh khung heatmap (y=1781) tới hết x-ticks đáy (y=3200)
    row1_box = orig.crop((0, 388, orig.width, 1535))       # cao 1147
    row2_full = orig.crop((0, 1781, orig.width, 3200))     # cao 1419
    # Xóa mũi chữ xanh từ hàng 1 lọt xuống góc trên-trái các ô hàng 2 (trên dòng 'Ban')
    dr2 = ImageDraw.Draw(row2_full)
    for x1, x2 in [(250, 339), (1700, 1807), (3160, 3275)]:
        dr2.rectangle([x1, 0, x2, 18], fill="#FFFFFF")
    # Nhãn x-tick sạch của cả 3 cột ở hàng 2 (y=2929..3195 trong orig)
    clean_xticks = orig.crop((0, 2929, orig.width, 3195))  # cao 266

    top_header_h = 388
    gap_after_r1_ticks = 95
    y_r1_box = top_header_h
    y_r1_ticks = y_r1_box + row1_box.height + 2
    y_r2_title = y_r1_ticks + clean_xticks.height + 28
    y_r2_box = y_r2_title + 56
    new_h = y_r2_box + row2_full.height + 20

    canvas = Image.new("RGB", (orig.width, new_h), "#FFFFFF")
    canvas.paste(row1_box, (0, y_r1_box))
    canvas.paste(clean_xticks, (0, y_r1_ticks))
    canvas.paste(row2_full, (0, y_r2_box))

    draw = ImageDraw.Draw(canvas)
    f_sup1 = _load_pil_fonts(46, bold=True)
    f_sup2 = _load_pil_fonts(42, bold=True)
    _draw_centered_multiline(
        draw, canvas.width / 2, 32,
        [
            ("So sánh các đầu chú ý — PhoBERT-base-v2 (câu VLSP #627, tầng 12/12)", f_sup1),
            ("(Key=tổng, Query=trung bình, loại bỏ <s>/</s>, chuẩn hóa tổng hàng = 1)", f_sup2),
        ],
        line_gap=10,
    )

    f_sub = _load_pil_fonts(39, bold=True)
    col_centers = [(341 + 1484) / 2, (1809 + 2952) / 2, (3277 + 4420) / 2]
    r1_titles = [
        "Tầng 12 — Đầu 0 | Hố chú ý 17,8%",
        "Tầng 12 — Đầu 2 | Hố chú ý 81,1%",
        "Tầng 12 — Đầu 4 | Hố chú ý 70,6%",
    ]
    r2_titles = [
        "Tầng 12 — Đầu 6 | Hố chú ý 82,5%",
        "Tầng 12 — Đầu 8 | Hố chú ý 78,5%",
        "Tầng 12 — Đầu 11 | Hố chú ý 26,8%",
    ]
    for cx, title in zip(col_centers, r1_titles):
        _draw_centered_multiline(draw, cx, y_r1_box - 58, [(title, f_sub)])
    for cx, title in zip(col_centers, r2_titles):
        _draw_centered_multiline(draw, cx, y_r2_title, [(title, f_sub)])

    canvas.save(ATTN_OUT_DIR / "phobert_vlsp_word_test_00627_L12_Hheads_0_2_4_6_8_11_word.png", dpi=(300, 300))


def main() -> None:
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ATTN_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/7 Vẽ Hình 1 (Sơ đồ BiLSTM-CharLSTM-CRF)...")
    build_fig1_bilstm_arch()
    print("2/7 Vẽ Hình 3 (BiLSTM-CharLSTM-CRF từ vs. âm tiết)...")
    build_fig3_bilstm_word_vs_syl()
    print("3/7 Vẽ Hình 4 (Hội tụ huấn luyện Nhánh 2)...")
    build_fig4_training_convergence()
    print("4/7 Vẽ Hình 5, 6, 7 (Ma trận đối chứng Nhánh 2)...")
    build_figs_5_6_7_granularity()
    print("5/7 Vẽ Hình 8 (Đường cong few-shot LLM)...")
    build_fig8_llm_sweep()
    print("6/7 Vẽ Hình 9 (Ma trận nhầm lẫn 5 mô hình)...")
    build_fig9_cross_confusion()
    print("7/7 Việt hóa 3 bản đồ chú ý (Hình 2, 10, 11)...")
    build_fig2_attention_compare()
    build_fig10_attn_layers()
    build_fig11_attn_heads()
    print("[OK] Đã tạo toàn bộ 11 biểu đồ tại:", FIG_OUT_DIR)


if __name__ == "__main__":
    main()
