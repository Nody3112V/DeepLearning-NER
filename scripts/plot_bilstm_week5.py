"""
plot_bilstm_week5.py - Vẽ biểu đồ so sánh hiệu năng mức từ (Word) vs. mức âm tiết (Syllable)
cho nhánh BiLSTM-CharLSTM-CRF (Thành viên 1, Tuần 5).

Đầu ra:
  - outputs/figures/bilstm_word_vs_syllable_f1.png (300 DPI, chuẩn đưa vào báo cáo ACL)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

FILES = {
    "phoner_word": TABLES_DIR / "ablation_bilstm_char_lstm_crf_test_metrics.json",
    "phoner_syl": TABLES_DIR / "w5_bilstm_char_lstm_crf_phoner_syllable_test_metrics.json",
    "vlsp_word": TABLES_DIR / "w5_bilstm_char_lstm_crf_vlsp_word_test_metrics.json",
    "vlsp_syl": TABLES_DIR / "w5_bilstm_char_lstm_crf_vlsp_syllable_test_metrics.json",
}


def load_metrics(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp kết quả: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = {k: load_metrics(v) for k, v in FILES.items()}

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.45]}
    )

    color_word = "#1f77b4"
    color_syl = "#ff7f0e"

    # --- Panel 1: Tổng quan Micro-F1 & Macro-F1 (Word vs. Syllable) trên 2 tập dữ liệu ---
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
    b1 = ax1.bar(x1 - w1 / 2, word_vals, w1, label="Mức từ (Word)", color=color_word, edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x1 + w1 / 2, syl_vals, w1, label="Mức âm tiết (Syllable)", color=color_syl, edgecolor="black", linewidth=0.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_p1)
    ax1.set_ylim(80, 98.2)
    ax1.set_ylabel("Entity-level F1 (%)")
    ax1.set_title("(a) Tổng quan Word vs. Syllable (BiLSTM-CharLSTM-CRF)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # --- Panel 2: F1 theo từng loại thực thể (PhoNER 10 lớp + VLSP 4 lớp) ---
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
    gap = 1.5  # Tạo khoảng trống sạch giữa nhóm PhoNER và nhóm VLSP
    y2 = np.concatenate([
        np.arange(n_phoner, dtype=float),
        np.arange(n_phoner, len(ent_labels), dtype=float) + gap,
    ])
    h2 = 0.38
    ax2.barh(y2 - h2 / 2, ent_word, h2, label="Mức từ (Word)", color=color_word, edgecolor="black", linewidth=0.4)
    ax2.barh(y2 + h2 / 2, ent_syl, h2, label="Mức âm tiết (Syllable)", color=color_syl, edgecolor="black", linewidth=0.4)

    # Đường phân tách và nhãn nhóm nằm gọn trong khoảng trống giữa 2 bộ dữ liệu
    sep_y = n_phoner - 0.5 + gap / 2
    ax2.axhline(sep_y, color="#555555", linestyle=":", linewidth=1.2)
    ax2.text(56, sep_y - 0.14, "PhoNER_COVID19", fontsize=8.2, color="#444444", style="italic", va="bottom")
    ax2.text(56, sep_y + 0.14, "VLSP 2016", fontsize=8.2, color="#444444", style="italic", va="top")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ent_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(55, 102)
    ax2.set_xlabel("Entity-level F1 (%)")
    ax2.set_title("(b) So sánh chi tiết theo từng loại thực thể")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "bilstm_word_vs_syllable_f1.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã xuất biểu đồ so sánh tại: {out_path}")


if __name__ == "__main__":
    main()
