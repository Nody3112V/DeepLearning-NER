"""
Generate 3 publication-quality 300-DPI charts (Beamer default palette on pure white)
for the 3-member group HTML presentation:
  1. outputs/figures/group_slides/fig_dataset_overview.png
  2. outputs/figures/group_slides/fig_bilstm_ablation.png
  3. outputs/figures/group_slides/fig_all_branches_summary.png

All values are strictly grounded in the project's official evaluation tables and JSON logs.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures" / "group_slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Authentic Beamer default color palette
BLUE = "#262686"
BLUE_LIGHT = "#6A6AB8"
GREEN = "#006000"
GREEN_LIGHT = "#4D9A4D"
RED = "#B30000"
RED_LIGHT = "#D96666"
GRAY = "#555555"
GRID = "#E2E4EC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})


def make_dataset_overview():
    """Visual comparison of VLSP 2016 vs PhoNER_COVID19 splits & label density."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"width_ratios": [1.15, 1.05, 1.0]})

    # Panel (a): Sentence splits (Train / Dev / Test)
    ax = axes[0]
    splits = ["Train", "Dev", "Test"]
    vlsp_s = [13486, 1500, 1872]
    phoner_s = [5027, 2000, 3000]
    x = np.arange(len(splits))
    w = 0.36
    b1 = ax.bar(x - w / 2, vlsp_s, w, label="VLSP 2016 (4 lớp)", color=BLUE)
    b2 = ax.bar(x + w / 2, phoner_s, w, label="PhoNER_COVID19 (10 lớp)", color=GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Số lượng câu", fontsize=10.5)
    ax.set_title("(a) Quy mô các tập dữ liệu (số câu)", fontsize=11, fontweight="bold", color=BLUE, pad=10)
    ax.set_ylim(0, 15800)
    ax.grid(axis="y", linestyle="--", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 260, f"{h:,}".replace(",", "."),
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111111")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    # Panel (b): Entity count & average entities/sentence on Test set
    ax = axes[1]
    ds = ["VLSP 2016\n(1.872 câu Test)", "PhoNER_COVID19\n(3.000 câu Test)"]
    ents = [1804, 11735]
    colors = [BLUE, GREEN]
    bars = ax.bar(ds, ents, width=0.48, color=colors)
    ax.set_ylabel("Tổng số thực thể (tập Test)", fontsize=10.5)
    ax.set_title("(b) Số lượng & mật độ thực thể Test", fontsize=11, fontweight="bold", color=BLUE, pad=10)
    ax.set_xlim(-0.62, 1.58)
    ax.set_ylim(0, 14200)
    ax.grid(axis="y", linestyle="--", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    densities = ["1.804 thực thể\n(~0,96 thực thể/câu)", "11.735 thực thể\n(~3,91 thực thể/câu)"]
    for bar, txt in zip(bars, densities):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 300, txt,
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#111111")

    # Panel (c): Token imbalance (O vs Entity tokens on Test set)
    ax = axes[2]
    o_pct = [93.33, 74.17]
    ent_pct = [6.67, 25.83]
    y = np.arange(2)
    ax.barh(y, o_pct, height=0.48, color="#C8CCE0", label="Nhãn O (ngoài thực thể)")
    ax.barh(y, ent_pct, left=o_pct, height=0.48, color=RED, label="Token thuộc thực thể (B/I)")
    ax.set_yticks(y)
    ax.set_yticklabels(["VLSP 2016", "PhoNER_COVID19"], fontsize=10, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỷ lệ token trên tập Test (%)", fontsize=10)
    ax.set_title("(c) Độ mất cân bằng nhãn O", fontsize=11, fontweight="bold", color=BLUE, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, (o, e) in enumerate(zip(o_pct, ent_pct)):
        ax.text(o / 2, i, f"O: {o:.2f}%".replace(".", ","), ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="#111111")
        ax.text(o + e / 2 if e > 14 else 99, i + (0 if e > 14 else 0.34),
                f"{e:.2f}%".replace(".", ",") if e > 14 else f"B/I: {e:.2f}%".replace(".", ","),
                ha="center" if e > 14 else "right", va="center",
                fontsize=8.8, fontweight="bold", color="#FFFFFF" if e > 14 else RED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=1)

    plt.tight_layout()
    out = OUT_DIR / "fig_dataset_overview.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def make_bilstm_ablation():
    """Horizontal grouped bar chart for Branch 1 BiLSTM ablation study on PhoNER_COVID19 (Word)."""
    configs = [
        "BiLSTM thuần\n(Softmax, không Char, không CRF)",
        "BiLSTM + CRF\n(không CharEncoder)",
        "BiLSTM + Char-CNN (50d)\n(không CRF)",
        "BiLSTM + Char-LSTM (100d)\n(không CRF)",
        "BiLSTM + Char-CNN (100d) + CRF",
        "BiLSTM + Char-CNN (50d) + CRF",
        "BiLSTM + Char-LSTM (100d) + CRF\n(Cấu hình tối ưu)",
    ]
    micro = [88.13, 90.59, 90.68, 91.01, 92.63, 92.79, 93.07]
    macro = [83.00, 85.23, 86.30, 87.29, 88.81, 88.92, 89.70]
    deltas = ["Mốc gốc", "+2,46", "+2,55", "+2,88", "+4,50", "+4,66", "+4,94 (tốt nhất)"]

    y = np.arange(len(configs))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 4.6))

    colors_micro = [BLUE_LIGHT] * 6 + [GREEN]
    colors_macro = ["#B5B9DB"] * 6 + [GREEN_LIGHT]

    b1 = ax.barh(y + h / 2, micro, h, color=colors_micro, label="Micro-F1 (%)")
    b2 = ax.barh(y - h / 2, macro, h, color=colors_macro, label="Macro-F1 (%)")

    ax.set_yticks(y)
    ax.set_yticklabels(configs, fontsize=9.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(GREEN)

    ax.set_xlim(78, 98.2)
    ax.set_xlabel("Điểm F1 trên tập kiểm thử PhoNER_COVID19 mức từ (%)", fontsize=10.5)
    ax.set_title("Thí nghiệm cắt bỏ từng thành phần của Nhánh 1 (PhoNER_COVID19, Word, seed=42)",
                 fontsize=11.5, fontweight="bold", color=BLUE, pad=26)
    ax.grid(axis="x", linestyle="--", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (m, ma, d) in enumerate(zip(micro, macro, deltas)):
        fw = "bold" if i == len(micro) - 1 else "normal"
        col = GREEN if i == len(micro) - 1 else "#111111"
        ax.text(m + 0.18, y[i] + h / 2, f"{m:.2f}%  ({d})".replace(".", ","),
                va="center", ha="left", fontsize=9, fontweight=fw, color=col)
        ax.text(ma + 0.18, y[i] - h / 2, f"{ma:.2f}%".replace(".", ","),
                va="center", ha="left", fontsize=8.5, color=GRAY)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=BLUE_LIGHT, label="Micro-F1 (cấu hình đối chứng)"),
        Patch(facecolor="#B5B9DB", label="Macro-F1 (cấu hình đối chứng)"),
        Patch(facecolor=GREEN, label="Cấu hình tối ưu (BiLSTM + Char-LSTM + CRF)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower center",
              bbox_to_anchor=(0.48, 1.00), ncol=3)

    plt.tight_layout()
    out = OUT_DIR / "fig_bilstm_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def make_all_branches_summary():
    """Visual comparison of all 3 branches across PhoNER subset100, PhoNER full 3000, and VLSP 1872."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.15), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel (a): PhoNER subset 100 sents (all 3 branches)
    ax = axes[0]
    models_a = ["LLM\n0 mẫu", "LLM\n10 mẫu\nBM25", "BiLSTM-\nCRF", "XLM-R\n(Word)", "PhoBERT\n(Word)"]
    scores_a = [87.50, 92.73, 94.81, 95.59, 96.55]
    cols_a = [RED_LIGHT, RED, BLUE_LIGHT, BLUE, GREEN]
    bars = ax.bar(models_a, scores_a, width=0.56, color=cols_a)
    ax.set_ylim(82, 99.5)
    ax.set_ylabel("Micro-F1 (%)", fontsize=10)
    ax.set_title("(a) PhoNER — Tập con 100 câu (3 nhánh)", fontsize=10.5, fontweight="bold", color=BLUE, pad=9)
    ax.grid(axis="y", linestyle="--", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.8)
    for bar, sc in zip(bars, scores_a):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.35, f"{sc:.2f}%".replace(".", ","),
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111111")

    # Panel (b): PhoNER full 3,000 sents (best granularity per supervised model)
    ax = axes[1]
    models_b = ["BiLSTM-CRF\n(Word)", "PhoBERT\n(Word)", "XLM-R\n(Syllable)"]
    micro_b = [93.07, 93.81, 94.11]
    macro_b = [89.70, 89.05, 91.45]
    x = np.arange(len(models_b))
    w = 0.35
    b1 = ax.bar(x - w / 2, micro_b, w, color=[BLUE_LIGHT, BLUE, GREEN], label="Micro-F1")
    b2 = ax.bar(x + w / 2, macro_b, w, color=["#C8CCE0", "#9999CC", GREEN_LIGHT], label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(models_b, fontsize=9)
    ax.set_ylim(84, 97.5)
    ax.set_title("(b) PhoNER — Toàn tập 3.000 câu", fontsize=10.5, fontweight="bold", color=BLUE, pad=9)
    ax.grid(axis="y", linestyle="--", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, sc in zip(b1, micro_b):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.25, f"{sc:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111111")
    for bar, sc in zip(b2, macro_b):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.25, f"{sc:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=8.2, color=GRAY)
    ax.legend(frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    # Panel (c): VLSP 2016 full 1,872 sents
    ax = axes[2]
    models_c = ["BiLSTM-CRF\n(Word)", "XLM-R\n(Syllable)", "PhoBERT\nconcat_4"]
    micro_c = [91.82, 93.47, 94.74]
    macro_c = [87.54, 89.25, 91.14]
    x = np.arange(len(models_c))
    b1 = ax.bar(x - w / 2, micro_c, w, color=[BLUE_LIGHT, BLUE, GREEN], label="Micro-F1")
    b2 = ax.bar(x + w / 2, macro_c, w, color=["#C8CCE0", "#9999CC", GREEN_LIGHT], label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(models_c, fontsize=9)
    ax.set_ylim(84, 97.5)
    ax.set_title("(c) VLSP 2016 — Toàn tập 1.872 câu", fontsize=10.5, fontweight="bold", color=BLUE, pad=9)
    ax.grid(axis="y", linestyle="--", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, sc in zip(b1, micro_c):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.25, f"{sc:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111111")
    for bar, sc in zip(b2, macro_c):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.25, f"{sc:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=8.2, color=GRAY)
    ax.legend(frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    plt.tight_layout()
    out = OUT_DIR / "fig_all_branches_summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def make_models_tradeoff():
    """2-panel Beamer-palette visual comparing 3 model families: VRAM vs Accuracy (Slide 8)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 3.85), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Peak VRAM (GB)
    models = ["BiLSTM-CRF\n(Nhánh 1)", "PhoBERT\n(Nhánh 2)", "XLM-R\n(Nhánh 2)", "Gemini API\n(Nhánh 3)"]
    vram = [0.17, 5.77, 10.13, 0.0]
    cols = [BLUE_LIGHT, BLUE, RED, GREEN]
    bars = ax1.bar(models, vram, width=0.52, color=cols)
    ax1.axhline(8.0, color=RED, linestyle=":", linewidth=1.3)
    ax1.text(0.05, 8.25, "Ngưỡng 8 GB (RTX 4060)", fontsize=8.5, color=RED, fontweight="bold")
    ax1.set_ylim(0, 12.2)
    ax1.set_ylabel("Đỉnh bộ nhớ GPU (GB VRAM)", fontsize=10)
    ax1.set_title("(a) Yêu cầu phần cứng GPU khi huấn luyện", fontsize=11, fontweight="bold", color=BLUE, pad=9)
    ax1.grid(axis="y", linestyle="--", color=GRID)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=9)
    labels_v = ["0,17 GB\n(rất nhẹ)", "5,77 GB\n(gọn 8 GB)", "10,13 GB\n(nặng VRAM)", "0 GB cục bộ\n(gọi API)"]
    for bar, v, txt in zip(bars, vram, labels_v):
        ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 0.1) + 0.25, txt,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111111")

    # Panel (b): PhoNER Micro-F1 & Macro-F1
    models_b = ["BiLSTM-CRF\n(3.000 câu)", "PhoBERT W\n(3.000 câu)", "XLM-R Syl\n(3.000 câu)", "Gemini 10-BM25\n(100 câu*)"]
    micro_b = [93.07, 93.81, 94.11, 92.73]
    macro_b = [89.70, 89.05, 91.45, 90.45]
    x = np.arange(len(models_b))
    w = 0.35
    b1 = ax2.bar(x - w / 2, micro_b, w, color=BLUE, label="Micro-F1 (%)")
    b2 = ax2.bar(x + w / 2, macro_b, w, color=GREEN_LIGHT, label="Macro-F1 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_b, fontsize=9)
    ax2.set_ylim(84, 98.2)
    ax2.set_ylabel("Điểm F1 trên PhoNER_COVID19 (%)", fontsize=10)
    ax2.set_title("(b) Đánh đổi độ chính xác giữa 3 nhóm mô hình", fontsize=11, fontweight="bold", color=BLUE, pad=9)
    ax2.grid(axis="y", linestyle="--", color=GRID)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, sc in zip(b1, micro_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, sc + 0.22, f"{sc:.2f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111111")
    for bar, sc in zip(b2, macro_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, sc + 0.22, f"{sc:.2f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.2, color=GRAY)
    ax2.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2)

    plt.tight_layout()
    out = OUT_DIR / "fig_models_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def make_lessons_impact():
    """Horizontal impact chart quantifying key empirical lessons learned (Slide 28)."""
    labels = [
        "1. Thêm Char-LSTM + CRF\n(BiLSTM trên PhoNER)",
        "2. Truy hồi BM25 thay ngẫu nhiên\n(Gemini k=10 trên 100 câu)",
        "3. Ghép 4 tầng cuối concat_4\n(lớp hiếm MISC trên VLSP)",
        "4. Tách từ đúng chuẩn cho PhoBERT\n(Word vs Syllable trên VLSP)",
        "5. Chọn XLM-R âm tiết cho lớp hiếm\n(Macro-F1 PhoNER vs PhoBERT)",
    ]
    gains = [4.94, 3.75, 4.05, 1.55, 2.40]
    cols = [BLUE, RED, GREEN, BLUE_LIGHT, GREEN_LIGHT]
    y = np.arange(len(labels))[::-1]

    fig, ax = plt.subplots(figsize=(11.8, 3.6))
    bars = ax.barh(y, gains, height=0.56, color=cols)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0, 7.1)
    ax.set_xlabel("Mức cải thiện thực nghiệm đo được (+ điểm F1 %)", fontsize=10)
    ax.set_title("Định lượng mức tăng F1 từ các quyết định thiết kế then chốt trong dự án",
                 fontsize=11.5, fontweight="bold", color=BLUE, pad=10)
    ax.grid(axis="x", linestyle="--", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    notes = [
        "+4,94% Micro-F1 (88,13 → 93,07%)",
        "+3,75% Micro-F1 (88,98 → 92,73%)",
        "+4,05% lớp MISC (86,57 → 90,62%)",
        "+1,55% Micro-F1 (92,66 → 94,21%, p<0,001)",
        "+2,40% Macro-F1 (89,05 → 91,45%)",
    ]
    for bar, txt in zip(bars, notes):
        w = bar.get_width()
        ax.text(w + 0.1, bar.get_y() + bar.get_height() / 2, txt,
                va="center", ha="left", fontsize=9, fontweight="bold", color="#111111")

    plt.tight_layout()
    out = OUT_DIR / "fig_lessons_impact.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    make_dataset_overview()
    make_bilstm_ablation()
    make_all_branches_summary()
    make_models_tradeoff()
    make_lessons_impact()
