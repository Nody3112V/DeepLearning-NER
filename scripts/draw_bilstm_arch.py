"""
draw_bilstm_arch.py - Vẽ sơ đồ kiến trúc BiLSTM-CharLSTM-CRF tự cài đặt từ đầu (Nhánh 1, Tuần 5).

Đầu ra:
  - outputs/figures/bilstm_crf_architecture.png (300 DPI)
  - outputs/figures/bilstm_crf_architecture.pdf (nhúng vào report/acl_latex/full_report.tex)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#2c3e50",
    fontsize: float = 9.2,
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


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#34495e") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.4, color=color),
        zorder=2,
    )


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # 1. Đầu ra nhãn BIO (tầng trên cùng)
    tokens = ["Bệnh_nhân", "18", "tại", "Hà_Nội"]
    out_tags = ["O", "B-PATIENT_ID", "O", "B-LOCATION"]
    xs = [1.05, 3.25, 5.45, 7.65]
    bw = 1.80

    for x, tag in zip(xs, out_tags):
        fc = "#d5f5e3" if tag != "O" else "#ecf0f1"
        ec = "#1e8449" if tag != "O" else "#7f8c8d"
        draw_box(ax, x, 5.65, bw, 0.48, tag, facecolor=fc, edgecolor=ec, fontsize=9.0)

    # 2. Tầng Linear-chain CRF
    draw_box(
        ax,
        0.95,
        4.60,
        8.60,
        0.70,
        "Tầng Linear-chain CRF tự cài đặt (crf.py)\n"
        r"Ma trận chuyển tiếp $\mathbf{A} \in \mathbb{R}^{|\mathcal{Y}|\times|\mathcal{Y}|}$  |  Huấn luyện: Forward Log-Sum-Exp NLL  |  Suy luận: BIO-Constrained Viterbi",
        facecolor="#fdebd0",
        edgecolor="#ca6f1e",
        fontsize=8.6,
    )
    for x in xs:
        draw_arrow(ax, x + bw / 2, 5.36, x + bw / 2, 5.62)

    # 3. Tầng Linear Projection (Emissions)
    draw_box(
        ax,
        1.55,
        3.72,
        7.40,
        0.54,
        r"Output Dropout ($p = 0.5$)  →  Chiếu tuyến tính ($256 \to |\mathcal{Y}|$)  →  Điểm phát xạ $\mathbf{P} \in \mathbb{R}^{B \times T \times |\mathcal{Y}|}$",
        facecolor="#ebdef0",
        edgecolor="#7d3c98",
        fontsize=8.7,
    )
    draw_arrow(ax, 5.25, 4.32, 5.25, 4.57)

    # 4. Tầng BiLSTM mã hóa ngữ cảnh
    draw_box(
        ax,
        0.95,
        2.68,
        8.60,
        0.72,
        "Tầng mã hóa ngữ cảnh BiLSTM 2 chiều (model.py — pack_padded_sequence)\n"
        "Ghép nối [Forward LSTM (128d) ; Backward LSTM (128d)]  →  Ngữ cảnh trái-phải "
        + r"$\mathbf{h}_t \in \mathbb{R}^{256}$",
        facecolor="#d6eaf8",
        edgecolor="#2471a3",
        fontsize=8.9,
    )
    draw_arrow(ax, 5.25, 3.46, 5.25, 3.69)

    # 5. Nút ghép nối + Input Dropout (khớp model.py: self.input_dropout)
    draw_box(
        ax,
        2.95,
        2.06,
        4.60,
        0.34,
        r"Ghép nối $[\mathbf{e}_{\mathrm{word}} ; \mathbf{e}_{\mathrm{char}}] \in \mathbb{R}^{200}$  →  Input Dropout ($p = 0.5$)",
        facecolor="#ffffff",
        edgecolor="#2c3e50",
        fontsize=8.2,
    )
    draw_arrow(ax, 5.25, 2.46, 5.25, 2.65)

    # 6. Nhánh biểu diễn Từ + Nhánh biểu diễn Ký tự (song song)
    draw_box(
        ax,
        0.95,
        0.96,
        4.05,
        0.80,
        "Word Embedding (vocab.py)\n"
        "Học từ đầu, giữ hoa/thường\n"
        r"$\mathbf{e}_{\mathrm{word}} \in \mathbb{R}^{100}$  (padding_idx = 0)",
        facecolor="#e8f8f5",
        edgecolor="#148f77",
        fontsize=8.5,
    )
    draw_box(
        ax,
        5.50,
        0.96,
        4.05,
        0.80,
        "Char-BiLSTM / Char-CNN (char_encoder.py)\n"
        r"Char Emb (30d) → BiLSTM 2 chiều ($50\mathrm{d} \times 2$)" + "\n"
        r"$\mathbf{e}_{\mathrm{char}} \in \mathbb{R}^{100}$  (che mặt nạ <PAD>)",
        facecolor="#fef9e7",
        edgecolor="#b7950b",
        fontsize=8.5,
    )

    draw_arrow(ax, 3.30, 1.82, 4.10, 2.03)
    draw_arrow(ax, 7.20, 1.82, 6.40, 2.03)

    # 7. Chuỗi đầu vào (tầng dưới cùng)
    for x, tok in zip(xs, tokens):
        draw_box(ax, x, 0.16, bw, 0.48, tok, facecolor="#f4f6f7", edgecolor="#566573", fontsize=9.2)

    # Mũi tên từ câu đầu vào lên 2 nhánh biểu diễn
    draw_arrow(ax, 2.85, 0.70, 2.85, 0.93)
    draw_arrow(ax, 7.65, 0.70, 7.65, 0.93)

    plt.tight_layout()
    out_png = FIGURES_DIR / "bilstm_crf_architecture.png"
    out_pdf = FIGURES_DIR / "bilstm_crf_architecture.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Đã xuất sơ đồ kiến trúc tại:\n  - {out_png}\n  - {out_pdf}")


if __name__ == "__main__":
    main()
