"""
draw_bilstm_arch.py - Vẽ sơ đồ kiến trúc BiLSTM-CharLSTM-CRF tự cài đặt từ đầu (Nhánh 1, Tuần 5).

Đầu ra:
  - outputs/figures/bilstm_crf_architecture.png (300 DPI, chuẩn nhúng vào 03_method.tex)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGURES_DIR = Path("outputs/figures")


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

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    # Tiêu đề
    ax.text(
        5.25,
        6.50,
        "Kiến trúc BiLSTM-CharLSTM-CRF tự cài đặt từ đầu (Nhánh 1)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1a252f",
    )

    # 1. Đầu ra nhãn BIO (tầng trên cùng)
    tokens = ["Bệnh_nhân", "18", "tại", "Hà_Nội"]
    out_tags = ["O", "B-PATIENT_ID", "O", "B-LOCATION"]
    xs = [1.05, 3.25, 5.45, 7.65]
    bw = 1.80

    for x, tag in zip(xs, out_tags):
        fc = "#d5f5e3" if tag != "O" else "#ecf0f1"
        ec = "#1e8449" if tag != "O" else "#7f8c8d"
        draw_box(ax, x, 5.55, bw, 0.50, tag, facecolor=fc, edgecolor=ec, fontsize=9.0)

    # 2. Tầng Linear-chain CRF
    draw_box(
        ax,
        0.95,
        4.45,
        8.60,
        0.72,
        "Tầng Linear-chain CRF tự cài đặt (crf.py)\n"
        r"Ma trận chuyển tiếp $\mathbf{A} \in \mathbb{R}^{|\mathcal{Y}|\times|\mathcal{Y}|}$  |  Huấn luyện: Forward Log-Sum-Exp NLL  |  Suy luận: BIO-Constrained Viterbi",
        facecolor="#fdebd0",
        edgecolor="#ca6f1e",
        fontsize=8.6,
    )
    for x in xs:
        draw_arrow(ax, x + bw / 2, 5.23, x + bw / 2, 5.52)

    # 3. Tầng Linear Projection (Emissions)
    draw_box(
        ax,
        1.55,
        3.52,
        7.40,
        0.56,
        r"Dropout ($p = 0.5$)  →  Chiếu tuyến tính ($256 \to |\mathcal{Y}|$)  →  Điểm phát xạ $\mathbf{P} \in \mathbb{R}^{B \times T \times |\mathcal{Y}|}$",
        facecolor="#ebdef0",
        edgecolor="#7d3c98",
        fontsize=8.8,
    )
    draw_arrow(ax, 5.25, 4.14, 5.25, 4.42)

    # 4. Tầng BiLSTM mã hóa ngữ cảnh
    draw_box(
        ax,
        0.95,
        2.42,
        8.60,
        0.74,
        "Tầng mã hóa ngữ cảnh BiLSTM 2 chiều (model.py — pack_padded_sequence)\n"
        r"Forward LSTM (128d)  $\oplus$  Backward LSTM (128d)  →  Ngữ cảnh trái-phải $\mathbf{h}_t \in \mathbb{R}^{256}$",
        facecolor="#d6eaf8",
        edgecolor="#2471a3",
        fontsize=8.9,
    )
    draw_arrow(ax, 5.25, 3.22, 5.25, 3.49)

    # 5. Nhánh biểu diễn Từ + Nhánh biểu diễn Ký tự (song song)
    draw_box(
        ax,
        0.95,
        1.22,
        3.85,
        0.82,
        "Word Embedding (vocab.py)\n"
        "Học từ đầu, giữ hoa/thường\n"
        r"$\mathbf{e}_{\mathrm{word}} \in \mathbb{R}^{100}$  (padding_idx = 0)",
        facecolor="#e8f8f5",
        edgecolor="#148f77",
        fontsize=8.5,
    )
    draw_box(
        ax,
        5.70,
        1.22,
        3.85,
        0.82,
        "Char-BiLSTM / Char-CNN (char_encoder.py)\n"
        r"Char Emb (30d) → BiLSTM 2 chiều ($50\mathrm{d} \times 2$)" + "\n"
        r"$\mathbf{e}_{\mathrm{char}} \in \mathbb{R}^{100}$  (che mặt nạ <PAD>)",
        facecolor="#fef9e7",
        edgecolor="#b7950b",
        fontsize=8.5,
    )

    # Nút ghép nối [e_word ; e_char]
    draw_box(
        ax,
        4.88,
        1.43,
        0.74,
        0.42,
        "⊕\n200d",
        facecolor="#ffffff",
        edgecolor="#2c3e50",
        fontsize=8.2,
    )
    draw_arrow(ax, 4.80, 1.64, 4.88, 1.64)
    draw_arrow(ax, 5.70, 1.64, 5.62, 1.64)
    draw_arrow(ax, 5.25, 1.91, 5.25, 2.39)

    # 6. Chuỗi đầu vào (tầng dưới cùng)
    for x, tok in zip(xs, tokens):
        draw_box(ax, x, 0.28, bw, 0.50, tok, facecolor="#f4f6f7", edgecolor="#566573", fontsize=9.2)

    # Mũi tên từ câu đầu vào lên 2 nhánh biểu diễn
    draw_arrow(ax, 2.85, 0.84, 2.85, 1.19)
    draw_arrow(ax, 7.65, 0.84, 7.65, 1.19)

    ax.text(
        5.25,
        0.06,
        "Đầu vào: Chuỗi token tiếng Việt (Word-level hoặc Syllable-level) kèm độ dài thực và mặt nạ đệm (dataset.py)",
        ha="center",
        va="center",
        fontsize=8.3,
        style="italic",
        color="#566573",
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "bilstm_crf_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Đã xuất sơ đồ kiến trúc tại: {out_path}")


if __name__ == "__main__":
    main()
