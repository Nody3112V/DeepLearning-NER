#!/usr/bin/env bash
# ==============================================================================
# reproduce_tv2_pretrained.sh
# Kịch bản tái tạo toàn bộ thực nghiệm, đánh giá, bảng biểu và bản đồ chú ý
# của Thành viên 2 (Nhánh Pretrained PLM: PhoBERT-base-v2 & XLM-RoBERTa-base).
#
# Yêu cầu môi trường:
#   - Python >= 3.10 (đã kiểm thử trên Python 3.11 / 3.13, Windows 11 / Linux)
#   - PyTorch >= 2.1 có CUDA (thực nghiệm gốc chạy trên NVIDIA RTX 4060 Laptop 8GB)
#   - Cài đặt phụ thuộc: pip install -r requirements.txt
#   - Mô hình tiền huấn luyện (tải tự động qua HuggingFace Hub hoặc dùng cache cục bộ):
#       * vinai/phobert-base-v2
#       * xlm-roberta-base
#
# Cách sử dụng:
#   bash scripts/reproduce_tv2_pretrained.sh --mode eval    # Mặc định: kiểm định & tái tạo bảng/hình từ checkpoint sẵn có
#   bash scripts/reproduce_tv2_pretrained.sh --mode train   # Huấn luyện lại toàn bộ 12 thí nghiệm TV2 từ cấu hình YAML
#   bash scripts/reproduce_tv2_pretrained.sh --mode all     # Tiền xử lý + Huấn luyện + Đánh giá + Phân tích + Kiểm thử
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

MODE="eval"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "[ERROR] Thiếu giá trị sau --mode (hỗ trợ: --mode eval|train|all)" >&2
        exit 1
      fi
      MODE="$2"
      shift 2
      ;;
    *)
      echo "[ERROR] Tham số không hợp lệ: $1 (hỗ trợ: --mode eval|train|all)" >&2
      exit 1
      ;;
  esac
done

case "${MODE}" in
  eval|train|all) ;;
  *)
    echo "[ERROR] Giá trị --mode không hợp lệ: '${MODE}' (hỗ trợ: eval | train | all)" >&2
    exit 1
    ;;
esac

export PYTHONPATH="."
export PYTHONUTF8="1"
export TF_ENABLE_ONEDNN_OPTS="0"

PYTHON="${PYTHON:-${PYTHON_BIN:-python}}"

# Danh sách đầy đủ 12 cấu hình YAML đã thực thi thực tế của TV2
TV2_CONFIGS=(
  "configs/experiments/exp01_phobert_baseline.yaml"
  "configs/experiments/exp02_xlmr_baseline.yaml"
  "configs/experiments/exp03_phobert_freeze_backbone.yaml"
  "configs/experiments/exp05_phobert_freeze_embeddings.yaml"
  "configs/experiments/exp08_phobert_sched_cosine.yaml"
  "configs/experiments/exp10_phobert_pooling_concat4.yaml"
  "configs/experiments/exp13_phobert_vlsp_syllable.yaml"
  "configs/experiments/exp14_xlmr_vlsp_word.yaml"
  "configs/experiments/exp15_phobert_phoner_word.yaml"
  "configs/experiments/exp16_phobert_phoner_syllable.yaml"
  "configs/experiments/exp17_xlmr_phoner_syllable.yaml"
  "configs/experiments/exp18_xlmr_phoner_word.yaml"
)

echo "=============================================================================="
echo "[TV2 Reproducibility] Mode: ${MODE} | Python: $("${PYTHON}" --version 2>&1)"
echo "=============================================================================="

# ------------------------------------------------------------------------------
# BƯỚC 1: Chuẩn hóa dữ liệu VLSP 2016 & PhoNER_COVID19 (Word & Syllable JSONL)
# ------------------------------------------------------------------------------
if [[ "${MODE}" == "all" ]]; then
  echo "[1/6] Tiền xử lý dữ liệu VLSP 2016 & PhoNER_COVID19 (word & syllable JSONL)..."
  "${PYTHON}" -m src.data_prep.process_vlsp
  "${PYTHON}" -m src.data_prep.process_phoner
fi

# ------------------------------------------------------------------------------
# BƯỚC 2: Huấn luyện lại 12 cấu hình thực nghiệm (seed=42, batch_size=32)
#   - VLSP 2016: 4 epochs, patience=2 (exp01, exp02, exp03, exp05, exp08, exp10, exp13, exp14)
#   - PhoNER_COVID19: 6 epochs, patience=3 (exp15, exp16, exp17, exp18)
# ------------------------------------------------------------------------------
if [[ "${MODE}" == "train" || "${MODE}" == "all" ]]; then
  echo "[2/6] Huấn luyện toàn bộ 12 cấu hình thí nghiệm Pretrained PLM..."
  for cfg in "${TV2_CONFIGS[@]}"; do
    echo "  -> Đang chạy cấu hình: ${cfg}"
    "${PYTHON}" -m src.models.pretrained.train --config "${cfg}"
  done
fi

# ------------------------------------------------------------------------------
# BƯỚC 3: Đánh giá chính thức trên tập test bằng giao thức chung (metrics.py)
#   Checkpoint yêu cầu (đỉnh VLSP 2016):
#     outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt
#   Đầu ra kỳ vọng:
#     outputs/predictions/pretrained_test.jsonl
#     outputs/tables/official_pretrained_test_metrics.json
# ------------------------------------------------------------------------------
echo "[3/6] Chạy đánh giá chính thức nhánh Pretrained PLM (VLSP 2016 best: exp10)..."
if [[ -f "outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt" ]]; then
  "${PYTHON}" -m src.models.pretrained.evaluate \
    --checkpoint outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt \
    --gold data/processed/vlsp/word/test.jsonl \
    --output_pred outputs/predictions/pretrained_test.jsonl \
    --dataset vlsp
else
  echo "  [WARN] Không thấy checkpoint exp10; chạy kiểm định trực tiếp trên tệp dự đoán sẵn có."
  "${PYTHON}" -m src.common.metrics \
    --gold data/processed/vlsp/word/test.jsonl \
    --pred outputs/predictions/pretrained_test.jsonl
fi

# ------------------------------------------------------------------------------
# BƯỚC 4: Tái tạo bảng so sánh 2x2 Word vs Syllable, Paired Bootstrap và 4 biểu đồ 300 DPI
#   Đầu ra kỳ vọng:
#     outputs/tables/granularity_comparison_summary.json
#     outputs/tables/granularity_comparison_{vlsp,phoner}.tex
#     outputs/figures/granularity_{f1_comparison,runtime_memory,sequence_length}.png
#     outputs/figures/cross_model_per_entity_phoner.png
# ------------------------------------------------------------------------------
echo "[4/6] Chạy phân tích so sánh Word vs Syllable & Paired Bootstrap (1.000 lần lặp)..."
"${PYTHON}" scripts/analyze_word_vs_syllable.py

# ------------------------------------------------------------------------------
# BƯỚC 5: Tái tạo 9 bản đồ chú ý (Attention Maps 300 DPI) và thống kê định lượng
#   Checkpoint yêu cầu:
#     outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt
#     outputs/checkpoints/pretrained/exp02_xlmr_baseline/best_model.pt
#     outputs/checkpoints/pretrained/exp15_phobert_phoner_word/best_model.pt
#     outputs/checkpoints/pretrained/exp17_xlmr_phoner_syllable/best_model.pt
#   Đầu ra kỳ vọng:
#     outputs/figures/attention/*.png (9 hình)
#     outputs/tables/attention_analysis_summary.json
# ------------------------------------------------------------------------------
echo "[5/6] Sinh bản đồ chú ý Attention Maps (300 DPI)..."
if [[ -f "outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt" && \
      -f "outputs/checkpoints/pretrained/exp02_xlmr_baseline/best_model.pt" && \
      -f "outputs/checkpoints/pretrained/exp15_phobert_phoner_word/best_model.pt" && \
      -f "outputs/checkpoints/pretrained/exp17_xlmr_phoner_syllable/best_model.pt" ]]; then
  "${PYTHON}" scripts/generate_attention_maps.py
else
  echo "  [WARN] Thiếu một hoặc nhiều checkpoint Attention; bỏ qua bước sinh lại hình."
fi

# ------------------------------------------------------------------------------
# BƯỚC 6: Kiểm thử đơn vị và kiểm định tính trung thực báo cáo LaTeX TV2
# ------------------------------------------------------------------------------
echo "[6/6] Chạy kiểm thử đơn vị Nhánh 2 (7 bộ pytest) và xác minh báo cáo LaTeX..."
"${PYTHON}" -m pytest \
  tests/tests_pretrained_plm.py \
  tests/tests_model.py \
  tests/tests_subword_align.py \
  tests/tests_trainer.py \
  tests/tests_evaluate.py \
  tests/tests_predictor.py \
  tests/tests_attention_viz.py -v
"${PYTHON}" scripts/verify_latex_tv2.py

echo "=============================================================================="
echo "[HOÀN TẤT] Quy trình tái tạo TV2 kết thúc thành công."
echo "Biên dịch báo cáo ACL (trên Overleaf hoặc máy cài TeX Live với XeLaTeX):"
echo "  cd report/acl_latex && xelatex full_report.tex && bibtex full_report && xelatex full_report.tex && xelatex full_report.tex"
echo "=============================================================================="
