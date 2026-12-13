#!/usr/bin/env bash
set -euo pipefail

# Đảm bảo thực thi từ thư mục gốc dự án
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-${PYTHON_BIN:-python}}"
CONFIG="configs/bilstm_crf.yaml"
SEED=42

echo "======================================================================"
echo "  [TUẦN 4 - TV1] THÍ NGHIỆM CẮT BỎ (ABLATION) & TINH CHỈNH SIÊU THAM SỐ"
echo "  Tập dữ liệu: PhoNER_COVID19 (word-level) | Seed cố định: $SEED"
echo "======================================================================"

echo ""
echo ">>> [1/2] CHẠY 7 CẤU HÌNH THÍ NGHIỆM CẮT BỎ (ABLATION STUDY)"

# 1. BiLSTM thuần (bỏ CharEncoder, bỏ CRF)
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_only \
  --no-char --no-crf --seed "$SEED"

# 2. BiLSTM + Char-CNN (bỏ CRF)
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_char_cnn \
  --char-type cnn --no-crf --seed "$SEED"

# 2b. BiLSTM + Char-LSTM (bỏ CRF)
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_char_lstm \
  --char-type lstm --no-crf --seed "$SEED"

# 3. BiLSTM + CRF (bỏ CharEncoder)
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_crf_no_char \
  --no-char --seed "$SEED"

# 4. BiLSTM + Char-CNN (50 filters) + CRF
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_char_cnn_crf \
  --char-type cnn --char-hidden-dim 50 --seed "$SEED"

# 4b. BiLSTM + Char-CNN (100 filters, khớp d_c=100 với Char-LSTM) + CRF
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_char_cnn100_crf \
  --char-type cnn --char-hidden-dim 100 --seed "$SEED"

# 5. BiLSTM + Char-LSTM + CRF (đầy đủ - kiến trúc tối ưu trên tập Dev)
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name ablation_bilstm_char_lstm_crf \
  --char-type lstm --seed "$SEED"

echo ""
echo ">>> [2/2] TÌM KIẾM SIÊU THAM SỐ CÓ KIỂM SOÁT (ONE-FACTOR-AT-A-TIME)"

# Nhóm A: Tốc độ học (learning rate)
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name tune_lstm_crf_lr5e4 \
  --char-type lstm --lr 0.0005 --seed "$SEED"

PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name tune_lstm_crf_lr2e3 \
  --char-type lstm --lr 0.002 --seed "$SEED"

# Nhóm B: Tỷ lệ Dropout
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name tune_lstm_crf_drop03 \
  --char-type lstm --dropout 0.3 --seed "$SEED"

PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name tune_lstm_crf_drop06 \
  --char-type lstm --dropout 0.6 --seed "$SEED"

# Nhóm C: Kích thước chiều ẩn BiLSTM
PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name tune_lstm_crf_hid128 \
  --char-type lstm --hidden-dim 128 --seed "$SEED"

PYTHONUTF8=1 "$PYTHON" -m src.models.bilstm_crf.train \
  --config "$CONFIG" \
  --exp-name tune_lstm_crf_hid512 \
  --char-type lstm --hidden-dim 512 --seed "$SEED"

# Cập nhật tệp dự đoán chính thức từ cấu hình tối ưu nhất trên tập Dev
cp -f outputs/predictions/ablation_bilstm_char_lstm_crf_test.jsonl outputs/predictions/bilstm_crf_test.jsonl

echo ""
echo ">>> KIỂM CHỨNG LẠI BẰNG HÀM CHẤM ĐIỂM CHUNG (src/common/metrics.py)"
PYTHONUTF8=1 "$PYTHON" -m src.common.metrics \
  --gold data/processed/phoner_covid19/word/test.jsonl \
  --pred outputs/predictions/bilstm_crf_test.jsonl

echo "=== HOÀN TẤT TOÀN BỘ THÍ NGHIỆM TUẦN 4 NHÁNH 1 ==="
