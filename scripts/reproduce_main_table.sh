#!/usr/bin/env bash
# ==============================================================================
# reproduce_main_table.sh - Tái tạo BẢNG KẾT QUẢ CHÍNH của báo cáo bằng một lệnh.
#
#     bash scripts/reproduce_main_table.sh                 # suy luận lại (nếu có checkpoint) + chấm điểm
#     bash scripts/reproduce_main_table.sh --no-inference  # chỉ chấm lại các tệp dự đoán đã lưu (vài giây, không cần GPU)
#
# Không huấn luyện lại mô hình nào. Với mỗi dòng của bảng, kịch bản:
#   Nhánh 1 (BiLSTM-CRF) : nạp checkpoint trong outputs/checkpoints/bilstm_crf/ và dự đoán lại tập
#                          kiểm thử (src.models.bilstm_crf.train --eval-only);
#   Nhánh 2 (PhoBERT/XLM-R): nạp checkpoint trong outputs/checkpoints/pretrained/ và dự đoán lại
#                          (src.models.pretrained.evaluate);
#   Nhánh 3 (Gemini)     : dựng lại câu lệnh, lấy phản hồi từ bộ đệm outputs/llm_cache/ (KHÔNG gọi
#                          API, không cần khóa) rồi hậu xử lý về nhãn BIO;
# sau đó chấm mọi tệp dự đoán bằng src/common/metrics.py và so với số trong báo cáo.
# Dòng nào thiếu checkpoint thì dùng tệp dự đoán đã lưu trong outputs/predictions/; thiếu cả
# hai thì in số đã lưu trong outputs/tables/ và ghi rõ nguồn ở cột "Nguồn".
# Dự đoán sinh lại được ghi vào outputs/reproduce/ (không ghi đè tệp đã nộp).
#
# Chuẩn bị:  pip install -r requirements.txt
#            bash data/download_data.sh        # dữ liệu + checkpoint
#            make prep                         # hoặc 2 lệnh python -m src.data_prep.process_*
# Mã thoát: 0 nếu mọi dòng chấm được đều khớp báo cáo, 1 nếu có dòng lệch.
# ==============================================================================
set -uo pipefail

INFERENCE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-inference) INFERENCE=0; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "[LỖI] Tham số không hợp lệ: $1 (hỗ trợ: --no-inference)" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUTF8="1"
export TF_ENABLE_ONEDNN_OPTS="0"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUT="outputs/reproduce"
LOG="$OUT/logs"
mkdir -p "$LOG"

step() { echo; echo "=== $* ==="; }
warn() { echo "  [CẢNH BÁO] $*"; }

if [[ "$INFERENCE" == "1" ]]; then
  rm -f "$OUT"/*_test.jsonl "$OUT"/*_test.*.json "$OUT"/*_test.*.jsonl

  step "[1/3] Nhánh 1 - BiLSTM-CharLSTM-CRF: dự đoán lại từ checkpoint"
  for run in ablation_bilstm_char_lstm_crf w5_bilstm_char_lstm_crf_phoner_syllable \
             w5_bilstm_char_lstm_crf_vlsp_word w5_bilstm_char_lstm_crf_vlsp_syllable \
             baseline_bilstm_word baseline_bilstm_vlsp_word; do
    ckpt="outputs/checkpoints/bilstm_crf/$run"
    if [[ -f "$ckpt/best_model.pt" ]]; then
      if "$PYTHON_BIN" -m src.models.bilstm_crf.train --eval-only --no-wandb \
           --checkpoint-dir "$ckpt" --pred-out "$OUT/${run}_test.jsonl" > "$LOG/$run.log" 2>&1; then
        echo "  $run: xong"
      else
        rm -f "$OUT/${run}_test.jsonl"
        warn "$run: suy luận lỗi (xem $LOG/$run.log); dùng kết quả đã lưu."
      fi
    else
      warn "$run: không có $ckpt/best_model.pt; dùng kết quả đã lưu."
    fi
  done

  step "[2/3] Nhánh 2 - PhoBERT / XLM-R: dự đoán lại từ checkpoint"
  # tên lượt chạy : bộ dữ liệu : mức biểu diễn
  for spec in exp15_phobert_phoner_word:phoner_covid19:word exp16_phobert_phoner_syllable:phoner_covid19:syllable \
              exp17_xlmr_phoner_syllable:phoner_covid19:syllable exp18_xlmr_phoner_word:phoner_covid19:word \
              exp03_phobert_freeze_backbone:vlsp:word exp01_phobert_baseline:vlsp:word \
              exp10_phobert_pooling_concat4:vlsp:word exp13_phobert_vlsp_syllable:vlsp:syllable \
              exp02_xlmr_baseline:vlsp:syllable exp14_xlmr_vlsp_word:vlsp:word; do
    IFS=: read -r run dataset gran <<< "$spec"
    ckpt="$ROOT/outputs/checkpoints/pretrained/$run/best_model.pt"
    if [[ -f "$ckpt" ]]; then
      # evaluate.py ghi thêm bảng official_* vào ./outputs/tables: chạy trong thư mục tạm để
      # không ghi đè các bảng đã nộp của Nhánh 2.
      work="$OUT/work_$run"; mkdir -p "$work"
      if (cd "$work" && "$PYTHON_BIN" -m src.models.pretrained.evaluate --checkpoint "$ckpt" \
            --gold "$ROOT/data/processed/$dataset/$gran/test.jsonl" --dataset "$dataset" \
            --output_pred "$ROOT/$OUT/${run}_test.jsonl") > "$LOG/$run.log" 2>&1; then
        echo "  $run: xong"
      else
        rm -f "$OUT/${run}_test.jsonl"
        warn "$run: suy luận lỗi (xem $LOG/$run.log); dùng tệp dự đoán đã lưu."
      fi
      rm -rf "$work"
    else
      warn "$run: không có checkpoint; dùng tệp dự đoán đã lưu."
    fi
  done

  step "[3/3] Nhánh 3 - Gemini: chạy lại từ bộ đệm phản hồi (không gọi API)"
  if "$PYTHON_BIN" scripts/reproduce_main_table.py --llm-replay > "$LOG/llm_replay.log" 2>&1; then
    grep -h "CẢNH BÁO" "$LOG/llm_replay.log" | sed 's/^/  /' || true
    echo "  llm_zs, llm_10shot-bm25: xong"
  else
    rm -f "$OUT"/llm_*_test*
    warn "chạy lại từ bộ đệm lỗi (xem $LOG/llm_replay.log); dùng tệp dự đoán đã lưu."
  fi
else
  rm -f "$OUT"/*_test.jsonl "$OUT"/*_test.*.json "$OUT"/*_test.*.jsonl
fi

step "Chấm điểm bằng src/common/metrics.py"
"$PYTHON_BIN" scripts/reproduce_main_table.py
