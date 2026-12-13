#!/usr/bin/env bash
set -e

# Đảm bảo đường dẫn thực thi luôn là thư mục gốc của dự án
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

# ==============================================================================
# Script hợp nhất tải toàn bộ dữ liệu dự án DeepLearning-NER
# Bao gồm:
#   1. PhoNER_COVID19 (từ GitHub VinAIResearch)
#   2. VLSP 2016 NER (từ HuggingFace Hub: datnth1709/VLSP2016-NER-data)
#   3. Trọng số (Checkpoints) Nhánh 1 - BiLSTM-CharLSTM-CRF (Google Drive)
#   4. Trọng số (Checkpoints) Nhánh 2 - Pretrained PLM PhoBERT & XLM-R (Google Drive)
# ==============================================================================

# 1. Tải PhoNER_COVID19
PHONER_RAW_DIR="data/raw/phoner_covid19"
mkdir -p "$PHONER_RAW_DIR"

if [ ! -d "$PHONER_RAW_DIR/data" ]; then
    echo "=== [1/4] Đang tải PhoNER_COVID19 từ GitHub VinAIResearch... ==="
    git clone --depth 1 https://github.com/VinAIResearch/PhoNER_COVID19.git "$PHONER_RAW_DIR/repo_tmp"
    mv "$PHONER_RAW_DIR/repo_tmp/data" "$PHONER_RAW_DIR/data"
    rm -rf "$PHONER_RAW_DIR/repo_tmp"
    echo "-> Đã tải xong PhoNER_COVID19 vào $PHONER_RAW_DIR/data!"
else
    echo "-> Dữ liệu PhoNER_COVID19 đã tồn tại tại $PHONER_RAW_DIR/data."
fi

# 2. Tải VLSP 2016 NER
VLSP_RAW_DIR="data/raw/vlsp"
mkdir -p "$VLSP_RAW_DIR"

if [ ! -f "$VLSP_RAW_DIR/train.txt" ] || [ ! -f "$VLSP_RAW_DIR/dev.txt" ] || [ ! -f "$VLSP_RAW_DIR/test.txt" ]; then
    echo "=== [2/4] Đang tải dữ liệu VLSP 2016 từ HuggingFace Hub... ==="
    "$PYTHON_BIN" data/download_vlsp.py
    echo "-> Đã tải xong VLSP 2016 vào $VLSP_RAW_DIR!"
else
    echo "-> Dữ liệu VLSP 2016 đã tồn tại tại $VLSP_RAW_DIR."
fi

# 3. Tải trọng số (Checkpoints) Nhánh 1 - BiLSTM-CharLSTM-CRF từ Google Drive
BILSTM_CKPT_DIR="outputs/checkpoints/bilstm_crf"
BILSTM_GDRIVE_ID="14SjzLzeWf7dUpZw1iUqPr3boauHLPQW8"
BILSTM_GDRIVE_URL="https://drive.google.com/file/d/${BILSTM_GDRIVE_ID}/view?usp=sharing"
mkdir -p "$BILSTM_CKPT_DIR"

if [ ! -f "$BILSTM_CKPT_DIR/ablation_bilstm_char_lstm_crf/best_model.pt" ] || \
   [ ! -f "$BILSTM_CKPT_DIR/w5_bilstm_char_lstm_crf_phoner_syllable/best_model.pt" ] || \
   [ ! -f "$BILSTM_CKPT_DIR/w5_bilstm_char_lstm_crf_vlsp_word/best_model.pt" ] || \
   [ ! -f "$BILSTM_CKPT_DIR/w5_bilstm_char_lstm_crf_vlsp_syllable/best_model.pt" ]; then
    echo "=== [3/4] Đang tải trọng số BiLSTM-CharLSTM-CRF (Nhánh 1) từ Google Drive... ==="
    if command -v gdown >/dev/null 2>&1; then
        gdown "$BILSTM_GDRIVE_ID" -O "$BILSTM_CKPT_DIR/bilstm_crf_checkpoints.zip"
        "$PYTHON_BIN" -m zipfile -e "$BILSTM_CKPT_DIR/bilstm_crf_checkpoints.zip" "$BILSTM_CKPT_DIR"
        rm -f "$BILSTM_CKPT_DIR/bilstm_crf_checkpoints.zip"
        echo "-> Đã giải nén trọng số Nhánh 1 vào $BILSTM_CKPT_DIR!"
    else
        echo "-> Chưa cài 'gdown' (pip install gdown). Vui lòng tải thủ công tại:"
        echo "   $BILSTM_GDRIVE_URL"
        echo "   sau đó giải nén vào: $BILSTM_CKPT_DIR/"
    fi
else
    echo "-> Trọng số BiLSTM-CharLSTM-CRF đã tồn tại tại $BILSTM_CKPT_DIR."
fi

# 4. Tải trọng số (Checkpoints) Nhánh 2 - Pretrained PLM (PhoBERT & XLM-R, FP16) từ Google Drive
PLM_CKPT_DIR="outputs/checkpoints/pretrained"
PLM_GDRIVE_ID="1yjprxPzvyyPTUIVlWtx9H2SunjlPkZne"
PLM_GDRIVE_URL="https://drive.google.com/file/d/${PLM_GDRIVE_ID}/view?usp=sharing"
mkdir -p "$PLM_CKPT_DIR"

if [ ! -f "$PLM_CKPT_DIR/exp15_phobert_phoner_word/best_model.pt" ] || \
   [ ! -f "$PLM_CKPT_DIR/exp10_phobert_pooling_concat4/best_model.pt" ] || \
   [ ! -f "$PLM_CKPT_DIR/exp17_xlmr_phoner_syllable/best_model.pt" ] || \
   [ ! -f "$PLM_CKPT_DIR/exp02_xlmr_baseline/best_model.pt" ]; then
    echo "=== [4/4] Đang tải trọng số Pretrained PLM (Nhánh 2 - PhoBERT & XLM-R, FP16) từ Google Drive... ==="
    if command -v gdown >/dev/null 2>&1; then
        gdown "$PLM_GDRIVE_ID" -O "$PLM_CKPT_DIR/pretrained_checkpoints_fp16.zip"
        "$PYTHON_BIN" -m zipfile -e "$PLM_CKPT_DIR/pretrained_checkpoints_fp16.zip" "$PLM_CKPT_DIR"
        rm -f "$PLM_CKPT_DIR/pretrained_checkpoints_fp16.zip"
        echo "-> Đã giải nén trọng số Nhánh 2 vào $PLM_CKPT_DIR!"
    else
        echo "-> Chưa cài 'gdown' (pip install gdown). Vui lòng tải thủ công tại:"
        echo "   $PLM_GDRIVE_URL"
        echo "   sau đó giải nén vào: $PLM_CKPT_DIR/"
    fi
else
    echo "-> Trọng số Pretrained PLM (Nhánh 2) đã tồn tại tại $PLM_CKPT_DIR."
fi

echo "=== HOÀN TẤT TẢI DỮ LIỆU & TRỌNG SỐ DỰ ÁN ==="
