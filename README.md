# DeepLearning-NER — Nhận dạng Thực thể có Tên (NER) Tiếng Việt

Bài tập lớn môn **Học sâu (Deep Learning)** — **Nhóm 16**, Đề tài 07: Nhận dạng thực thể có tên tiếng Việt theo chuẩn báo cáo hội nghị ACL.

## 1. Tổng quan đề tài
Dự án so sánh 3 hướng tiếp cận gán nhãn chuỗi (định dạng BIO) trên 2 bộ dữ liệu tiếng Việt (**PhoNER_COVID19** và **VLSP 2016**) ở cả mức từ (*word-level*) và mức âm tiết (*syllable-level*):
1. **Nhánh 1 — BiLSTM-CRF (tự cài đặt từ đầu):** Kết hợp biểu diễn ký tự (Char-CNN/Char-LSTM) và tầng CRF (Forward log-sum-exp & Viterbi).
2. **Nhánh 2 — Pretrained Language Models:** Tinh chỉnh **PhoBERT** và **XLM-R** với căn chỉnh nhãn từ phụ (`-100`).
3. **Nhánh 3 — LLM Few-shot:** Học từ vài mẫu (Zero-shot / Few-shot In-Context Learning) kèm hậu xử lý về chuẩn BIO.

## 2. Phân công thành viên
| Thành viên | Họ tên & MSV | Phụ trách chính | Tỷ lệ đóng góp |
| :--- | :--- | :--- | :---: |
| Thành viên 1 | Nguyễn Quang Vinh (24022490) | Nhánh BiLSTM-CRF, xử lý PhoNER_COVID19 | 33.3% |
| Thành viên 2 | Tạ Duy Khánh (24022364) | Nhánh PhoBERT & XLM-R, xử lý VLSP | 33.3% |
| Thành viên 3 | Nguyễn Thế Hiển (24022323) | Hạ tầng chung (`src/common/`), nhánh LLM, phân tích lỗi & ghép báo cáo ACL | 33.4% |

## 3. Cấu trúc thư mục
```text
DeepLearning-NER/
├── configs/                # Cấu hình siêu tham số (YAML) cho 3 nhánh
├── data/                   # Kịch bản tải dữ liệu & danh sách chỉ số test cố định (không lưu data nặng trên Git)
├── docs/                   # Tài liệu quy ước định dạng dữ liệu chung
├── examples/               # Kịch bản ví dụ minh họa suy luận và căn chỉnh từ phụ
├── outputs/                # Thống kê, bảng biểu, hình vẽ, dự đoán (checkpoints được loại trừ bởi .gitignore)
├── demo/                   # Ứng dụng trình diễn 3 nhánh (demo/app.py)
├── report/acl_latex/       # Báo cáo LaTeX chuẩn ACL (full_report.tex tự chứa + acl.sty + acl_natbib.bst)
├── report/slides/          # Slide thuyết trình nhóm (group_slides.tex, group_presentation.html, presentation_script.html)
├── scripts/                # Kịch bản tái tạo bảng kết quả chính
├── src/
│   ├── common/             # Schema JSONL, Entity-level F1 (seqeval), bộ tách từ, logger
│   ├── data_prep/          # Tiền xử lý PhoNER_COVID19 và VLSP về chuẩn JSONL chung
│   ├── models/             # 3 nhánh mô hình độc lập: bilstm_crf/, pretrained/, llm_ner/
│   └── analysis/           # Phân tích lỗi chéo và trực quan hóa
├── tests/                  # Bộ kiểm thử đơn vị (unit tests) cho cả 3 nhánh và hạ tầng chung
├── LICENSE                 # Giấy phép MIT
├── Makefile                # Lệnh tắt: install/download/prep/test/reproduce/demo
├── pytest.ini              # Cấu hình thu thập kiểm thử (test_*.py)
├── requirements.txt        # Danh sách thư viện Python
└── README.md
```

## 4. Hướng dẫn cài đặt môi trường
Yêu cầu **Python 3.10+** và **Java JDK ≥ 1.8** (cần cho bộ tách từ `py_vncorenlp` khi suy luận câu tiếng Việt thô ở mức từ; nếu chưa cài Java, hệ thống tự hạ cấp an toàn sang tách token cơ bản).

```bash
# Tạo và kích hoạt môi trường ảo
python -m venv venv
# Windows (Git Bash):
source venv/Scripts/activate
# Linux / macOS:
# source venv/bin/activate

# Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Tải và chuẩn hóa dữ liệu
Dữ liệu gốc và dữ liệu đã xử lý không được đẩy lên GitHub. Chạy các kịch bản sau để tải và chuẩn hóa về định dạng JSONL chung:

```bash
# 1. Tải dữ liệu
bash data/download_data.sh

# 2. Tiền xử lý về chuẩn JSONL (mức từ & mức âm tiết)
PYTHONUTF8=1 python -m src.data_prep.process_phoner
PYTHONUTF8=1 python -m src.data_prep.process_vlsp
# (hoặc: make prep)
```

## 6. Kiểm thử hạ tầng (Unit Tests)
```bash
# Chạy toàn bộ 21 tệp kiểm thử của cả 3 nhánh và hạ tầng chung bằng một lệnh
# (pytest.ini thu thập mọi tệp test_*.py; tương đương: make test)
PYTHONUTF8=1 python -m pytest tests/ -v
```

## 7. Huấn luyện, đánh giá và theo dõi thí nghiệm
- **Nhật ký huấn luyện (Weights & Biases):** https://wandb.ai/nody3112v-vietnam-national-university-hanoi/vietnamese-ner-acl
- **Nhánh 1 — BiLSTM & BiLSTM-Char-CRF (Tuần 2–6):**
```bash
# 1. Huấn luyện Baseline BiLSTM (Tuần 2 - không CharEncoder, không CRF)
PYTHONUTF8=1 python -m src.models.bilstm_crf.train \
  --config configs/bilstm_crf.yaml \
  --exp-name baseline_bilstm_word \
  --no-char --no-crf

# 2. Huấn luyện BiLSTM-CharLSTM-CRF tối ưu (Tuần 3–4 - tự cài đặt từ đầu, BIO-constrained Viterbi)
PYTHONUTF8=1 python -m src.models.bilstm_crf.train \
  --config configs/bilstm_crf.yaml

# 3. Tái tạo toàn bộ 7 thí nghiệm cắt bỏ & 6 lượt tinh chỉnh siêu tham số (Tuần 4)
bash scripts/run_ablations.sh

# 4. So sánh mức từ vs. mức âm tiết trên PhoNER_COVID19 và VLSP 2016 (Tuần 5)
PYTHONUTF8=1 python -m src.models.bilstm_crf.train --config configs/bilstm_crf.yaml \
  --exp-name w5_bilstm_char_lstm_crf_phoner_syllable --dataset phoner_covid19 --granularity syllable
PYTHONUTF8=1 python -m src.models.bilstm_crf.train --config configs/bilstm_crf.yaml \
  --exp-name w5_bilstm_char_lstm_crf_vlsp_word --dataset vlsp --granularity word
PYTHONUTF8=1 python -m src.models.bilstm_crf.train --config configs/bilstm_crf.yaml \
  --exp-name w5_bilstm_char_lstm_crf_vlsp_syllable --dataset vlsp --granularity syllable

# 5. Xuất biểu đồ F1, sơ đồ kiến trúc, phân tích lỗi và kiểm định thống kê (Tuần 5)
PYTHONUTF8=1 python scripts/plot_bilstm_week5.py
PYTHONUTF8=1 python scripts/draw_bilstm_arch.py
PYTHONUTF8=1 python scripts/extract_bilstm_rare_errors.py
PYTHONUTF8=1 python scripts/eval_bilstm_significance.py  # (chỉ cập nhật các cặp hiện có; bảo toàn cặp Char-CNN trong JSON nếu thiếu tệp ablation)

# 6. Tái tạo nhanh kết quả tập test từ checkpoint đã tải về (KHÔNG cần huấn luyện lại)
PYTHONUTF8=1 python -m src.models.bilstm_crf.train \
  --eval-only \
  --checkpoint-dir outputs/checkpoints/bilstm_crf/ablation_bilstm_char_lstm_crf \
  --pred-out outputs/predictions/bilstm_crf_test.jsonl

# 7. Chạy suy luận trực tiếp bằng giao diện chuẩn phục vụ Demo (Tuần 6)
PYTHONUTF8=1 python -m src.models.bilstm_crf.predictor

# 8. Kiểm tra lại Entity-level F1 trên tệp dự đoán tập test bằng hàm chấm chung
PYTHONUTF8=1 python -m src.common.metrics \
  --gold data/processed/phoner_covid19/word/test.jsonl \
  --pred outputs/predictions/bilstm_crf_test.jsonl
```

| Bộ dữ liệu & Cấp độ | Mô hình (Nhánh 1 — `seed=42`) | Best Dev F1 | Test P | Test R | Test Micro-F1 | Test Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PhoNER (Word) | Baseline BiLSTM (Tuần 2) | 89.05% | 86.61% | 89.71% | 88.13% | 83.00% |
| PhoNER (Word) | BiLSTM-CharCNN-CRF (Tuần 3–4) | 93.66% | 93.09% | 92.48% | 92.79% | 88.92% |
| **PhoNER (Word)** | **BiLSTM-CharLSTM-CRF tối ưu** | **93.67%** | **93.55%** | **92.59%** | **93.07%** | **89.70%** |
| PhoNER (Syllable) | BiLSTM-CharLSTM-CRF (Tuần 5) | 93.64% | 92.91% | 92.56% | 92.73% | 89.12% |
| **VLSP 2016 (Word)** | **BiLSTM-CharLSTM-CRF (Tuần 5)** | **91.97%** | **91.57%** | **92.07%** | **91.82%** | **87.54%** |
| VLSP 2016 (Syllable) | BiLSTM-CharLSTM-CRF (Tuần 5) | 91.54% | 89.98% | 89.63% | 89.81% | 85.95% |

> **Trọng số mô hình (Checkpoints Nhánh 1):** Do giới hạn dung lượng GitHub, trọng số `best_model.pt`, `vocab.json` và `config.json` của cả 4 cấu hình tối ưu (`ablation_bilstm_char_lstm_crf`, `w5_bilstm_char_lstm_crf_phoner_syllable`, `w5_bilstm_char_lstm_crf_vlsp_word`, `w5_bilstm_char_lstm_crf_vlsp_syllable`) được lưu trên [Google Drive](https://drive.google.com/file/d/14SjzLzeWf7dUpZw1iUqPr3boauHLPQW8/view?usp=sharing) (tải tự động qua `bash data/download_data.sh` hoặc giải nén trực tiếp vào `outputs/checkpoints/bilstm_crf/`). Cả 4 tệp dự đoán tập kiểm thử chính thức của Nhánh 1 (`bilstm_crf_test.jsonl`, `bilstm_crf_phoner_syllable_test.jsonl`, `bilstm_crf_vlsp_test.jsonl`, `bilstm_crf_vlsp_syllable_test.jsonl`) cũng đã được lưu sẵn trên Git trong `outputs/predictions/` để `bash scripts/reproduce_main_table.sh --no-inference` chấm lại ngoại tuyến.

- **Nhánh 2 — Pretrained Language Models: PhoBERT-base-v2 & XLM-RoBERTa-base (Tuần 2–6):** hỗ trợ đầy đủ 4 chiến lược gộp tầng ẩn (`last`, `concat_4`, `mean_4`, `weighted`), 4 chế độ đóng băng, căn chỉnh từ phụ (`Fast`/`Slow` tokenizer), đối chứng $2\times 2$ Word vs. Syllable, trực quan hóa Attention Map và đóng gói `PLMPredictor` cho `demo/app.py` (chi tiết bàn giao xem tại [docs/member2_handover.md](docs/member2_handover.md)).
```bash
# 1. Huấn luyện mô hình đỉnh VLSP 2016 (PhoBERT Word + concat_4) và PhoNER_COVID19 (XLM-R Syllable)
PYTHONUTF8=1 python -m src.models.pretrained.train --config configs/experiments/exp10_phobert_pooling_concat4.yaml
PYTHONUTF8=1 python -m src.models.pretrained.train --config configs/experiments/exp17_xlmr_phoner_syllable.yaml

# 2. Đánh giá chính thức từ checkpoint bằng giao thức chung src/common/metrics.py
PYTHONUTF8=1 python -m src.models.pretrained.evaluate \
  --checkpoint outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt \
  --gold data/processed/vlsp/word/test.jsonl \
  --output_pred outputs/predictions/pretrained_test.jsonl --dataset vlsp

# 3. Tái tạo toàn bộ bảng so sánh Word vs. Syllable (Paired Bootstrap), 9 bản đồ Attention & kiểm định LaTeX
bash scripts/reproduce_tv2_pretrained.sh --mode eval
# (Dùng --mode train để huấn luyện lại toàn bộ 12 cấu hình YAML chính thức trong TV2_CONFIGS của Nhánh 2)

# 4. Chạy thử giao diện suy luận đóng gói phục vụ Demo (khớp API TV1)
PYTHONUTF8=1 python -m src.models.pretrained.predictor
```

| Bộ dữ liệu & Cấp độ | Mô hình (Nhánh 2 — `seed=42`, `batch_size=32`) | Best Dev F1 | Test P | Test R | Test Micro-F1 | Test Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **VLSP 2016 (Word)** | **PhoBERT-base-v2 (`concat_4`, `exp10`)** | **94.63%** | **94.14%** | **95.34%** | **94.74%** | **91.14%** |
| VLSP 2016 (Word) | PhoBERT-base-v2 (`last`, `exp01`) | 94.56% | 93.74% | 94.68% | 94.21% | 89.76% |
| VLSP 2016 (Syllable) | PhoBERT-base-v2 (`last`, `exp13`) | 92.38% | 91.56% | 93.79% | 92.66% | 86.78% |
| VLSP 2016 (Syllable) | XLM-RoBERTa-base (`last`, `exp02`) | 93.57% | 92.98% | 93.96% | 93.47% | 89.25% |
| VLSP 2016 (Word) | XLM-RoBERTa-base (`last`, `exp14`) | 93.65% | 92.02% | 93.90% | 92.95% | 88.53% |
| PhoNER (Word) | PhoBERT-base-v2 (`last`, `exp15`) | 94.81% | 92.75% | 94.90% | 93.81% | 89.05% |
| PhoNER (Syllable) | PhoBERT-base-v2 (`last`, `exp16`) | 93.61% | 91.61% | 93.93% | 92.76% | 86.14% |
| **PhoNER (Syllable)** | **XLM-RoBERTa-base (`last`, `exp17`)** | **94.93%** | **93.16%** | **95.07%** | **94.11%** | **91.45%** |
| PhoNER (Word) | XLM-RoBERTa-base (`last`, `exp18`) | 94.73% | 93.05% | 94.69% | 93.86% | 91.04% |

> **Trọng số mô hình (Checkpoints Nhánh 2):** Do giới hạn dung lượng GitHub, gói trọng số FP16 (`best_model.pt` kèm tokenizer) của 4 cấu hình cốt lõi (`exp15_phobert_phoner_word` cho `demo/app.py`, `exp10_phobert_pooling_concat4`, `exp17_xlmr_phoner_syllable`, `exp02_xlmr_baseline`) được lưu trên [Google Drive](https://drive.google.com/file/d/1yjprxPzvyyPTUIVlWtx9H2SunjlPkZne/view?usp=sharing) (tải tự động qua `bash data/download_data.sh` hoặc giải nén trực tiếp vào `outputs/checkpoints/pretrained/`). Toàn bộ 12 tệp dự đoán tập kiểm thử (`outputs/predictions/exp*_test.jsonl`, `pretrained_test.jsonl`) cũng đã có sẵn trên Git để chạy `make reproduce` và thẻ *"Câu kiểm thử"* của `demo/app.py` ngoại tuyến.

> **Ghi chú 18 tệp YAML trong `configs/experiments/`:** 12 cấu hình trọng tâm (`exp01`, `exp02`, `exp03`, `exp05`, `exp08`, `exp10`, `exp13`–`exp18`) được khai báo trong `TV2_CONFIGS` (`scripts/reproduce_tv2_pretrained.sh`) và có đầy đủ nhật ký/kết quả trong báo cáo; 6 tệp còn lại (`exp04`, `exp06`, `exp07`, `exp09`, `exp11`, `exp12`) là cấu hình mở rộng dự phòng giữ sẵn để tham khảo (xem thêm Phụ lục A trong `report/acl_latex/full_report.tex`).

- **Nhánh 3 — LLM Zero-shot / Few-shot:** cần `pip install -U google-genai` và khóa API miễn phí từ Google AI Studio trong biến môi trường `GEMINI_API_KEY`. Phản hồi được lưu đệm ở `outputs/llm_cache/`, chạy lại không tốn thêm lượt gọi.
```bash
# 0. Kiểm tra khóa API / tên mô hình
PYTHONUTF8=1 python -m src.models.llm_ner.api_client --list-models

# 1. Kiểm tra toàn bộ quy trình KHÔNG gọi API (mô hình giả trả lời đúng nhãn vàng -> F1 = 100%)
PYTHONUTF8=1 python -m src.models.llm_ner.run_zeroshot --config configs/llm_fewshot.yaml --mock oracle

# 2. Zero-shot trên tập con cố định 100 câu test PhoNER (mức từ)
PYTHONUTF8=1 python -m src.models.llm_ner.run_zeroshot --config configs/llm_fewshot.yaml

# 3. Few-shot: k mẫu chọn từ tập train theo random | bm25 | tfidf (Tuần 3)
PYTHONUTF8=1 python -m src.models.llm_ner.run_zeroshot --config configs/llm_fewshot.yaml --n-shot 5 --selection bm25

# Xem thử các mẫu được chọn cho vài câu test
PYTHONUTF8=1 python -m src.models.llm_ner.retriever \
  --pool data/processed/phoner_covid19/word/train.jsonl \
  --query data/processed/phoner_covid19/word/test.jsonl --k 3 --method bm25 --n 2

# Chấm điểm bằng hàm chung (tập con 100 câu)
PYTHONUTF8=1 python -m src.common.metrics \
  --gold outputs/subsets/phoner_test_n100_seed42.gold.jsonl \
  --pred outputs/predictions/llm_5shot-bm25_test.jsonl

# 4. Quét toàn bộ lưới few-shot (k = 0/1/3/5/10 x random/bm25) -> bảng + hình (Tuần 4)
#    Phản hồi đã lưu trong outputs/llm_cache/ nên chạy lại không gọi API; --aggregate-only chỉ dựng lại bảng.
#    Mỗi lượt chạy được ghi qua ExperimentLogger vào outputs/logs/llm_*/ (và W&B nếu đã đăng nhập).
PYTHONUTF8=1 python -m src.models.llm_ner.sweep --config configs/llm_fewshot.yaml
PYTHONUTF8=1 python -m src.models.llm_ner.sweep --config configs/llm_fewshot.yaml --aggregate-only
```
- **Phân tích lỗi chéo giữa ba nhánh (Tuần 5):** so BiLSTM-CRF, PhoBERT, XLM-R và Gemini trên cùng tập câu (tập con 100 câu, toàn bộ 3.000 câu PhoNER_COVID19 và 1.872 câu VLSP 2016), xuất bảng vào `outputs/tables/cross_branch_*.{json,md,tex}` và hình vào `outputs/figures/cross_branch_*.png`.
```bash
PYTHONUTF8=1 python -m src.analysis.cross_branch --config configs/cross_branch.yaml
```
- **Ứng dụng trình diễn (Tuần 6):** nhập một câu tiếng Việt, xem thực thể do ba nhánh nhận dạng cạnh nhau. Nhánh nào thiếu checkpoint, thư viện hoặc khóa API sẽ được báo là chưa sẵn sàng, các nhánh còn lại vẫn chạy; thẻ "Câu kiểm thử" đọc các tệp dự đoán đã lưu nên chạy được ngoại tuyến.
```bash
PYTHONUTF8=1 python demo/app.py            # http://127.0.0.1:7860  (hoặc: make demo)
```
- **Báo cáo LaTeX (ACL):** `report/acl_latex/full_report.tex` là bản báo cáo cuối kỳ 1 tệp tự chứa (nhúng sẵn 21 khóa BibTeX qua `filecontents*`, dùng `acl.sty` và `acl_natbib.bst` đặt cạnh trong `report/acl_latex/`). Biên dịch bằng XeLaTeX + BibTeX ra tệp nộp `Nhom16_DeTai07.pdf` (PDF nộp riêng, không lưu trên Git vì `.gitignore` chặn `report/acl_latex/*.pdf`): `cd report/acl_latex && xelatex -jobname=Nhom16_DeTai07 full_report.tex && bibtex Nhom16_DeTai07 && xelatex -jobname=Nhom16_DeTai07 full_report.tex && xelatex -jobname=Nhom16_DeTai07 full_report.tex`.
- **Slide thuyết trình:** `report/slides/group_slides.tex` là slide Beamer tự chứa hoàn chỉnh của cả 3 thành viên (biên dịch bằng `pdflatex group_slides.tex` trong `report/slides/`), kèm bản trình diễn HTML (`group_presentation.html`, `presentation_script.html`).
- **Tái tạo bảng kết quả chính bằng một lệnh** (không huấn luyện lại; cần dữ liệu đã xử lý ở Mục 5):
```bash
bash scripts/reproduce_main_table.sh                 # suy luận lại từ checkpoint / bộ đệm LLM rồi chấm điểm (hoặc: make reproduce)
bash scripts/reproduce_main_table.sh --no-inference  # chỉ chấm lại các tệp dự đoán đã lưu (vài giây, không cần GPU)
```
  Kịch bản nạp checkpoint BiLSTM-CRF và PhoBERT/XLM-R (nếu có trong `outputs/checkpoints/`), dựng lại dự đoán của Gemini từ bộ đệm phản hồi `outputs/llm_cache/` (không gọi API, không cần khóa), chấm mọi tệp bằng `src/common/metrics.py` và đối chiếu từng dòng với số trong báo cáo. Dòng nào thiếu checkpoint thì dùng tệp dự đoán đã lưu trong `outputs/predictions/`; cột "Nguồn" ghi rõ số đến từ đâu. Dự đoán sinh lại nằm trong `outputs/reproduce/`.

## 8. Giấy phép
Dự án phát hành theo giấy phép MIT — xem chi tiết tại [LICENSE](LICENSE).
