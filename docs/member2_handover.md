# Tài liệu Bàn giao Kỹ thuật — Thành viên 2 (Nhánh Pretrained PLM)

- **Người phụ trách:** Tạ Duy Khánh (MSV: `24022364`)
- **Nhánh phụ trách:** Tiền xử lý VLSP 2016 + Nhánh 2 Pretrained Language Models (**PhoBERT-base-v2** & **XLM-RoBERTa-base**)
- **Nhánh Git làm việc:** `feat/tv2-pretrained-plm`
- **Ngày kiểm định cuối (Final Technical Audit):** 2026-12-02

---

## 1. Những gì Đã Hoàn thành

1. **Tiền xử lý và chuẩn hóa dữ liệu VLSP 2016 (`src/data_prep/process_vlsp.py`):**
   - Chuẩn hóa bộ dữ liệu VLSP 2016 (`datnth1709/VLSP2016-NER-data`) về định dạng JSONL chuẩn của nhóm (`src/common/schema.py`) ở cả hai cấp độ **Word** và **Syllable**: Train (13.486 câu, 12.083 thực thể), Dev (1.500 câu, 1.333 thực thể), Test (1.872 câu, 1.804 thực thể).
   - Bảo toàn 100% số lượng câu và tổng số thực thể giữa hai cấp độ biểu diễn (`count_match=True`, `ent_match=True`).
2. **Kiến trúc & Quy trình Huấn luyện Pretrained PLM (`src/models/pretrained/`):**
   - Hỗ trợ đầy đủ cả **PhoBERT** (`vinai/phobert-base-v2`, Slow BPE Tokenizer 64K, 135,01M tham số) và **XLM-RoBERTa** (`xlm-roberta-base`, Fast SentencePiece Tokenizer 250K, 278,05M tham số).
   - Căn chỉnh từ gốc -- từ phụ thống nhất (`subword_align.py`), xử lý cắt cụt vượt `max_seq_len=256` và ký tự zero-width (`\u200b`).
   - 4 chiến lược kết hợp tầng ẩn (`last`, `concat_4`, `mean_4`, `weighted`), 4 chiến lược đóng băng (`freeze_entire_encoder`, `freeze_embeddings`, `freeze_encoder_layers`, full fine-tuning), `AdamW` phân biệt learning rate, 3 lịch trình LR (`linear`, `cosine`, `constant_with_warmup`), Mixed Precision (AMP) và Early Stopping theo Dev Micro-F1.
3. **12 Thí nghiệm Chính thức (Cắt bỏ + Ma trận Đối chứng $2\times 2$ Word vs Syllable):**
   - **VLSP 2016 (1.872 câu test, 1.804 thực thể):** Đỉnh là `exp10_phobert_pooling_concat4` đạt **94,74% Micro-F1 / 91,14% Macro-F1** (baseline `exp01`: 94,21%; XLM-R syllable `exp02`: 93,47%; PhoBERT syllable `exp13`: 92,66%; XLM-R word `exp14`: 92,95%; đóng băng thân `exp03`: 19,69%; đóng băng embedding `exp05`: 93,96%; cosine `exp08`: 94,17%).
   - **PhoNER_COVID19 (3.000 câu test, 11.735 thực thể):** Đỉnh là `exp17_xlmr_phoner_syllable` đạt **94,11% Micro-F1 / 91,45% Macro-F1** (PhoBERT word `exp15`: 93,81% / 89,05%; PhoBERT syllable `exp16`: 92,76% / 86,14%; XLM-R word `exp18`: 93,86% / 91,04%).
   - Kiểm định Paired Bootstrap (1.000 lần lặp, `seed=42`) cho thấy PhoBERT phụ thuộc mạnh vào tách từ ($p=0{,}0000$ trên cả hai tập), còn XLM-R ổn định F1 giữa hai cấp độ ($p=0{,}2340$ và $0{,}1500$) nhưng tối ưu tài nguyên rõ rệt ở mức âm tiết.
4. **Module Trực quan hóa Bản đồ Chú ý (`src/models/pretrained/attention_viz.py`):**
   - Trích xuất attention tensor bảo toàn chế độ `eval()`/`train()`, quy đổi từ phụ $\to$ từ gốc (`Key=sum, Query=mean`), đo `special_token_mass_removed`, Attention Rollout và sinh 9 ảnh 300 DPI trong `outputs/figures/attention/`.
5. **Đóng gói Giao diện Suy luận Demo (`src/models/pretrained/predictor.py`):**
   - Cung cấp API thống nhất `predict(sentence: str) -> List[Dict]` (cả cấp lớp `PLMPredictor` lẫn hàm cấp module có bộ đệm) khớp hoàn toàn giao diện `src/models/bilstm_crf/predictor.py` của Thành viên 1, hỗ trợ chia cửa sổ trượt (`overlap=16`) cho câu dài và fallback CPU an toàn.
6. **Báo cáo ACL LaTeX & Kiểm định Tự động:**
   - Hoàn thiện phần TV2 trong `report/acl_latex/sections/{03_method,04_experiments,05_analysis}.tex` và bổ sung trích dẫn đã xác minh vào `report/acl_latex/references.bib`.
   - Kiểm chứng 144/144 số liệu khớp JSON gốc bằng `scripts/verify_latex_tv2.py` và biên dịch kiểm thử `XeLaTeX + BibTeX` 0 lỗi.

---

## 2. Cấu trúc Mã nguồn của Thành viên 2

```text
configs/
├── pretrained_plm.yaml                         # Cấu hình mặc định nhánh Pretrained PLM
└── experiments/exp01_*.yaml .. exp18_*.yaml    # 18 YAML (12 cấu hình chính đã chạy + 6 mở rộng)

src/
├── data_prep/
│   └── process_vlsp.py                         # Chuẩn hóa VLSP 2016 -> Word & Syllable JSONL
└── models/pretrained/
    ├── __init__.py                             # Export sạch các thành phần chính & predict()
    ├── subword_align.py                        # Căn chỉnh subword (Fast/Slow) & recover_word_predictions
    ├── model.py                                # PretrainedNERModel (4 pooling + 4 freezing)
    ├── trainer.py                              # PLMTrainer (AMP, differential LR, early stopping)
    ├── train.py                                # CLI huấn luyện & đánh giá từ YAML
    ├── evaluate.py                             # Quy trình đánh giá chính thức chuẩn metrics.py
    ├── attention_viz.py                        # Trích xuất, tổng hợp và vẽ Attention Maps
    └── predictor.py                            # PLMPredictor + predict() đóng gói cho Demo TV3

scripts/
├── analyze_word_vs_syllable.py                 # Tổng hợp 2x2, Paired Bootstrap, bảng .tex và 4 biểu đồ
├── export_comparison_tables.py                 # Xuất bảng tổng hợp ablation ban đầu
├── generate_attention_maps.py                  # Sinh 9 bản đồ chú ý 300 DPI + JSON thống kê
├── reproduce_tv2_pretrained.sh                 # Kịch bản tái tạo đầu-cuối (--mode eval|train|all)
└── verify_latex_tv2.py                         # Kiểm định cú pháp LaTeX & đối chiếu 144 số liệu JSON

tests/
├── tests_process_vlsp.py                       # Kiểm định tiền xử lý & phân chia VLSP 2016
├── tests_subword_align.py                      # 11 unit tests căn chỉnh từ phụ
├── tests_model.py                              # 10 unit tests kiến trúc, pooling & freezing
├── tests_trainer.py                            # 10 unit tests trainer, LR, checkpoint
├── tests_pretrained_plm.py                     # Integration test forward/backward/overfit
├── tests_evaluate.py                           # 8 tests quy trình đánh giá & error handling
├── tests_attention_viz.py                      # 8 tests trích xuất, tổng hợp & vẽ Attention
└── tests_predictor.py                          # 12 tests PLMPredictor & predict() (CPU/GPU)

examples/
└── examples_predictor_demo.py                  # Ví dụ tích hợp nhanh PLMPredictor cho demo/app.py
```

---

## 3. Cách Cài đặt Môi trường

1. **Yêu cầu hệ thống:**
   - Python `>= 3.10` (đã kiểm định trên Python 3.13, Windows 11).
   - PyTorch `>= 2.0` có CUDA nếu huấn luyện/suy luận GPU (thực nghiệm gốc chạy trên NVIDIA RTX 4060 Laptop 8 GB VRAM; suy luận chạy tốt trên CPU).
   - Java JDK/JRE `>= 8` (chỉ cần nếu dùng `py_vncorenlp` tách từ tự động cho câu thô ở chế độ `word`; nếu thiếu Java, `PLMPredictor` tự fallback an toàn sang tách token cơ bản).
2. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Biến môi trường khuyến nghị (Windows PowerShell / Linux bash):**
   - PowerShell:
     ```powershell
     $env:PYTHONPATH="."; $env:PYTHONUTF8="1"; $env:TF_ENABLE_ONEDNN_OPTS="0"
     # Thêm $env:HF_HUB_OFFLINE="1" nếu đã tải sẵn cache HuggingFace cục bộ
     ```
   - Bash:
     ```bash
     export PYTHONPATH="." PYTHONUTF8="1" TF_ENABLE_ONEDNN_OPTS="0"
     ```

---

## 4. Cách Xử lý Dữ liệu

```bash
# Bước 1 (nếu chưa có dữ liệu thô VLSP):
python data/download_vlsp.py

# Bước 2: Chuẩn hóa sang JSONL Word & Syllable + kiểm định toàn vẹn:
python -m src.data_prep.process_vlsp
python tests/tests_process_vlsp.py
```

Đầu ra chuẩn hóa nằm tại:
- `data/processed/vlsp/{word,syllable}/{train,dev,test}.jsonl`
- `data/processed/phoner_covid19/{word,syllable}/{train,dev,test}.jsonl` (do TV1 chuẩn hóa)

---

## 5. Cách Huấn luyện (Train)

Chạy một cấu hình cụ thể từ `configs/experiments/`:
```bash
# Ví dụ 1: Đỉnh VLSP 2016 — PhoBERT (Word, concat_4, 4 epochs)
python -m src.models.pretrained.train --config configs/experiments/exp10_phobert_pooling_concat4.yaml

# Ví dụ 2: Đỉnh PhoNER_COVID19 — XLM-RoBERTa (Syllable, last, 6 epochs)
python -m src.models.pretrained.train --config configs/experiments/exp17_xlmr_phoner_syllable.yaml

# Kiểm thử nhanh 1 epoch (smoke test):
python -m src.models.pretrained.train --config configs/pretrained_plm.yaml --smoke_test
```

Hoặc tái tạo toàn bộ 12 cấu hình bằng kịch bản chuẩn hóa:
```bash
bash scripts/reproduce_tv2_pretrained.sh --mode train
```

---

## 6. Cách Đánh giá Chính thức (Evaluate)

Đánh giá checkpoint và xuất tệp dự đoán chuẩn schema (`outputs/predictions/pretrained_test.jsonl`):
```bash
python -m src.models.pretrained.evaluate \
  --checkpoint outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt \
  --gold data/processed/vlsp/word/test.jsonl \
  --output_pred outputs/predictions/pretrained_test.jsonl \
  --dataset vlsp
```

Kiểm chứng chéo trực tiếp bằng mô-đun chấm điểm chung của cả nhóm:
```bash
python -m src.common.metrics \
  --gold data/processed/vlsp/word/test.jsonl \
  --pred outputs/predictions/pretrained_test.jsonl
```

Tái tạo toàn bộ bảng so sánh Word vs Syllable, Paired Bootstrap và 9 bản đồ Attention:
```bash
bash scripts/reproduce_tv2_pretrained.sh --mode eval
```

---

## 7. Cách Load Checkpoint

### Danh mục 5 Preset Checkpoints Chính (khai báo sẵn trong `PRESET_CHECKPOINTS`)

| Preset Key | Đường dẫn Checkpoint cục bộ | Tập dữ liệu | Micro-F1 | Macro-F1 |
| :--- | :--- | :--- | :---: | :---: |
| `phobert_vlsp_best` | `outputs/checkpoints/pretrained/exp10_phobert_pooling_concat4/best_model.pt` | VLSP 2016 (Word) | **94,74%** | **91,14%** |
| `phobert_vlsp_baseline` | `outputs/checkpoints/pretrained/exp01_phobert_baseline/best_model.pt` | VLSP 2016 (Word) | 94,21% | 89,76% |
| `xlmr_vlsp_syllable` | `outputs/checkpoints/pretrained/exp02_xlmr_baseline/best_model.pt` | VLSP 2016 (Syllable) | 93,47% | 89,25% |
| `phobert_phoner_word` | `outputs/checkpoints/pretrained/exp15_phobert_phoner_word/best_model.pt` | PhoNER_COVID19 (Word) | 93,81% | 89,05% |
| `xlmr_phoner_syllable` | `outputs/checkpoints/pretrained/exp17_xlmr_phoner_syllable/best_model.pt` | PhoNER_COVID19 (Syllable) | **94,11%** | **91,45%** |

> **Lưu ý quan trọng về Git:** Toàn bộ tệp `.pt` (tổng 9,89 GB cho 12 checkpoint cục bộ) đều nằm trong `.gitignore` theo quy ước nhóm để tránh làm phình kho Git. Khi bàn giao cho TV3 tích hợp `demo/app.py`, TV2 sẽ chuyển giao tối thiểu 2--4 thư mục checkpoint chính (`exp10_phobert_pooling_concat4`, `exp17_xlmr_phoner_syllable`, và tùy chọn `exp15_phobert_phoner_word`, `exp02_xlmr_baseline` kèm tệp tokenizer trong cùng thư mục) qua Google Drive / thư mục chia sẻ của nhóm.

### Nạp Checkpoint bằng Code Python
```python
from src.models.pretrained.predictor import PLMPredictor, PRESET_CHECKPOINTS

# Khởi tạo 1 lần duy nhất khi khởi động ứng dụng (tự chọn CUDA hoặc fallback CPU)
predictor = PLMPredictor(checkpoint_path=PRESET_CHECKPOINTS["phobert_phoner_word"])
# hoặc theo preset tên ngắn:
predictor_xlmr = PLMPredictor.from_preset("xlmr_phoner_syllable")
```

---

## 8. Cách Gọi `predict()` (Cho Thành viên 3 Tích hợp Demo)

Giao diện `src/models/pretrained/predictor.py` đồng bộ hoàn toàn với `src/models/bilstm_crf/predictor.py` của Thành viên 1:

### Cách 1: Dùng đối tượng `PLMPredictor` (Khuyên dùng trong Streamlit/Gradio kèm `@st.cache_resource`)
```python
from src.models.pretrained.predictor import PLMPredictor

predictor = PLMPredictor.from_preset("xlmr_phoner_syllable")
entities = predictor.predict(
    "Bệnh nhân 448 là thực tập sinh tại Bệnh viện Đà Nẵng từ ngày 22/6 đến 17/7."
)
# Kết quả (List[Dict]):
# [
#   {"text": "448", "type": "PATIENT_ID", "start": 10, "end": 13},
#   {"text": "thực tập sinh", "type": "JOB", "start": 17, "end": 30},
#   {"text": "Bệnh viện Đà Nẵng", "type": "LOCATION", "start": 35, "end": 52},
#   {"text": "22/6", "type": "DATE", "start": 61, "end": 65},
#   {"text": "17/7", "type": "DATE", "start": 70, "end": 74},
# ]
```

### Cách 2: Gọi hàm cấp module có bộ đệm tự động (tương đương `bilstm_crf.predictor.predict`)
```python
from src.models.pretrained.predictor import predict

entities = predict(
    "Bệnh nhân 448 là thực tập sinh tại Bệnh viện Đà Nẵng.",
    preset="phobert_phoner_word",  # hoặc truyền checkpoint_path="..."
)
```

### Cách 3: Lấy chi tiết cả tokens & chuỗi nhãn BIO (`predict_detailed`)
```python
detail = predictor.predict_detailed("Ban biên tập Tuổi Trẻ cử phóng viên Uyên Ly sang Mỹ.")
# detail gồm các khóa: "sentence", "text", "tokens", "tags", "entities", "metadata"
```

Xem ví dụ chạy thực tế tại `examples/examples_predictor_demo.py`.

---

## 9. Vị trí các Đầu ra & Kết quả

| Loại đầu ra | Đường dẫn | Ghi chú |
| :--- | :--- | :--- |
| **Dự đoán chính thức (VLSP best)** | `outputs/predictions/pretrained_test.jsonl` | 1.872 câu, 94,74% Micro-F1 / 91,14% Macro-F1 |
| **Dự đoán 12 thí nghiệm TV2** | `outputs/predictions/exp{01..18}_*_test.jsonl` | Đã commit đầy đủ (mỗi tệp < 2 MB) |
| **Bảng metrics từng thí nghiệm** | `outputs/tables/exp*_test_metrics.json`, `official_pretrained_test_metrics.json` | Nguồn chân lý định lượng |
| **Bảng tổng hợp Word vs Syllable** | `outputs/tables/granularity_comparison_summary.json`, `granularity_comparison_{vlsp,phoner}.tex` | Gồm Paired Bootstrap & thống kê fertility |
| **Nhật ký huấn luyện & VRAM** | `outputs/logs/exp*/{config.json,metrics.jsonl,summary.json}` | Ghi nhận đầy đủ tham số, thời gian, VRAM |
| **Biểu đồ hội tụ & đối chứng** | `outputs/figures/training_convergence.png`, `granularity_{f1_comparison,runtime_memory,sequence_length}.png`, `cross_model_per_entity_phoner.png` | Ảnh 300 DPI |
| **Bản đồ chú ý (Attention Maps)** | `outputs/figures/attention/*.png` (9 ảnh) + `outputs/tables/attention_analysis_summary.json` | 300 DPI, đặt tên chuẩn model/layer/head/ID |
| **Phần báo cáo ACL LaTeX (TV2)** | `report/acl_latex/sections/{03_method,04_experiments,05_analysis}.tex`, `report/acl_latex/references.bib` | Đã kiểm định 144/144 số liệu & XeLaTeX |
| **Checkpoints (cục bộ, ngoài Git)** | `outputs/checkpoints/pretrained/exp*/best_model.pt` | 12 thư mục (tổng ~9,89 GB) |

---

## 10. Các Dependency Cần Thành viên Khác Phối hợp

1. **Từ Thành viên 3 (Tích hợp Demo & Ghép báo cáo cuối):**
   - Tích hợp `PLMPredictor` (`src/models/pretrained/predictor.py`) vào `demo/app.py` cùng `BiLSTMCRFPredictor` (TV1) và nhánh LLM (TV3).
   - Bổ sung mục **Phân tích Lỗi Chéo Ba Nhánh** tại vị trí giữ chỗ cuối `report/acl_latex/sections/05_analysis.tex`.
   - Bỏ comment dòng `% \input{sections/05_analysis}` trong `report/acl_latex/main.tex` và biên dịch bản cuối trên Overleaf (`Compiler -> XeLaTeX`) cùng hai tệp `acl.sty` và `acl_natbib.bst`.
   - Thống nhất thư mục lưu trữ chia sẻ (Google Drive / HuggingFace) để đặt các tệp checkpoint `.pt` lớn phục vụ chạy demo.
2. **Từ Thành viên 1 (Dữ liệu PhoNER & Thống nhất giao diện):**
   - Không còn dependency chặn: dữ liệu `data/processed/phoner_covid19/` và `src/models/bilstm_crf/predictor.py` đã đồng bộ hoàn toàn.

---

## 11. Những Hạn chế Còn Tồn tại (Ghi nhận Trung thực)

1. **Kích thước checkpoint lớn ngoài Git:** Các tệp `best_model.pt` của PhoBERT (~264 MB--1,58 GB tùy có lưu optimizer state hay không) và XLM-R (~543 MB--3,25 GB) không đưa vào Git; người chạy lại trên máy mới cần tải checkpoint từ kho chia sẻ của nhóm hoặc huấn luyện lại qua `scripts/reproduce_tv2_pretrained.sh --mode train`.
2. **Chênh lệch 1 token đơn lẻ do độ chính xác FP16/FP32 ở `exp10`:** Tệp dự đoán chính thức `outputs/predictions/pretrained_test.jsonl` (tạo bởi `evaluate.py` ở FP32) đạt **94,74% Micro-F1** (khớp 100% khi tái chạy checkpoint `exp10`), trong khi tệp `exp10_phobert_pooling_concat4_test.jsonl` xuất cuối pha train lệch đúng 1 token ranh giới (`vlsp_word_test_00477`, `mặt_đường`: `O` vs `B-LOC`, 94,68%). Khi đối chiếu chính thức, luôn dùng `outputs/predictions/pretrained_test.jsonl` (đã đối chứng tái lập 100%).
3. **Phụ thuộc VnCoreNLP (Java) cho văn bản thô ở chế độ Word:** Khi đưa văn bản tiếng Việt chưa tách từ vào `PLMPredictor` ở chế độ PhoBERT `word`, kết quả tối ưu nhất yêu cầu `py_vncorenlp` + Java; nếu môi trường demo không có Java, `PLMPredictor` tự chuyển sang tách token cơ bản (không crash, nhưng độ chính xác PhoBERT trên câu có nhiều từ ghép sẽ giảm ~1--1,5% tương tự hiệu ứng mức âm tiết).
4. **Chi phí tài nguyên của XLM-RoBERTa:** Huấn luyện XLM-R tiêu tốn 7,25--10,56 GB VRAM và 25--60 phút/lượt trên RTX 4060 Laptop (gấp 3,5--4,9 lần PhoBERT); suy luận câu đơn trên CPU mất ~0,3--0,8 giây/câu.
5. **Các YAML mở rộng chưa chạy hết:** Trong 18 tệp tại `configs/experiments/`, 12 cấu hình trọng tâm phục vụ báo cáo (`exp01`, `exp02`, `exp03`, `exp05`, `exp08`, `exp10`, `exp13`--`exp18`) đã được huấn luyện và đánh giá đầy đủ; 6 cấu hình phụ (`exp04`, `exp06`, `exp07`, `exp09`, `exp11`, `exp12`) được giữ sẵn dưới dạng YAML cấu hình mở rộng nhưng không đưa vào báo cáo.
6. **Ghi nhận dọn dẹp mã nhẹ (không ảnh hưởng chức năng):** Một vài import dư chưa dùng (`os`, `sys`, `Optional`...) và vài hàm `main()` chưa có docstring ở các tệp script phụ; `scripts/export_comparison_tables.py` giữ bảng tĩnh cũ cho `runtime_s` của `exp01`/`exp08` (báo cáo LaTeX đã lấy trực tiếp từ nguồn chân lý `outputs/logs/exp*/summary.json`).
