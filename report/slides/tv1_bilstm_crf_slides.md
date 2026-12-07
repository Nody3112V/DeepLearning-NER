# Nội dung Slide Thuyết trình — Phần Thành viên 1 (~3,5 – 4 phút)

> **Phân bổ trình bày:** Mở đầu & Phát biểu bài toán → Kiến trúc BiLSTM-CRF tự cài đặt từ đầu → Kết quả Ablation, Tinh chỉnh siêu tham số, So sánh Word vs. Syllable & Phân tích lỗi Nhánh 1.

---

## Slide 1: Tiêu đề & Tổng quan Đề tài (30s)
- **Tên đề tài:** Nhận dạng Thực thể có Tên (NER) Tiếng Việt: So sánh BiLSTM-CRF, Mô hình Tiền huấn luyện và LLM Few-shot.
- **Nhóm thực hiện:**
  - Thành viên 1: Nguyễn Quang Vinh (24022490) — Nhánh BiLSTM-CRF & PhoNER\_COVID19
  - Thành viên 2: Tạ Duy Khánh (24022364) — Nhánh PhoBERT/XLM-R & VLSP 2016
  - Thành viên 3: Nguyễn Thế Hiển (24022323) — Hạ tầng chung, Nhánh LLM, Phân tích chéo & Demo
- **Mục tiêu:** Đối chiếu công bằng 3 thế hệ mô hình trên cùng giao thức Entity-level F1 (`src/common/metrics.py`) và hai bộ dữ liệu chuẩn (`PhoNER_COVID19`, `VLSP 2016`).

---

## Slide 2: Phát biểu Bài toán & Thách thức Tiếng Việt (45s)
- **Đầu vào:** Chuỗi token tiếng Việt $\mathbf{x} = (x_1, \dots, x_n)$ (mức từ hoặc mức âm tiết).
- **Đầu ra:** Chuỗi nhãn BIO hợp lệ $\hat{\mathbf{y}} \in \mathcal{Y}^n$ $\to$ tập thực thể $\{(s_k, e_k, c_k)\}$.
  - `PhoNER_COVID19`: 10 loại thực thể (21 nhãn BIO), 5.027 / 2.000 / 3.000 câu (Train / Dev / Test).
  - `VLSP 2016`: 4 loại thực thể (`PER`, `LOC`, `ORG`, `MISC`, 9 nhãn BIO), 13.486 / 1.500 / 1.872 câu.
- **3 thách thức cốt lõi:**
  1. Tiếng Việt là ngôn ngữ đơn lập: khoảng trắng tách âm tiết, không tách từ $\to$ nhập nhằng biên thực thể.
  2. Từ ngoài từ điển (OOV): tên riêng, mã bệnh nhân (`PATIENT_ID`), số hiệu chuyến bay/xe (`TRANSPORTATION`).
  3. Lệch phân bố nhãn nặng (`O` chiếm 74–94%; thực thể hiếm như `JOB`, `ORG` có rất ít mẫu).

---

## Slide 3: Kiến trúc BiLSTM-CharLSTM-CRF Tự cài đặt từ đầu (60s)
- **Hình minh họa:** Nhúng `outputs/figures/bilstm_crf_architecture.png`
- **Toàn bộ tự lập trình từ đầu trên PyTorch (không dùng thư viện CRF ngoài):**
  1. **Biểu diễn từ + ký tự (`vocab.py`, `char_encoder.py`):** Ghép `Word Emb (100d)` giữ nguyên viết hoa/thường + `Char-BiLSTM (50d × 2)` (hoặc `Char-CNN`) có che mặt nạ `<PAD>`.
  2. **Mã hóa ngữ cảnh (`model.py`):** BiLSTM 2 chiều (`256d`) dùng `pack_padded_sequence` + Input/Output Dropout (`p = 0,5`), loại bỏ hoàn toàn padding ở cả hai chiều.
  3. **Tầng Linear-chain CRF (`crf.py`):**
     - Huấn luyện: Quy hoạch động **Forward** trên miền `log-sum-exp` tính $\mathcal{L}_{\text{CRF}} = \log Z(\mathbf{x}) - s(\mathbf{x}, \mathbf{y})$.
     - Suy luận: **Viterbi** kèm ràng buộc chuyển tiếp BIO (phạt $-10^4$ cung bất hợp lệ) $\to$ giảm từ **380 lỗi BIO** (Softmax) xuống **0 lỗi**.
  - **Kiểm chứng & tài nguyên:** `tests/tests_bilstm.py` đối chiếu Forward & Viterbi khớp tuyệt đối với vét cạn; đỉnh VRAM chỉ **125–168 MB**.

---

## Slide 4: Thí nghiệm Cắt bỏ (Ablation) & Tinh chỉnh Siêu tham số (45s)
- **Bảng Ablation (PhoNER\_COVID19, Word, `seed=42`):**
  | Cấu hình | Dev F1 | Micro-F1 | Macro-F1 | $\Delta$ Micro-F1 |
  | :--- | :---: | :---: | :---: | :---: |
  | BiLSTM thuần (Softmax, không Char, không CRF) | 89,05% | 88,13% | 83,00% | — |
  | BiLSTM + Char-CNN ($d_c=50$, bỏ CRF) | 91,64% | 90,68% | 86,30% | +2,55% |
  | BiLSTM + Char-LSTM ($d_c=100$, bỏ CRF) | 91,88% | 91,01% | 87,29% | +2,88% |
  | BiLSTM + CRF (bỏ CharEncoder) | 91,70% | 90,59% | 85,23% | +2,46% |
  | BiLSTM + Char-CNN ($d_c=50$) + CRF | 93,66% | 92,79% | 88,92% | +4,66% |
  | BiLSTM + Char-CNN ($d_c=100$) + CRF | 93,52% | 92,63% | 88,81% | +4,50% |
  | **BiLSTM + Char-LSTM ($d_c=100$) + CRF (tối ưu)** | **93,67%** | **93,07%** | **89,70%** | **+4,94%** |
- **Thông điệp chính:**
  - `CharEncoder` kéo mạnh lớp OOV (`NAME`: +21,64% F1); `CRF` khóa biên thực thể dài (`ORGANIZATION`: +8,21% F1, tăng ròng +2,06% trên Char-LSTM).
  - Khi kiểm soát cùng chiều $d_c=100$, **Char-LSTM vượt Char-CNN-100 có ý nghĩa thống kê** (+0,45%, Paired Bootstrap `p = 0,008`).
  - Tinh chỉnh *one-factor-at-a-time* trên Dev chốt $\eta = 10^{-3}$, `dropout = 0,5`, $2d_h = 256$.

---

## Slide 5: So sánh Word vs. Syllable & Phân tích Lỗi Nhánh 1 (60s)
- **Hình minh họa:** Nhúng `outputs/figures/bilstm_word_vs_syllable_f1.png`
- **Mức từ vượt mức âm tiết nhưng ý nghĩa thống kê phụ thuộc chất lượng tách từ:**
  - `VLSP 2016`: Word vượt mạnh Syllable (**91,82%** vs. 89,81%, **+2,01%**, `p < 0,001`) nhờ tách từ chuẩn vàng thủ công (riêng `ORG` +5,71%).
  - `PhoNER_COVID19`: Char-Unified F1 chênh nhẹ (**93,01%** vs. 92,73%, +0,28%, `p = 0,114`, chưa có ý nghĩa thống kê) do bản mức từ chịu nhiễu tách từ tự động `RDRSegmenter`.
  - *Nguyên nhân:* Chuỗi ngắn hơn (~20%) giảm tải cho BiLSTM và ranh giới từ ghép (`Bệnh_viện`, `Bộ_Y_tế`) tạo tín hiệu biên rõ cho CRF.
- **Lỗi đặc trưng của mô hình truyền thống (không có tri thức tiền huấn luyện):**
  - Nhập nhằng ngữ cảnh `ORGANIZATION` $\leftrightarrow$ `LOCATION` chiếm **72,9%** ca nhầm nhãn có chồng lấn trên PhoNER (124/170 ca) và **66,0%** trên VLSP (vd: *Bệnh\_viện Chợ\_Rẫy* đóng vai trò chủ thể hành động).
  - Bỏ sót nhóm thực thể hiếm/OOV (`JOB` chỉ đạt 62,12%, tên riêng nước ngoài *Kim\_Ju\_Deok*).
- **Chuyển tiếp sang TV2:** Đây là động lực để sang Nhánh 2 sử dụng mô hình tiền huấn luyện ngữ cảnh sâu (**PhoBERT** & **XLM-R**).
