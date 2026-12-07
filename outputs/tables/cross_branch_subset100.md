# Phân tích lỗi chéo ba nhánh — phạm vi `subset100`

100 câu kiểm thử PhoNER_COVID19 (mức từ), 360 thực thể vàng. Chấm điểm bằng `src.common.metrics`.

## Chỉ số tổng

| Mô hình | P | R | Micro-F1 | Macro-F1 | Tổng lỗi | Sai biên | Nhầm loại | Sai biên + loại | Bỏ sót | Thừa |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | 95.75 | 93.89 | 94.81 | 93.33 | 27 | 9 | 1 | 1 | 12 | 4 |
| PhoBERT | 95.89 | 97.22 | 96.55 | 91.24 | 19 | 8 | 0 | 1 | 4 | 6 |
| XLM-R | 94.81 | 96.39 | 95.59 | 93.72 | 23 | 12 | 1 | 1 | 4 | 5 |
| LLM-0shot | 83.93 | 91.39 | 87.50 | 84.78 | 67 | 26 | 3 | 2 | 4 | 32 |
| LLM-10shot-BM25 | 91.60 | 93.89 | 92.73 | 90.45 | 39 | 12 | 3 | 2 | 8 | 14 |

## F1 theo loại thực thể

| Loại | BiLSTM-CRF | PhoBERT | XLM-R | LLM-0shot | LLM-10shot-BM25 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| AGE | 97.56 | 100.00 | 100.00 | 87.50 | 93.33 |
| DATE | 100.00 | 100.00 | 100.00 | 96.30 | 100.00 |
| GENDER | 96.77 | 100.00 | 100.00 | 90.91 | 100.00 |
| JOB | 75.00 | 60.00 | 88.89 | 57.14 | 80.00 |
| LOCATION | 93.38 | 97.69 | 95.71 | 83.93 | 91.28 |
| NAME | 92.31 | 80.00 | 80.00 | 77.78 | 82.35 |
| ORGANIZATION | 90.00 | 95.24 | 82.61 | 79.07 | 79.07 |
| PATIENT_ID | 97.96 | 97.96 | 97.96 | 98.97 | 97.96 |
| SYMPTOM_AND_DISEASE | 90.32 | 90.62 | 92.06 | 85.33 | 89.55 |
| TRANSPORTATION | 100.00 | 90.91 | 100.00 | 90.91 | 90.91 |

## Mức độ đồng thuận

* Cả 5 mô hình đều đúng: 308 / 360
* Không mô hình nào đúng: 2
* Oracle recall (đúng ở ít nhất một mô hình): 99.44%
* Chỉ BiLSTM-CRF đúng: 2
* Chỉ PhoBERT đúng: 1
* Chỉ XLM-R đúng: 0
* Chỉ LLM-0shot đúng: 2
* Chỉ LLM-10shot-BM25 đúng: 0

## Kiểm định bootstrap ghép cặp (Micro-F1 của B − A)

| A | B | Δ (điểm %) | 95% CI | P(B không tốt hơn) |
| :--- | :--- | ---: | :--- | ---: |
| BiLSTM-CRF | PhoBERT | +1.74 | [-0.47, +3.91] | 0.055 |
| BiLSTM-CRF | XLM-R | +0.78 | [-1.75, +3.08] | 0.260 |
| BiLSTM-CRF | LLM-0shot | -7.31 | [-10.94, -4.02] | 1.000 |
| BiLSTM-CRF | LLM-10shot-BM25 | -2.08 | [-4.80, +0.61] | 0.934 |
| PhoBERT | XLM-R | -0.96 | [-2.46, +0.35] | 0.924 |
| PhoBERT | LLM-0shot | -9.05 | [-12.60, -5.75] | 1.000 |
| PhoBERT | LLM-10shot-BM25 | -3.82 | [-6.72, -1.11] | 1.000 |
| XLM-R | LLM-0shot | -8.09 | [-11.62, -4.64] | 1.000 |
| XLM-R | LLM-10shot-BM25 | -2.86 | [-5.49, -0.29] | 0.981 |
| LLM-0shot | LLM-10shot-BM25 | +5.23 | [+2.29, +8.27] | 0.000 |

## Cặp nhầm lẫn thường gặp nhất (vàng → dự đoán)

* **BiLSTM-CRF**: LOCATION→O (4), SYMPTOM_AND_DISEASE→O (4), ORGANIZATION→LOCATION (1), O→PATIENT_ID (1), NAME→LOCATION (1), PATIENT_ID→O (1)
* **PhoBERT**: SYMPTOM_AND_DISEASE→O (3), O→JOB (2), O→PATIENT_ID (1), O→ORGANIZATION (1), PATIENT_ID→O (1), O→SYMPTOM_AND_DISEASE (1)
* **XLM-R**: SYMPTOM_AND_DISEASE→O (3), O→ORGANIZATION (2), LOCATION→ORGANIZATION (2), O→PATIENT_ID (1), PATIENT_ID→O (1), O→LOCATION (1)
* **LLM-0shot**: O→SYMPTOM_AND_DISEASE (10), O→JOB (6), O→AGE (5), O→NAME (4), O→ORGANIZATION (2), O→LOCATION (2)
* **LLM-10shot-BM25**: LOCATION→ORGANIZATION (4), LOCATION→O (3), O→NAME (3), O→SYMPTOM_AND_DISEASE (3), O→AGE (3), ORGANIZATION→O (2)

## Thực thể mà mọi mô hình đều sai

* `phoner_word_test_01138` — **khoang tàu Livitras** (LOCATION): Ngành y_tế Lào_Cai cũng cách_ly 3 người ở huyện Bảo_Thắng do đi chung khoang tàu Livitras với 2 bệnh_nhân người Anh .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Sai biên + loại; dự đoán: Livitras (TRANSPORTATION)
  * XLM-R: Sai biên + loại; dự đoán: tàu (ORGANIZATION)
  * LLM-0shot: Sai biên + loại; dự đoán: Livitras (TRANSPORTATION)
  * LLM-10shot-BM25: Sai biên + loại; dự đoán: Livitras (TRANSPORTATION)
* `phoner_word_test_00413` — **69** (PATIENT_ID): Đáng chú_ý trong số này có 2 bệnh_nhân nặng , gồm bệnh_nhân 19 ( Lê_Tuyết H. , 64 tuổi ) 3 lần có kết_quả âm_tính , vừa được ngưng dùng thiết_bị thay_thế chức_năng tim và phổi ngày 4 - 4 , và bệnh_nhân 69 tuổi người Anh với 3 kết_quả âm_tính .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Bỏ sót; dự đoán: —
  * XLM-R: Bỏ sót; dự đoán: —
  * LLM-0shot: Nhầm loại; dự đoán: 69 (AGE)
  * LLM-10shot-BM25: Bỏ sót; dự đoán: —
