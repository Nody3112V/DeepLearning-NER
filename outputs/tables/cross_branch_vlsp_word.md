# Phân tích lỗi chéo ba nhánh — phạm vi `vlsp_word`

1872 câu kiểm thử VLSP 2016 (mức từ), 1804 thực thể vàng. Chấm điểm bằng `src.common.metrics`.

## Chỉ số tổng

| Mô hình | P | R | Micro-F1 | Macro-F1 | Tổng lỗi | Sai biên | Nhầm loại | Sai biên + loại | Bỏ sót | Thừa |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | 91.57 | 92.07 | 91.82 | 87.54 | 191 | 55 | 33 | 20 | 38 | 45 |
| PhoBERT | 93.74 | 94.68 | 94.21 | 89.76 | 133 | 47 | 24 | 10 | 19 | 33 |
| XLM-R | 92.02 | 93.90 | 92.95 | 88.53 | 171 | 62 | 25 | 10 | 24 | 50 |

## F1 theo loại thực thể

| Loại | BiLSTM-CRF | PhoBERT | XLM-R |
| :--- | ---: | ---: | ---: |
| LOC | 90.51 | 93.47 | 91.67 |
| MISC | 90.62 | 86.57 | 87.88 |
| ORG | 72.38 | 81.35 | 77.20 |
| PER | 96.65 | 97.65 | 97.35 |

## Mức độ đồng thuận

* Cả 3 mô hình đều đúng: 1610 / 1804
* Không mô hình nào đúng: 57
* Oracle recall (đúng ở ít nhất một mô hình): 96.84%
* Chỉ BiLSTM-CRF đúng: 7
* Chỉ PhoBERT đúng: 22
* Chỉ XLM-R đúng: 12

## Kiểm định bootstrap ghép cặp (Micro-F1 của B − A)

| A | B | Δ (điểm %) | 95% CI | P(B không tốt hơn) |
| :--- | :--- | ---: | :--- | ---: |
| BiLSTM-CRF | PhoBERT | +2.39 | [+1.32, +3.49] | 0.000 |
| BiLSTM-CRF | XLM-R | +1.13 | [-0.02, +2.28] | 0.029 |
| PhoBERT | XLM-R | -1.26 | [-2.21, -0.30] | 0.994 |

## Cặp nhầm lẫn thường gặp nhất (vàng → dự đoán)

* **BiLSTM-CRF**: ORG→LOC (19), LOC→O (18), O→LOC (17), LOC→ORG (16), O→ORG (14), ORG→O (14)
* **PhoBERT**: O→ORG (15), LOC→ORG (11), ORG→LOC (9), LOC→O (9), O→PER (8), O→LOC (7)
* **XLM-R**: O→ORG (18), O→LOC (15), O→PER (14), ORG→LOC (12), LOC→ORG (11), LOC→O (11)

## Thực thể mà mọi mô hình đều sai

* `vlsp_word_test_00989` — **Trường Nông_lâm_súc** (LOC): SV kéo vào Trường Nông_lâm_súc phòng_thủ .
  * BiLSTM-CRF: Sai biên + loại; dự đoán: Trường Nông_lâm_súc phòng_thủ (ORG)
  * PhoBERT: Nhầm loại; dự đoán: Trường Nông_lâm_súc (ORG)
  * XLM-R: Nhầm loại; dự đoán: Trường Nông_lâm_súc (ORG)
* `vlsp_word_test_00760` — **Cao_Thắng** (ORG): Ngày 10-3-1970 , học_sinh Cao_Thắng tổ_chức cuộc bãi_khoá đầu_tiên của phong_trào năm 1970 .
  * BiLSTM-CRF: Nhầm loại; dự đoán: Cao_Thắng (LOC)
  * PhoBERT: Nhầm loại; dự đoán: Cao_Thắng (LOC)
  * XLM-R: Nhầm loại; dự đoán: Cao_Thắng (LOC)
* `vlsp_word_test_00232` — **Mạnh** (PER): Tao là Mạnh " Quảng_Ninh " ở Berlin với mày đây mà ... " .
  * BiLSTM-CRF: Sai biên; dự đoán: Mạnh " Quảng_Ninh (PER)
  * PhoBERT: Sai biên; dự đoán: Mạnh " Quảng_Ninh " (PER)
  * XLM-R: Sai biên; dự đoán: Mạnh " (PER)
* `vlsp_word_test_00741` — **Nhật** (MISC): " Nhật_Bản đã phát_triển , người Nhật bắt_đầu chê những công_việc dơ_bẩn , nguy_hiểm và nặng_nhọc " .
  * BiLSTM-CRF: Sai biên; dự đoán: người Nhật (MISC)
  * PhoBERT: Sai biên; dự đoán: người Nhật (MISC)
  * XLM-R: Sai biên; dự đoán: người Nhật (MISC)
* `vlsp_word_test_00069` — **quận 1** (ORG): Cùng các đồng_đẳng_viên ( ĐĐV ) quận 1 , chúng_tôi đến khu công_viên 30-4 ( TP. HCM ) .
  * BiLSTM-CRF: Nhầm loại; dự đoán: quận 1 (LOC)
  * PhoBERT: Nhầm loại; dự đoán: quận 1 (LOC)
  * XLM-R: Nhầm loại; dự đoán: quận 1 (LOC)
* `vlsp_word_test_01624` — **lộ 887** (LOC): Tháng 12-1988 , đường lộ 887 hoàn_thành , được nghiệm_thu đúng tiêu_chuẩn , bàn_giao và đưa vào sử_dụng .
  * BiLSTM-CRF: Sai biên; dự đoán: đường lộ 887 (LOC)
  * PhoBERT: Sai biên; dự đoán: đường lộ 887 (LOC)
  * XLM-R: Sai biên; dự đoán: đường lộ 887 (LOC)
* `vlsp_word_test_00139` — **Thuỳ ( Trâm )** (PER): “ ... Khi rời Hà_Nội để dấn_thân vào cuộc_chiến , Thuỳ ( Trâm ) chưa biết chiến_tranh là thế_nào .
  * BiLSTM-CRF: Sai biên; dự đoán: Thuỳ (PER)
  * PhoBERT: Sai biên; dự đoán: Thuỳ (PER)
  * XLM-R: Sai biên; dự đoán: Thuỳ (PER)
