# Phân tích lỗi chéo ba nhánh — phạm vi `full`

3000 câu kiểm thử PhoNER_COVID19 (mức từ), 11735 thực thể vàng. Chấm điểm bằng `src.common.metrics`.

## Chỉ số tổng

| Mô hình | P | R | Micro-F1 | Macro-F1 | Tổng lỗi | Sai biên | Nhầm loại | Sai biên + loại | Bỏ sót | Thừa |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | 93.55 | 92.59 | 93.07 | 89.70 | 1166 | 333 | 129 | 41 | 417 | 246 |
| PhoBERT | 92.75 | 94.90 | 93.81 | 89.05 | 1035 | 510 | 78 | 24 | 164 | 259 |
| XLM-R | 93.05 | 94.69 | 93.86 | 91.04 | 1020 | 446 | 88 | 39 | 190 | 257 |

## F1 theo loại thực thể

| Loại | BiLSTM-CRF | PhoBERT | XLM-R |
| :--- | ---: | ---: | ---: |
| AGE | 95.96 | 95.75 | 96.31 |
| DATE | 98.62 | 98.74 | 98.77 |
| GENDER | 94.89 | 96.50 | 96.92 |
| JOB | 62.12 | 50.27 | 65.96 |
| LOCATION | 92.99 | 94.66 | 94.03 |
| NAME | 91.45 | 89.43 | 90.09 |
| ORGANIZATION | 85.62 | 87.18 | 85.57 |
| PATIENT_ID | 97.75 | 97.66 | 97.81 |
| SYMPTOM_AND_DISEASE | 83.42 | 87.46 | 87.51 |
| TRANSPORTATION | 94.24 | 92.86 | 97.40 |

## Mức độ đồng thuận

* Cả 3 mô hình đều đúng: 10600 / 11735
* Không mô hình nào đúng: 358
* Oracle recall (đúng ở ít nhất một mô hình): 96.95%
* Chỉ BiLSTM-CRF đúng: 84
* Chỉ PhoBERT đúng: 96
* Chỉ XLM-R đúng: 60

## Kiểm định bootstrap ghép cặp (Micro-F1 của B − A)

| A | B | Δ (điểm %) | 95% CI | P(B không tốt hơn) |
| :--- | :--- | ---: | :--- | ---: |
| BiLSTM-CRF | PhoBERT | +0.74 | [+0.26, +1.15] | 0.002 |
| BiLSTM-CRF | XLM-R | +0.79 | [+0.37, +1.16] | 0.000 |
| PhoBERT | XLM-R | +0.05 | [-0.34, +0.46] | 0.411 |

## Cặp nhầm lẫn thường gặp nhất (vàng → dự đoán)

* **BiLSTM-CRF**: SYMPTOM_AND_DISEASE→O (156), ORGANIZATION→LOCATION (88), LOCATION→O (74), O→LOCATION (72), JOB→O (71), O→SYMPTOM_AND_DISEASE (40)
* **PhoBERT**: O→SYMPTOM_AND_DISEASE (52), ORGANIZATION→LOCATION (48), O→LOCATION (47), SYMPTOM_AND_DISEASE→O (41), LOCATION→O (39), JOB→O (33)
* **XLM-R**: LOCATION→O (53), O→JOB (51), SYMPTOM_AND_DISEASE→O (51), LOCATION→ORGANIZATION (48), O→LOCATION (47), O→SYMPTOM_AND_DISEASE (46)

## Thực thể mà mọi mô hình đều sai

* `phoner_word_test_00516` — **kế_toán** (JOB): Chị NH . là kế_toán đang làm_việc tại Công_ty Bảo_Châu .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Bỏ sót; dự đoán: —
  * XLM-R: Bỏ sót; dự đoán: —
* `phoner_word_test_00690` — **khoa y_học cổ_truyền , Bệnh_viện Đà_Nẵng** (ORGANIZATION): Bệnh_nhân này là nhân_viên khoa y_học cổ_truyền , Bệnh_viện Đà_Nẵng .
  * BiLSTM-CRF: Nhầm loại; dự đoán: khoa y_học cổ_truyền , Bệnh_viện Đà_Nẵng (LOCATION)
  * PhoBERT: Nhầm loại; dự đoán: khoa y_học cổ_truyền , Bệnh_viện Đà_Nẵng (LOCATION)
  * XLM-R: Nhầm loại; dự đoán: khoa y_học cổ_truyền , Bệnh_viện Đà_Nẵng (LOCATION)
* `phoner_word_test_01115` — **Nhà_máy Thép_Hoà_Phát_Dung Quất** (ORGANIZATION): Bệnh_nhân 370 làm_việc tại Nhà_máy Thép_Hoà_Phát_Dung Quất , huyện Bình_Sơn .
  * BiLSTM-CRF: Nhầm loại; dự đoán: Nhà_máy Thép_Hoà_Phát_Dung Quất (LOCATION)
  * PhoBERT: Nhầm loại; dự đoán: Nhà_máy Thép_Hoà_Phát_Dung Quất (LOCATION)
  * XLM-R: Nhầm loại; dự đoán: Nhà_máy Thép_Hoà_Phát_Dung Quất (LOCATION)
* `phoner_word_test_01411` — **bar Buddha** (LOCATION): Ngày 14 - 3 ông có đến quán bar Buddha .
  * BiLSTM-CRF: Sai biên; dự đoán: quán bar Buddha (LOCATION)
  * PhoBERT: Sai biên; dự đoán: quán bar Buddha (LOCATION)
  * XLM-R: Sai biên; dự đoán: quán bar Buddha (LOCATION)
* `phoner_word_test_00092` — **Vũng_Tàu** (LOCATION): Ngày 30/5 , anh từ Malaysia nhập_cảnh tại cảng Vũng_Tàu , cách_ly tập_trung ngay .
  * BiLSTM-CRF: Sai biên; dự đoán: cảng Vũng_Tàu (LOCATION)
  * PhoBERT: Sai biên; dự đoán: cảng Vũng_Tàu (LOCATION)
  * XLM-R: Sai biên; dự đoán: cảng Vũng_Tàu (LOCATION)
* `phoner_word_test_00184` — **cảm_thấy khó_chịu trong người** (SYMPTOM_AND_DISEASE): Bệnh_nhân được đưa đến bệnh_viện sau khi bị sốt và cảm_thấy khó_chịu trong người .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Sai biên; dự đoán: khó_chịu trong (SYMPTOM_AND_DISEASE)
  * XLM-R: Sai biên; dự đoán: khó_chịu trong người (SYMPTOM_AND_DISEASE)
* `phoner_word_test_01831` — **15** (AGE): Đây là em bé thứ 7 dưới 15 tuổi nhiễm nCoV ghi_nhận ở Việt_Nam .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Bỏ sót; dự đoán: —
  * XLM-R: Bỏ sót; dự đoán: —
* `phoner_word_test_01162` — **phổi có một vết mờ** (SYMPTOM_AND_DISEASE): Khi khám , bệnh_nhân tỉnh_táo , không sốt , chụp phổi có một vết mờ .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Bỏ sót; dự đoán: —
  * XLM-R: Bỏ sót; dự đoán: —
* `phoner_word_test_01436` — **nam** (GENDER): Trường_hợp suy thận còn lại là bệnh_nhân nam , 45 tuổi , ở huyện Hoà_Vang .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Bỏ sót; dự đoán: —
  * XLM-R: Bỏ sót; dự đoán: —
* `phoner_word_test_01436` — **45** (AGE): Trường_hợp suy thận còn lại là bệnh_nhân nam , 45 tuổi , ở huyện Hoà_Vang .
  * BiLSTM-CRF: Bỏ sót; dự đoán: —
  * PhoBERT: Bỏ sót; dự đoán: —
  * XLM-R: Bỏ sót; dự đoán: —
* `phoner_word_test_00663` — **BN 857** (PATIENT_ID): Ca bệnh 857 ( BN 857 ) : Nam ; 26 tuổi ; Duy_Xuyên , Quảng_Nam .
  * BiLSTM-CRF: Sai biên; dự đoán: 857 (PATIENT_ID)
  * PhoBERT: Sai biên; dự đoán: 857 (PATIENT_ID)
  * XLM-R: Sai biên; dự đoán: 857 (PATIENT_ID)
* `phoner_word_test_01066` — **BN 1052** (PATIENT_ID): BN 1052 - 1053 có địa_chỉ ở thị_trấn Phố Ràng , huyện Bảo_Yên , tỉnh Lào_Cai .
  * BiLSTM-CRF: Sai biên; dự đoán: 1052 (PATIENT_ID)
  * PhoBERT: Sai biên; dự đoán: 1052 (PATIENT_ID)
  * XLM-R: Sai biên; dự đoán: 1052 (PATIENT_ID)
