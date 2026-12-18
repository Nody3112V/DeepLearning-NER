# Mức trùng lặp lỗi giữa các nhánh

## `subset100`: 100 câu, 360 thực thể

| A | B | A sai | B sai | Cùng sai | Kỳ vọng nếu độc lập | Tỷ số | Tỷ số phân tầng | Jaccard | Cùng đáp án sai | Dự đoán sai chung | Jaccard dự đoán sai |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | PhoBERT | 22 | 10 | 6 | 0.6 | 9.8 | 1.3 | 0.231 | 3 | 2 | 0.071 |
| BiLSTM-CRF | XLM-R | 22 | 13 | 7 | 0.8 | 8.8 | 1.5 | 0.250 | 4 | 5 | 0.172 |
| BiLSTM-CRF | LLM-0shot | 22 | 31 | 7 | 1.9 | 3.7 | 1.7 | 0.152 | 3 | 5 | 0.068 |
| BiLSTM-CRF | LLM-10shot-BM25 | 22 | 22 | 10 | 1.3 | 7.4 | 1.9 | 0.294 | 5 | 3 | 0.070 |
| PhoBERT | XLM-R | 10 | 13 | 9 | 0.4 | 24.9 | 2.4 | 0.643 | 5 | 5 | 0.172 |
| PhoBERT | LLM-0shot | 10 | 31 | 4 | 0.9 | 4.6 | 2.9 | 0.108 | 1 | 3 | 0.040 |
| PhoBERT | LLM-10shot-BM25 | 10 | 22 | 6 | 0.6 | 9.8 | 2.4 | 0.231 | 3 | 3 | 0.070 |
| XLM-R | LLM-0shot | 13 | 31 | 7 | 1.1 | 6.3 | 2.9 | 0.189 | 1 | 4 | 0.051 |
| XLM-R | LLM-10shot-BM25 | 13 | 22 | 9 | 0.8 | 11.3 | 2.8 | 0.346 | 4 | 5 | 0.111 |
| LLM-0shot | LLM-10shot-BM25 | 31 | 22 | 15 | 1.9 | 7.9 | 2.6 | 0.395 | 9 | 21 | 0.288 |

Số thực thể theo số mô hình sai: {'0': 308, '1': 29, '2': 9, '3': 7, '4': 5, '5': 2}

Bỏ phiếu (BiLSTM-CRF, PhoBERT, XLM-R, LLM-0shot, LLM-10shot-BM25): P 98.02, R 96.11, F1 97.05; tốt nhất đơn lẻ PhoBERT 96.55; Δ +0.50, CI95 [-0.46, 1.58], p 0.176

| Mô hình | Thiếu | Dư | Lệch | Mảnh tách |
| :--- | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | 5 | 3 | 0 | 1 |
| PhoBERT | 5 | 0 | 0 | 3 |
| XLM-R | 7 | 0 | 0 | 5 |
| LLM-0shot | 20 | 2 | 0 | 4 |
| LLM-10shot-BM25 | 6 | 2 | 1 | 3 |

| Nhóm | n | BiLSTM-CRF | PhoBERT | XLM-R | LLM-0shot | LLM-10shot-BM25 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| length 1 | 177 | 97.74 | 98.87 | 98.87 | 98.31 | 99.44 |
| length 2 | 82 | 93.90 | 96.34 | 93.90 | 82.93 | 90.24 |
| length 3-4 | 74 | 90.54 | 93.24 | 93.24 | 90.54 | 87.84 |
| length 5+ | 27 | 77.78 | 100.00 | 96.30 | 74.07 | 85.19 |
| seen same_type | 270 | 97.41 | 99.26 | 98.89 | 94.44 | 97.41 |
| seen unseen | 90 | 83.33 | 91.11 | 88.89 | 82.22 | 83.33 |

Mọi mô hình cùng sai: 2 (3.8% số thực thể có ít nhất một mô hình sai); cùng một đáp án sai: 0 {}

Theo loại: {'PATIENT_ID': {'n': 1, 'support': 49}, 'LOCATION': {'n': 1, 'support': 151}}

Trong train: {'same_type': 1, 'unseen': 1}

Cặp cùng đáp án: []

## `full`: 3000 câu, 11735 thực thể

| A | B | A sai | B sai | Cùng sai | Kỳ vọng nếu độc lập | Tỷ số | Tỷ số phân tầng | Jaccard | Cùng đáp án sai | Dự đoán sai chung | Jaccard dự đoán sai |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | PhoBERT | 869 | 599 | 418 | 44.4 | 9.4 | 2.0 | 0.398 | 285 | 317 | 0.243 |
| BiLSTM-CRF | XLM-R | 869 | 623 | 454 | 46.1 | 9.8 | 2.2 | 0.437 | 324 | 331 | 0.265 |
| PhoBERT | XLM-R | 599 | 623 | 442 | 31.8 | 13.9 | 2.6 | 0.567 | 330 | 427 | 0.335 |

Số thực thể theo số mô hình sai: {'0': 10600, '1': 537, '2': 240, '3': 358}

Bỏ phiếu (BiLSTM-CRF, PhoBERT, XLM-R): P 95.40, R 94.90, F1 95.15; tốt nhất đơn lẻ XLM-R 93.86; Δ +1.29, CI95 [1.02, 1.56], p 0.0

| Mô hình | Thiếu | Dư | Lệch | Mảnh tách |
| :--- | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | 168 | 110 | 4 | 51 |
| PhoBERT | 258 | 74 | 1 | 177 |
| XLM-R | 240 | 64 | 2 | 140 |

| Nhóm | n | BiLSTM-CRF | PhoBERT | XLM-R |
| :--- | ---: | ---: | ---: | ---: |
| length 1 | 6353 | 95.84 | 97.95 | 97.78 |
| length 2 | 2672 | 91.88 | 92.85 | 92.74 |
| length 3-4 | 2162 | 88.67 | 92.09 | 92.14 |
| length 5+ | 548 | 73.91 | 80.47 | 78.47 |
| seen same_type | 9192 | 96.85 | 97.89 | 97.91 |
| seen other_type | 54 | 48.15 | 51.85 | 51.85 |
| seen unseen | 2489 | 77.86 | 84.77 | 83.73 |

Mọi mô hình cùng sai: 358 (31.5% số thực thể có ít nhất một mô hình sai); cùng một đáp án sai: 236 {'missed': 78, 'type': 45, 'boundary': 107, 'boundary_type': 6}

Theo loại: {'LOCATION': {'n': 125, 'support': 4441}, 'SYMPTOM_AND_DISEASE': {'n': 78, 'support': 1136}, 'ORGANIZATION': {'n': 55, 'support': 771}, 'JOB': {'n': 35, 'support': 173}, 'PATIENT_ID': {'n': 27, 'support': 2005}, 'AGE': {'n': 13, 'support': 582}, 'DATE': {'n': 10, 'support': 1654}, 'NAME': {'n': 10, 'support': 318}, 'TRANSPORTATION': {'n': 3, 'support': 193}, 'GENDER': {'n': 2, 'support': 462}}

Trong train: {'same_type': 97, 'unseen': 237, 'other_type': 24}

Cặp cùng đáp án: [{'gold': 'LOCATION', 'pred': 'LOCATION', 'n': 54}, {'gold': 'SYMPTOM_AND_DISEASE', 'pred': 'SYMPTOM_AND_DISEASE', 'n': 27}, {'gold': 'ORGANIZATION', 'pred': 'LOCATION', 'n': 26}, {'gold': 'LOCATION', 'pred': 'O', 'n': 21}, {'gold': 'PATIENT_ID', 'pred': 'PATIENT_ID', 'n': 20}, {'gold': 'SYMPTOM_AND_DISEASE', 'pred': 'O', 'n': 20}, {'gold': 'JOB', 'pred': 'O', 'n': 19}, {'gold': 'LOCATION', 'pred': 'ORGANIZATION', 'n': 7}]

## `vlsp_word`: 1872 câu, 1804 thực thể

| A | B | A sai | B sai | Cùng sai | Kỳ vọng nếu độc lập | Tỷ số | Tỷ số phân tầng | Jaccard | Cùng đáp án sai | Dự đoán sai chung | Jaccard dự đoán sai |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | PhoBERT | 143 | 96 | 69 | 7.6 | 9.1 | 2.9 | 0.406 | 50 | 48 | 0.219 |
| BiLSTM-CRF | XLM-R | 143 | 110 | 79 | 8.7 | 9.1 | 3.1 | 0.454 | 57 | 61 | 0.255 |
| PhoBERT | XLM-R | 96 | 110 | 64 | 5.9 | 10.9 | 3.5 | 0.451 | 51 | 54 | 0.261 |

Số thực thể theo số mô hình sai: {'0': 1610, '1': 96, '2': 41, '3': 57}

Bỏ phiếu (BiLSTM-CRF, PhoBERT, XLM-R): P 95.04, R 94.57, F1 94.80; tốt nhất đơn lẻ PhoBERT 94.21; Δ +0.60, CI95 [-0.09, 1.33], p 0.046

| Mô hình | Thiếu | Dư | Lệch | Mảnh tách |
| :--- | ---: | ---: | ---: | ---: |
| BiLSTM-CRF | 18 | 31 | 3 | 3 |
| PhoBERT | 17 | 26 | 0 | 4 |
| XLM-R | 20 | 31 | 0 | 11 |

| Nhóm | n | BiLSTM-CRF | PhoBERT | XLM-R |
| :--- | ---: | ---: | ---: | ---: |
| length 1 | 1129 | 94.33 | 95.13 | 94.95 |
| length 2 | 415 | 88.67 | 93.73 | 91.81 |
| length 3-4 | 236 | 89.41 | 94.49 | 93.22 |
| length 5+ | 24 | 70.83 | 91.67 | 87.50 |
| seen same_type | 1364 | 95.82 | 96.77 | 96.55 |
| seen other_type | 3 | 33.33 | 33.33 | 33.33 |
| seen unseen | 437 | 80.78 | 88.56 | 86.04 |

Mọi mô hình cùng sai: 57 (29.4% số thực thể có ít nhất một mô hình sai); cùng một đáp án sai: 38 {'type': 7, 'boundary': 16, 'boundary_type': 4, 'missed': 11}

Theo loại: {'LOC': {'n': 33, 'support': 770}, 'ORG': {'n': 16, 'support': 159}, 'PER': {'n': 7, 'support': 845}, 'MISC': {'n': 1, 'support': 30}}

Trong train: {'other_type': 2, 'same_type': 19, 'unseen': 36}

Cặp cùng đáp án: [{'gold': 'LOC', 'pred': 'LOC', 'n': 10}, {'gold': 'LOC', 'pred': 'O', 'n': 6}, {'gold': 'ORG', 'pred': 'LOC', 'n': 4}, {'gold': 'LOC', 'pred': 'ORG', 'n': 4}, {'gold': 'PER', 'pred': 'PER', 'n': 3}, {'gold': 'ORG', 'pred': 'O', 'n': 3}, {'gold': 'ORG', 'pred': 'ORG', 'n': 2}, {'gold': 'PER', 'pred': 'O', 'n': 2}]

## `vlsp_phobert_runs`: 1872 câu, 1804 thực thể

| A | B | A sai | B sai | Cùng sai | Kỳ vọng nếu độc lập | Tỷ số | Tỷ số phân tầng | Jaccard | Cùng đáp án sai | Dự đoán sai chung | Jaccard dự đoán sai |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PhoBERT | PhoBERT-freeze-emb | 96 | 100 | 84 | 5.3 | 15.8 | 5.0 | 0.750 | 77 | 87 | 0.596 |
| PhoBERT | PhoBERT-cosine | 96 | 101 | 84 | 5.4 | 15.6 | 5.0 | 0.743 | 80 | 89 | 0.659 |
| PhoBERT | PhoBERT-concat4 | 96 | 84 | 68 | 4.5 | 15.2 | 4.5 | 0.607 | 61 | 71 | 0.473 |
| PhoBERT-freeze-emb | PhoBERT-cosine | 100 | 101 | 89 | 5.6 | 15.9 | 5.1 | 0.795 | 80 | 85 | 0.590 |
| PhoBERT-freeze-emb | PhoBERT-concat4 | 100 | 84 | 73 | 4.7 | 15.7 | 4.8 | 0.658 | 64 | 74 | 0.487 |
| PhoBERT-cosine | PhoBERT-concat4 | 101 | 84 | 72 | 4.7 | 15.3 | 4.7 | 0.637 | 60 | 66 | 0.437 |

Số thực thể theo số mô hình sai: {'0': 1676, '1': 27, '2': 14, '3': 22, '4': 65}

Bỏ phiếu (PhoBERT, PhoBERT-freeze-emb, PhoBERT-cosine, PhoBERT-concat4): P 94.98, R 94.40, F1 94.69; tốt nhất đơn lẻ PhoBERT-concat4 94.74; Δ -0.05, CI95 [-0.68, 0.55], p 0.552

| Mô hình | Thiếu | Dư | Lệch | Mảnh tách |
| :--- | ---: | ---: | ---: | ---: |
| PhoBERT | 17 | 26 | 0 | 4 |
| PhoBERT-freeze-emb | 14 | 28 | 0 | 8 |
| PhoBERT-cosine | 19 | 27 | 0 | 6 |
| PhoBERT-concat4 | 12 | 23 | 0 | 10 |

| Nhóm | n | PhoBERT | PhoBERT-freeze-emb | PhoBERT-cosine | PhoBERT-concat4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| length 1 | 1129 | 95.13 | 94.86 | 94.95 | 95.84 |
| length 2 | 415 | 93.73 | 93.49 | 93.49 | 94.94 |
| length 3-4 | 236 | 94.49 | 94.49 | 94.07 | 94.07 |
| length 5+ | 24 | 91.67 | 91.67 | 87.50 | 91.67 |
| seen same_type | 1364 | 96.77 | 96.48 | 96.55 | 97.21 |
| seen other_type | 3 | 33.33 | 33.33 | 33.33 | 33.33 |
| seen unseen | 437 | 88.56 | 88.56 | 88.10 | 89.93 |

Mọi mô hình cùng sai: 65 (50.8% số thực thể có ít nhất một mô hình sai); cùng một đáp án sai: 53 {'type': 11, 'boundary': 23, 'boundary_type': 8, 'missed': 11}

Theo loại: {'LOC': {'n': 36, 'support': 770}, 'ORG': {'n': 20, 'support': 159}, 'PER': {'n': 8, 'support': 845}, 'MISC': {'n': 1, 'support': 30}}

Trong train: {'other_type': 2, 'same_type': 28, 'unseen': 35}

Cặp cùng đáp án: [{'gold': 'LOC', 'pred': 'LOC', 'n': 13}, {'gold': 'ORG', 'pred': 'LOC', 'n': 7}, {'gold': 'LOC', 'pred': 'ORG', 'n': 6}, {'gold': 'LOC', 'pred': 'O', 'n': 6}, {'gold': 'PER', 'pred': 'PER', 'n': 5}, {'gold': 'ORG', 'pred': 'O', 'n': 4}, {'gold': 'ORG', 'pred': 'ORG', 'n': 4}, {'gold': 'LOC', 'pred': 'MISC', 'n': 3}]
