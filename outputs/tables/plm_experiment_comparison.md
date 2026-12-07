# Bảng Tổng Hợp Kết Quả Thực Nghiệm Pretrained PLM (VLSP 2016 Test Set)

| ID | Nhóm | Mô hình (Cấp độ) | Đóng băng | Pooling | Scheduler | Trainable (%) | VRAM (MB) | Thời gian (s) | Best Dev F1 | Test P | Test R | **Test Micro-F1** | **Test Macro-F1** |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp01_phobert_baseline` | Baseline | PhoBERT-base-v2 (word) | Full fine-tuning (0 freeze) | `last` | `linear` | 135,005,193 (100.00%) | 4482.4 | 419.5 | 94.56% | 93.74% | 94.68% | 94.21% | 89.76% |
| `exp02_xlmr_baseline` | Baseline | XLM-RoBERTa-base (syllable) | Full fine-tuning (0 freeze) | `last` | `linear` | 278,050,569 (100.00%) | 7249.5 | 1479.8 | 93.57% | 92.98% | 93.96% | 93.47% | 89.25% |
| `exp03_phobert_freeze_backbone` | Nhóm A - Freezing | PhoBERT-base-v2 (word) | Frozen backbone (Head-only) | `last` | `linear` | 6,921 (0.01%) | 1349.2 | 172.0 | 20.40% | 55.38% | 11.97% | 19.69% | 8.78% |
| `exp05_phobert_freeze_embeddings` | Nhóm A - Freezing | PhoBERT-base-v2 (word) | Freeze embeddings | `last` | `linear` | 85,651,977 (63.44%) | 4089.8 | 222.3 | 94.89% | 93.47% | 94.46% | 93.96% | 88.26% |
| `exp08_phobert_sched_cosine` | Nhóm B - Scheduler | PhoBERT-base-v2 (word) | Full fine-tuning (0 freeze) | `last` | `cosine` | 135,005,193 (100.00%) | 4482.4 | 902.9 | 94.55% | 93.93% | 94.40% | 94.17% | 89.55% |
| `exp10_phobert_pooling_concat4` | Nhóm C - Pooling | PhoBERT-base-v2 (word) | Full fine-tuning (0 freeze) | `concat_4` | `linear` | 135,025,929 (100.00%) | 4559.8 | 610.4 | 94.63% | 94.14% | 95.34% | **94.74%** | **91.14%** |

## Chi Tiết F1 Theo Từng Loại Thực Thể (Per-type Entity F1 - VLSP 2016)

| ID Thí Nghiệm | Mô hình | PER | LOC | ORG | MISC | **Micro-F1** | **Macro-F1** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp01_phobert_baseline` | PhoBERT-base-v2 (last) | 97.65% | 93.47% | 81.35% | 86.57% | **94.21%** | **89.76%** |
| `exp02_xlmr_baseline` | XLM-RoBERTa-base (last) | 97.41% | 92.59% | 77.78% | 89.23% | **93.47%** | **89.25%** |
| `exp03_phobert_freeze_backbone` | PhoBERT-base-v2 (last) | 34.85% | 0.26% | 0.00% | 0.00% | **19.69%** | **8.78%** |
| `exp05_phobert_freeze_embeddings` | PhoBERT-base-v2 (last) | 97.41% | 94.01% | 78.05% | 83.58% | **93.96%** | **88.26%** |
| `exp08_phobert_sched_cosine` | PhoBERT-base-v2 (last) | 97.57% | 93.68% | 80.37% | 86.57% | **94.17%** | **89.55%** |
| `exp10_phobert_pooling_concat4` | PhoBERT-base-v2 (concat_4) | 97.88% | 94.22% | 81.82% | 90.62% | **94.74%** | **91.14%** |
