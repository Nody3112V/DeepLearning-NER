"""
examples_predictor_demo.py - Ví dụ tích hợp tối giản cho Thành viên 3 (demo/app.py).

Thành viên 3 KHÔNG cần hiểu chi tiết huấn luyện hay subword alignment; chỉ cần:
  1. Khởi tạo predictor 1 lần duy nhất khi khởi động app (có thể truyền chung 1 WordSegmenter).
  2. Gọi `predictor.predict(sentence)` để nhận danh sách Dict chuẩn:
       [{"text": ..., "type": ..., "start": ..., "end": ...}, ...]

Chạy thử:
    PYTHONUTF8=1 python examples/examples_predictor_demo.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.word_segmenter import get_segmenter
from src.models.pretrained.predictor import PRESET_CHECKPOINTS, load_predictor, predict


def run_demo() -> None:
    print("=================================================================")
    print("  VÍ DỤ TÍCH HỢP PHOBERT & XLM-R CHO DEMO (THÀNH VIÊN 3)")
    print("=================================================================\n")

    # 1. Khởi tạo 1 instance WordSegmenter dùng chung (nếu nạp nhiều mô hình word-level)
    #    Nếu máy chưa cài Java/VnCoreNLP, predictor vẫn tự fallback an toàn không sập app.
    shared_segmenter = get_segmenter()

    sample_sentences = [
        "Ban biên tập báo Tuổi Trẻ cử nữ phóng viên Uyên Ly sang Mỹ.",
        "Ông Nguyễn Văn An làm việc tại Bệnh viện Bạch Mai, Hà Nội rồi bay vào Đà Nẵng.",
        "Hôm nay trời mưa nhẹ và thời tiết rất mát mẻ.",
        "",  # Câu rỗng: demo không bị crash
    ]

    found_any = False

    # 2. Nạp PhoBERT (VLSP - tốt nhất, concat_4)
    phobert_ckpt = PROJECT_ROOT / PRESET_CHECKPOINTS["phobert_vlsp_best"]
    if phobert_ckpt.exists():
        found_any = True
        t0 = time.time()
        phobert = load_predictor(str(phobert_ckpt), segmenter=shared_segmenter)
        print(f"[PhoBERT] Nạp xong trong {time.time() - t0:.2f}s | Info: {phobert.get_model_info()}\n")
        for sent in sample_sentences:
            t_inf = time.time()
            entities = phobert.predict(sent)
            dt_ms = (time.time() - t_inf) * 1000
            print(f"  Input  : {sent!r}")
            print(f"  Output ({dt_ms:.1f} ms): {json.dumps(entities, ensure_ascii=False)}")
        print()

    # 3. Nạp XLM-RoBERTa (VLSP - mức âm tiết, không cần tách từ)
    xlmr_ckpt = PROJECT_ROOT / PRESET_CHECKPOINTS["xlmr_vlsp_syllable"]
    if xlmr_ckpt.exists():
        found_any = True
        t0 = time.time()
        xlmr = load_predictor(str(xlmr_ckpt))
        print(f"[XLM-R]   Nạp xong trong {time.time() - t0:.2f}s | Info: {xlmr.get_model_info()}\n")
        for sent in sample_sentences[:3]:
            t_inf = time.time()
            entities = xlmr.predict(sent)
            dt_ms = (time.time() - t_inf) * 1000
            print(f"  Input  : {sent!r}")
            print(f"  Output ({dt_ms:.1f} ms): {json.dumps(entities, ensure_ascii=False)}")
        print()

    # 4. Ví dụ PhoNER_COVID19 (10 loại thực thể dịch tễ) bằng hàm predict() cấp module (tự cache)
    xlmr_phoner_ckpt = PROJECT_ROOT / PRESET_CHECKPOINTS["xlmr_phoner_syllable"]
    if xlmr_phoner_ckpt.exists():
        found_any = True
        covid_sent = '"Bệnh nhân 448", thực tập sinh tại Bệnh viện Đà Nẵng từ ngày 22/6 đến 17/7.'
        entities = predict(covid_sent, model_key_or_path=str(xlmr_phoner_ckpt))
        print(f"[XLM-R PhoNER_COVID19 - module predict()] Input : {covid_sent}")
        print(f"[XLM-R PhoNER_COVID19 - module predict()] Output: {json.dumps(entities, ensure_ascii=False)}")

    if not found_any:
        print(
            "[INFO] Chưa tìm thấy checkpoint đã tải cục bộ tại outputs/checkpoints/pretrained/. "
            "Chạy `make download` hoặc `bash data/download_data.sh` để tải checkpoint trước khi chạy demo."
        )


if __name__ == "__main__":
    run_demo()
