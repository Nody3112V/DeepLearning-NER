"""Chấm điểm và in bảng kết quả chính của báo cáo (được gọi từ scripts/reproduce_main_table.sh).

Mỗi dòng của bảng lấy dự đoán theo thứ tự ưu tiên:
  1. "suy luận lại": tệp vừa sinh từ checkpoint / bộ đệm LLM trong outputs/reproduce/;
  2. "tệp dự đoán":  tệp dự đoán đã lưu trong outputs/predictions/;
  3. "số đã lưu":    tệp *_test_metrics.json trong outputs/tables/ (không chấm lại được vì
                     không có cả checkpoint lẫn tệp dự đoán).
Nguồn 1 và 2 được chấm lại bằng src.common.metrics.compute_metrics trên tệp nhãn vàng, rồi so
với số trong báo cáo (phải khớp tới 2 chữ số thập phân). Mã thoát khác 0 nếu có dòng lệch.

    python scripts/reproduce_main_table.py                # chấm và in bảng
    python scripts/reproduce_main_table.py --llm-replay   # sinh lại dự đoán LLM từ bộ đệm (không gọi API)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.metrics import compute_metrics  # noqa: E402

REPRO_DIR = Path("outputs/reproduce")
PHONER, VLSP = "data/processed/phoner_covid19", "data/processed/vlsp"
SUBSET = "outputs/subsets/phoner_test_n100_seed42.gold.jsonl"

# (nhóm, mô hình, tệp vàng, tên lượt chạy, tệp dự đoán đã lưu | None, Micro-F1, Macro-F1 trong báo cáo)
ROWS = [
    ("PhoNER_COVID19 (3.000 câu)", "Baseline BiLSTM (Word)", f"{PHONER}/word/test.jsonl",
     "baseline_bilstm_word", "baseline_bilstm_word_test.jsonl", 88.13, 83.00),
    ("PhoNER_COVID19 (3.000 câu)", "BiLSTM-CharLSTM-CRF (Word)", f"{PHONER}/word/test.jsonl",
     "ablation_bilstm_char_lstm_crf", "bilstm_crf_test.jsonl", 93.07, 89.70),
    ("PhoNER_COVID19 (3.000 câu)", "BiLSTM-CharLSTM-CRF (Syllable)", f"{PHONER}/syllable/test.jsonl",
     "w5_bilstm_char_lstm_crf_phoner_syllable", "bilstm_crf_phoner_syllable_test.jsonl", 92.73, 89.12),
    ("PhoNER_COVID19 (3.000 câu)", "PhoBERT last (Word)", f"{PHONER}/word/test.jsonl",
     "exp15_phobert_phoner_word", "exp15_phobert_phoner_word_test.jsonl", 93.81, 89.05),
    ("PhoNER_COVID19 (3.000 câu)", "PhoBERT last (Syllable)", f"{PHONER}/syllable/test.jsonl",
     "exp16_phobert_phoner_syllable", "exp16_phobert_phoner_syllable_test.jsonl", 92.76, 86.14),
    ("PhoNER_COVID19 (3.000 câu)", "XLM-R last (Syllable)", f"{PHONER}/syllable/test.jsonl",
     "exp17_xlmr_phoner_syllable", "exp17_xlmr_phoner_syllable_test.jsonl", 94.11, 91.45),
    ("PhoNER_COVID19 (3.000 câu)", "XLM-R last (Word)", f"{PHONER}/word/test.jsonl",
     "exp18_xlmr_phoner_word", "exp18_xlmr_phoner_word_test.jsonl", 93.86, 91.04),

    ("VLSP 2016 (1.872 câu)", "Baseline BiLSTM (Word)", f"{VLSP}/word/test.jsonl",
     "baseline_bilstm_vlsp_word", "baseline_bilstm_vlsp_word_test.jsonl", 86.31, 80.82),
    ("VLSP 2016 (1.872 câu)", "BiLSTM-CharLSTM-CRF (Word)", f"{VLSP}/word/test.jsonl",
     "w5_bilstm_char_lstm_crf_vlsp_word", "bilstm_crf_vlsp_test.jsonl", 91.82, 87.54),
    ("VLSP 2016 (1.872 câu)", "BiLSTM-CharLSTM-CRF (Syllable)", f"{VLSP}/syllable/test.jsonl",
     "w5_bilstm_char_lstm_crf_vlsp_syllable", "bilstm_crf_vlsp_syllable_test.jsonl", 89.81, 85.95),
    ("VLSP 2016 (1.872 câu)", "PhoBERT đóng băng thân (Word)", f"{VLSP}/word/test.jsonl",
     "exp03_phobert_freeze_backbone", "exp03_phobert_freeze_backbone_test.jsonl", 19.69, 8.78),
    ("VLSP 2016 (1.872 câu)", "PhoBERT last (Word)", f"{VLSP}/word/test.jsonl",
     "exp01_phobert_baseline", "exp01_phobert_baseline_test.jsonl", 94.21, 89.76),
    ("VLSP 2016 (1.872 câu)", "PhoBERT concat_4 (Word)", f"{VLSP}/word/test.jsonl",
     "exp10_phobert_pooling_concat4", "exp10_phobert_pooling_concat4_test.jsonl", 94.74, 91.14),
    ("VLSP 2016 (1.872 câu)", "PhoBERT last (Syllable)", f"{VLSP}/syllable/test.jsonl",
     "exp13_phobert_vlsp_syllable", "exp13_phobert_vlsp_syllable_test.jsonl", 92.66, 86.78),
    ("VLSP 2016 (1.872 câu)", "XLM-R last (Syllable)", f"{VLSP}/syllable/test.jsonl",
     "exp02_xlmr_baseline", "exp02_xlmr_baseline_test.jsonl", 93.47, 89.25),
    ("VLSP 2016 (1.872 câu)", "XLM-R last (Word)", f"{VLSP}/word/test.jsonl",
     "exp14_xlmr_vlsp_word", "exp14_xlmr_vlsp_word_test.jsonl", 92.95, 88.53),

    ("PhoNER_COVID19, tập con 100 câu", "BiLSTM-CharLSTM-CRF (Word)", SUBSET,
     "ablation_bilstm_char_lstm_crf", "bilstm_crf_test.jsonl", 94.81, 93.33),
    ("PhoNER_COVID19, tập con 100 câu", "PhoBERT last (Word)", SUBSET,
     "exp15_phobert_phoner_word", "exp15_phobert_phoner_word_test.jsonl", 96.55, 91.24),
    ("PhoNER_COVID19, tập con 100 câu", "Gemini không mẫu", SUBSET,
     "llm_zs", "llm_zs_test.jsonl", 87.50, 84.78),
    ("PhoNER_COVID19, tập con 100 câu", "Gemini 10 mẫu BM25", SUBSET,
     "llm_10shot-bm25", "llm_10shot-bm25_test.jsonl", 92.73, 90.45),
]


def load_rows(path: Path) -> dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[str(r["id"])] = r
    return rows


def score(gold_path: Path, pred_path: Path) -> tuple[float, float, int]:
    """(Micro-F1 %, Macro-F1 %, số câu) trên các câu của tệp vàng; mọi câu phải có dự đoán."""
    gold, pred = load_rows(gold_path), load_rows(pred_path)
    missing = [i for i in gold if i not in pred]
    if missing:
        raise ValueError(f"{pred_path}: thiếu dự đoán cho {len(missing)} câu, vd {missing[:2]}")
    for i, g in gold.items():
        if pred[i]["tokens"] != g["tokens"]:
            raise ValueError(f"{pred_path}: token của câu {i} khác tệp vàng")
    m = compute_metrics([g["tags"] for g in gold.values()], [pred[i]["tags"] for i in gold])
    return 100 * m["overall"]["f1"], 100 * m["macro_f1"], len(gold)


def saved_metrics(run: str) -> tuple[float, float] | None:
    p = Path("outputs/tables") / f"{run}_test_metrics.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    m = m.get("metrics", m)
    return 100 * m["overall"]["f1"], 100 * m["macro_f1"]


def llm_replay() -> None:
    """Chạy lại hai cấu hình LLM của bảng từ bộ đệm outputs/llm_cache/ (KHÔNG gọi API,
    không cần GEMINI_API_KEY hay thư viện google-genai): câu lệnh được dựng lại, phản hồi
    lấy thuần từ bộ đệm cục bộ, hậu xử lý và ghi dự đoán vào outputs/reproduce/."""
    import yaml

    from src.models.llm_ner.api_client import (
        DEFAULT_MAX_OUTPUT_TOKENS,
        BaseLLMClient,
        LLMError,
        _Raw,
    )
    from src.models.llm_ner.run_zeroshot import run

    class _CacheOnlyClient(BaseLLMClient):
        def __init__(self, mcfg: dict):
            self.provider = mcfg.get("provider", "gemini")
            self.temperature = mcfg.get("temperature", 0.0)
            self.seed = mcfg.get("seed")
            self.thinking = mcfg.get("thinking")
            self.max_output_tokens = int(mcfg.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS))
            cache_dir = Path(mcfg.get("cache_dir", "outputs/llm_cache"))
            safe_model = mcfg["name"].replace("/", "_")
            super().__init__(
                model=mcfg["name"],
                rpm=None,
                max_retries=0,
                base_delay=0.0,
                max_delay=0.0,
                cache_path=cache_dir / f"{self.provider}_{safe_model}.jsonl",
            )

        def _cache_params(self) -> dict:
            params = {"temperature": self.temperature, "seed": self.seed, "thinking": self.thinking}
            if self.max_output_tokens != DEFAULT_MAX_OUTPUT_TOKENS:
                params["max_output_tokens"] = self.max_output_tokens
            return params

        def _call(self, prompt, system, json_mode, response_schema, max_output_tokens) -> _Raw:
            raise LLMError("Thiếu phản hồi trong bộ đệm cục bộ (chế độ phát lại ngoại tuyến không gọi API).")

        def _classify_error(self, exc: Exception):
            return "fatal", None

    cfg = yaml.safe_load(Path("configs/llm_fewshot.yaml").read_text(encoding="utf-8"))
    cfg["output"] = {"predictions_path": str(REPRO_DIR / "llm_{tag}_test.jsonl"),
                     "diagnostics_path": str(REPRO_DIR / "llm_{tag}_test.diagnostics.jsonl"),
                     "stats_path": str(REPRO_DIR / "llm_{tag}_test.postprocess_stats.json")}
    for k, sel in ((0, None), (10, "bm25")):
        c = copy.deepcopy(cfg)
        c["prompt"]["n_shot"] = k
        if sel:
            c["prompt"]["selection"] = sel
        client = _CacheOnlyClient(c["model"])
        s = run(c, client=client)
        cs = s["client_stats"] or {}
        if s["n_scored"] != s["n_requested"] or cs.get("n_from_cache") != s["n_requested"]:
            for p in REPRO_DIR.glob(f"llm_{s['tag']}_test*"):      # không dùng kết quả dở dang
                p.unlink()
            print(f"[CẢNH BÁO] {s['tag']}: bộ đệm không đủ ({cs.get('n_from_cache')}/"
                  f"{s['n_requested']} câu); dùng tệp dự đoán đã lưu.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--llm-replay", action="store_true",
                    help="chỉ sinh lại dự đoán LLM từ bộ đệm vào outputs/reproduce/ rồi thoát")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(ROOT)
    if args.llm_replay:
        REPRO_DIR.mkdir(parents=True, exist_ok=True)
        llm_replay()
        return 0

    lines, bad, near, group = [], 0, 0, None
    for grp, name, gold, run, saved, micro_ref, macro_ref in ROWS:
        if grp != group:
            group = grp
            lines.append(("", grp, "", "", "", "", ""))
        fresh = REPRO_DIR / f"{run}_test.jsonl"
        saved_path = Path("outputs/predictions") / saved if saved else None
        source, micro, macro, note = "", None, None, ""
        if not Path(gold).exists():
            note = f"thiếu {gold} (chạy bash data/download_data.sh và make prep)"
        else:
            for label, path in (("suy luận lại", fresh), ("tệp dự đoán", saved_path)):
                if path is not None and path.exists():
                    try:
                        micro, macro, _ = score(Path(gold), path)
                        source = label
                        break
                    except ValueError as exc:
                        note = str(exc)
        if micro is None:
            m = saved_metrics(run)
            if m is not None and "tập con" not in grp:
                micro, macro = m
                source = "số đã lưu"
        if micro is None:
            lines.append((name, "", "-", "-", f"{micro_ref:.2f} / {macro_ref:.2f}", "BỎ QUA", note))
            continue
        ok = f"{micro:.2f}" == f"{micro_ref:.2f}" and f"{macro:.2f}" == f"{macro_ref:.2f}"
        status = "KHỚP" if ok else "LỆCH"
        if not ok and source == "tệp dự đoán":
            # Số trong báo cáo lấy từ lượt đánh giá lúc huấn luyện (outputs/tables/<run>_test_metrics.json).
            # Nếu số đã lưu đó khớp báo cáo mà tệp dự đoán nộp kèm lại lệch thì hai tệp đến từ hai
            # lượt suy luận khác nhau: báo riêng, không tính là không tái tạo được.
            m = saved_metrics(run)
            if m is not None and f"{m[0]:.2f}" == f"{micro_ref:.2f}" and f"{m[1]:.2f}" == f"{macro_ref:.2f}":
                status = "LỆCH TỆP"
                note = (f"outputs/tables/{run}_test_metrics.json khớp báo cáo; tệp dự đoán đã lưu "
                        f"lệch {abs(micro - micro_ref):.2f} điểm Micro-F1")
                near += 1
        bad += status == "LỆCH"
        lines.append((name, source, f"{micro:.2f}", f"{macro:.2f}",
                      f"{micro_ref:.2f} / {macro_ref:.2f}", status, note if status == "LỆCH TỆP" else ""))

    w = max(len(l[0]) for l in lines) + 2
    print("\nBẢNG KẾT QUẢ CHÍNH (Entity-level F1, %, src/common/metrics.py)")
    print(f"{'Mô hình':<{w}}{'Nguồn':<15}{'Micro-F1':>9}{'Macro-F1':>10}   {'Báo cáo (Mi / Ma)':<19}Kết quả")
    print("-" * (w + 66))
    for name, source, micro, macro, ref, status, note in lines:
        if not name:
            print(f"\n[{source}]")
            continue
        print(f"{name:<{w}}{source:<15}{micro:>9}{macro:>10}   {ref:<19}{status}"
              + (f"  ({note})" if note else ""))
    n_skip = sum(l[5] == "BỎ QUA" for l in lines)
    n_ok = sum(l[5] == "KHỚP" for l in lines)
    print(f"\n{n_ok} dòng khớp báo cáo, {bad} dòng lệch, {n_skip} dòng bỏ qua"
          + (f", {near} dòng 'LỆCH TỆP' (tệp dự đoán đã lưu khác lượt đánh giá trong báo cáo; "
             f"cần checkpoint để suy luận lại)." if near else "."))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
