"""
eval_bilstm_significance.py - Đánh giá Char-Unified F1 và Kiểm định Ý nghĩa Thống kê
Paired Bootstrap (1.000 resamples) cho Nhánh 1 (BiLSTM-CharLSTM-CRF).

Mục tiêu:
  1. So sánh công bằng Word vs. Syllable trên cùng đơn vị thực thể mức ký tự (Char-Unified F1)
     cho cả PhoNER_COVID19 (3.000 câu) và VLSP 2016 (1.872 câu).
  2. Kiểm định Paired Bootstrap giữa các biến thể Ablation (Char-LSTM vs. Char-CNN).

Đầu ra:
  - outputs/tables/bilstm_granularity_significance.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.metrics import extract_entities
from src.common.schema import NERSample, load_jsonl

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"


def _clean(s: str) -> str:
    return re.sub(r"[\s_]+", "", s)


def extract_char_entities(tokens: List[str], tags: List[str]) -> Set[Tuple[int, int, str]]:
    """Quy đổi thực thể BIO sang tọa độ ký tự chuẩn hóa (độc lập word/syllable)."""
    offsets: List[Tuple[int, int]] = []
    pos = 0
    for tok in tokens:
        c = _clean(tok)
        offsets.append((pos, pos + len(c)))
        pos += len(c)

    char_spans: Set[Tuple[int, int, str]] = set()
    for start, end, etype in extract_entities(tags):
        char_spans.add((offsets[start][0], offsets[end - 1][1], etype))
    return char_spans


def paired_bootstrap_char_unified(
    canonical_gold: List[NERSample],
    pred_a: List[NERSample],
    pred_b: List[NERSample],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired Bootstrap trên cùng tập thực thể đích mức ký tự (Berg-Kirkpatrick et al., 2012)."""
    n = len(canonical_gold)
    if len(pred_a) != n or len(pred_b) != n:
        raise ValueError(
            f"Lệch số câu: gold={n}, pred_a={len(pred_a)}, pred_b={len(pred_b)}"
        )

    stats_a = np.zeros((n, 3), dtype=np.int64)
    stats_b = np.zeros((n, 3), dtype=np.int64)

    for i in range(n):
        if pred_a[i].id != canonical_gold[i].id or pred_b[i].id != canonical_gold[i].id:
            raise ValueError(
                f"Lệch sentence ID tại vị trí {i}: gold={canonical_gold[i].id}, "
                f"a={pred_a[i].id}, b={pred_b[i].id}"
            )
        g = extract_char_entities(canonical_gold[i].tokens, canonical_gold[i].tags)
        pa = extract_char_entities(pred_a[i].tokens, pred_a[i].tags)
        pb = extract_char_entities(pred_b[i].tokens, pred_b[i].tags)
        stats_a[i] = (len(g & pa), len(pa - g), len(g - pa))
        stats_b[i] = (len(g & pb), len(pb - g), len(g - pb))

    def _f1(s: np.ndarray) -> float:
        tp, fp, fn = s[0], s[1], s[2]
        denom = 2 * tp + fp + fn
        return float(2 * tp / denom) if denom > 0 else 0.0

    obs_a = _f1(stats_a.sum(axis=0))
    obs_b = _f1(stats_b.sum(axis=0))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[r] = _f1(stats_a[idx].sum(axis=0)) - _f1(stats_b[idx].sum(axis=0))

    p_one = float(np.mean(diffs <= 0.0)) if obs_diff >= 0 else float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * p_one)

    return {
        "n_sentences": n,
        "char_unified_f1_a": round(obs_a * 100, 2),
        "char_unified_f1_b": round(obs_b * 100, 2),
        "delta_f1_pct": round(obs_diff * 100, 2),
        "ci95_low_pct": round(float(np.percentile(diffs, 2.5)) * 100, 2),
        "ci95_high_pct": round(float(np.percentile(diffs, 97.5)) * 100, 2),
        "p_value_two_sided": round(p_two, 4),
        "significant_005": bool(p_two < 0.05),
    }


def main() -> None:
    out_path = TABLES_DIR / "bilstm_granularity_significance.json"
    results: Dict[str, Any] = {}
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    comparisons = [
        (
            "phoner_word_vs_syllable",
            PROJECT_ROOT / "data/processed/phoner_covid19/syllable/test.jsonl",
            PROJECT_ROOT / "outputs/predictions/bilstm_crf_test.jsonl",
            PROJECT_ROOT / "outputs/predictions/bilstm_crf_phoner_syllable_test.jsonl",
        ),
        (
            "vlsp_word_vs_syllable",
            PROJECT_ROOT / "data/processed/vlsp/syllable/test.jsonl",
            PROJECT_ROOT / "outputs/predictions/bilstm_crf_vlsp_test.jsonl",
            PROJECT_ROOT / "outputs/predictions/bilstm_crf_vlsp_syllable_test.jsonl",
        ),
        (
            "phoner_charlstm_vs_charcnn50",
            PROJECT_ROOT / "data/processed/phoner_covid19/word/test.jsonl",
            PROJECT_ROOT / "outputs/predictions/bilstm_crf_test.jsonl",
            PROJECT_ROOT / "outputs/predictions/ablation_bilstm_char_cnn_crf_test.jsonl",
        ),
        (
            "phoner_charlstm_vs_charcnn100",
            PROJECT_ROOT / "data/processed/phoner_covid19/word/test.jsonl",
            PROJECT_ROOT / "outputs/predictions/bilstm_crf_test.jsonl",
            PROJECT_ROOT / "outputs/predictions/ablation_bilstm_char_cnn100_crf_test.jsonl",
        ),
    ]

    for name, gold_p, pred_a_p, pred_b_p in comparisons:
        if not (gold_p.exists() and pred_a_p.exists() and pred_b_p.exists()):
            print(f"[Bỏ qua - giữ giá trị đã lưu nếu có] {name}: thiếu tệp {pred_a_p} hoặc {pred_b_p}")
            continue
        gold = list(load_jsonl(str(gold_p)))
        pa = list(load_jsonl(str(pred_a_p)))
        pb = list(load_jsonl(str(pred_b_p)))
        res = paired_bootstrap_char_unified(gold, pa, pb)
        results[name] = res
        sig = "CÓ ý nghĩa (p < 0.05)" if res["significant_005"] else "KHÔNG có ý nghĩa (p >= 0.05)"
        print(
            f"{name:32s} | A={res['char_unified_f1_a']:.2f}% vs B={res['char_unified_f1_b']:.2f}% | "
            f"Δ={res['delta_f1_pct']:+.2f}% | 95% CI [{res['ci95_low_pct']:+.2f}%, {res['ci95_high_pct']:+.2f}%] | "
            f"p={res['p_value_two_sided']:.4f} -> {sig}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Đã lưu kết quả kiểm định tại: {out_path}")


if __name__ == "__main__":
    main()
