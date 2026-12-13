"""
extract_bilstm_rare_errors.py - Phân loại lỗi và trích xuất các câu dự đoán sai tiêu biểu
ở nhóm thực thể hiếm & khó của Nhánh 1 (BiLSTM-CharLSTM-CRF, Tuần 5).

Đầu ra:
  - outputs/tables/bilstm_rare_error_cases.json
  - outputs/tables/bilstm_rare_error_cases.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.metrics import extract_entities

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

TASKS = [
    {
        "name": "PhoNER_COVID19 (Word)",
        "key": "phoner_word",
        "gold_path": PROJECT_ROOT / "data/processed/phoner_covid19/word/test.jsonl",
        "pred_path": PROJECT_ROOT / "outputs/predictions/bilstm_crf_test.jsonl",
        "rare_types": ["JOB", "TRANSPORTATION", "NAME", "ORGANIZATION", "SYMPTOM_AND_DISEASE"],
    },
    {
        "name": "VLSP 2016 (Word)",
        "key": "vlsp_word",
        "gold_path": PROJECT_ROOT / "data/processed/vlsp/word/test.jsonl",
        "pred_path": PROJECT_ROOT / "outputs/predictions/bilstm_crf_vlsp_test.jsonl",
        "rare_types": ["MISC", "ORG"],
    },
]


def load_jsonl_map(path: Path) -> Dict[str, Dict]:
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows[rec["id"]] = rec
    return rows


def overlaps(a: Tuple[int, int, str], b: Tuple[int, int, str]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def span_text(tokens: List[str], span: Tuple[int, int, str]) -> str:
    return " ".join(tokens[span[0]:span[1]])


def analyze_dataset(task: Dict, max_examples_per_type: int = 5) -> Dict:
    for p in (task["gold_path"], task["pred_path"]):
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu/dự đoán: {p}")
    gold_map = load_jsonl_map(task["gold_path"])
    pred_map = load_jsonl_map(task["pred_path"])

    taxonomy = Counter()
    confusion_pairs = Counter()
    per_type_errors = defaultdict(Counter)
    examples_by_type: Dict[str, List[Dict]] = defaultdict(list)

    for sid, g_rec in gold_map.items():
        if sid not in pred_map:
            raise ValueError(f"Thiếu dự đoán cho id={sid} trong {task['pred_path']}")
        p_rec = pred_map[sid]
        tokens = g_rec["tokens"]
        g_spans: Set[Tuple[int, int, str]] = extract_entities(g_rec["tags"])
        p_spans: Set[Tuple[int, int, str]] = extract_entities(p_rec["tags"])

        exact = g_spans & p_spans
        unmatched_g = sorted(g_spans - exact)
        unmatched_p = sorted(p_spans - exact)

        used_p = set()
        sent_errors = []

        for g in unmatched_g:
            same_type_ov = [p for p in unmatched_p if p not in used_p and overlaps(g, p) and p[2] == g[2]]
            diff_type_ov = [p for p in unmatched_p if p not in used_p and overlaps(g, p) and p[2] != g[2]]

            if same_type_ov:
                p = same_type_ov[0]
                used_p.add(p)
                taxonomy["boundary"] += 1
                per_type_errors[g[2]]["boundary"] += 1
                sent_errors.append({
                    "kind": "boundary",
                    "gold_type": g[2],
                    "gold_text": span_text(tokens, g),
                    "pred_type": p[2],
                    "pred_text": span_text(tokens, p),
                })
            elif diff_type_ov:
                p = diff_type_ov[0]
                used_p.add(p)
                taxonomy["type_confusion"] += 1
                per_type_errors[g[2]]["type_confusion"] += 1
                confusion_pairs[f"{g[2]} -> {p[2]}"] += 1
                sent_errors.append({
                    "kind": "type_confusion",
                    "gold_type": g[2],
                    "gold_text": span_text(tokens, g),
                    "pred_type": p[2],
                    "pred_text": span_text(tokens, p),
                })
            else:
                taxonomy["missed"] += 1
                per_type_errors[g[2]]["missed"] += 1
                sent_errors.append({
                    "kind": "missed",
                    "gold_type": g[2],
                    "gold_text": span_text(tokens, g),
                    "pred_type": "O",
                    "pred_text": "",
                })

        for p in unmatched_p:
            if p not in used_p:
                taxonomy["spurious"] += 1
                per_type_errors[p[2]]["spurious"] += 1
                sent_errors.append({
                    "kind": "spurious",
                    "gold_type": "O",
                    "gold_text": "",
                    "pred_type": p[2],
                    "pred_text": span_text(tokens, p),
                })

        # Chọn câu ngắn gọn (<= 35 token) làm ví dụ tiêu biểu cho nhóm thực thể hiếm/khó
        if sent_errors and len(tokens) <= 35:
            sentence_str = " ".join(tokens)
            for err in sent_errors:
                target_type = err["gold_type"] if err["gold_type"] != "O" else err["pred_type"]
                if target_type in task["rare_types"] and len(examples_by_type[target_type]) < max_examples_per_type:
                    # Tránh lặp cùng một câu cho cùng một loại thực thể
                    if all(ex["id"] != sid for ex in examples_by_type[target_type]):
                        examples_by_type[target_type].append({
                            "id": sid,
                            "sentence": sentence_str,
                            "error": err,
                        })

    total_errors = sum(taxonomy.values())
    return {
        "name": task["name"],
        "num_sentences": len(gold_map),
        "total_error_events": total_errors,
        "taxonomy": dict(taxonomy),
        "taxonomy_pct": {k: round(v / max(total_errors, 1) * 100, 2) for k, v in taxonomy.items()},
        "top_confusions": confusion_pairs.most_common(8),
        "per_type_errors": {t: dict(c) for t, c in sorted(per_type_errors.items())},
        "rare_examples": dict(examples_by_type),
    }


def write_markdown(results: Dict[str, Dict], out_path: Path) -> None:
    lines = ["# PHÂN TÍCH LỖI NHÁNH 1 (BiLSTM-CharLSTM-CRF) — TUẦN 5", ""]
    for res in results.values():
        lines.append(f"## {res['name']} ({res['num_sentences']:,} câu test)")
        lines.append("")
        lines.append(f"- **Tổng số sự kiện lỗi:** `{res['total_error_events']}`")
        tax = res["taxonomy"]
        pct = res["taxonomy_pct"]
        lines.append(
            f"- **Phân bố nhóm lỗi:** Bỏ sót (`missed`): **{tax.get('missed', 0)}** ({pct.get('missed', 0)}%) | "
            f"Dự đoán thừa (`spurious`): **{tax.get('spurious', 0)}** ({pct.get('spurious', 0)}%) | "
            f"Sai biên (`boundary`): **{tax.get('boundary', 0)}** ({pct.get('boundary', 0)}%) | "
            f"Nhầm loại (`type_confusion`): **{tax.get('type_confusion', 0)}** ({pct.get('type_confusion', 0)}%)"
        )
        if res["top_confusions"]:
            top_str = ", ".join(f"`{pair}` ({cnt})" for pair, cnt in res["top_confusions"][:5])
            lines.append(f"- **Cặp nhầm loại phổ biến nhất:** {top_str}")
        lines.append("")
        lines.append("### Ví dụ câu dự đoán sai ở nhóm thực thể hiếm / khó")
        lines.append("")
        for etype, exs in res["rare_examples"].items():
            lines.append(f"#### `{etype}`")
            for ex in exs:
                e = ex["error"]
                lines.append(
                    f"- **`{ex['id']}`** (`{e['kind']}`): "
                    f"Gold=`{e['gold_text']}` (`{e['gold_type']}`) vs. "
                    f"Pred=`{e['pred_text']}` (`{e['pred_type']}`)  \n"
                    f"  > {ex['sentence']}"
                )
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for task in TASKS:
        res = analyze_dataset(task)
        all_results[task["key"]] = res
        print(f"=== {res['name']} ===")
        print("Taxonomy:", res["taxonomy"], "| Pct:", res["taxonomy_pct"])
        print("Top confusions:", res["top_confusions"][:5])

    json_path = TABLES_DIR / "bilstm_rare_error_cases.json"
    md_path = TABLES_DIR / "bilstm_rare_error_cases.md"
    json_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(all_results, md_path)
    print(f"\n[OK] Đã lưu kết quả tại:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
