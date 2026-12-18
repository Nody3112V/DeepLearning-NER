"""Cross-branch error overlap: do the models fail on the SAME entities, and on which ones?

    python -m src.analysis.error_overlap --config configs/cross_branch.yaml

Extends cross_branch.py (same config, same scopes, same scoring), no model is re-run:
  * overlap    per pair of models: gold entities missed by both, the count expected if errors
               were independent, the same expectation within strata of equal difficulty (type x
               length x seen in train), Jaccard, and how often both give the identical wrong
               answer; also the wrong predictions (false positives) the two models share;
  * vote       strict-majority vote over exact (start, end, type) spans vs the best single model,
               with a paired bootstrap (the oracle needs the gold labels, a vote does not);
  * boundary   direction of boundary errors: short / long / shifted, plus extra fragments;
  * factors    recall by entity length and by how the surface form is labelled in train;
  * shared     entities every model gets wrong, split by whether all give the same wrong answer.

`overlap_scopes` in the config holds extra scopes used only here (e.g. several runs of one
architecture, the reference level for the overlap between branches).

Output: outputs/tables/error_overlap.json and .md
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import yaml

from src.analysis.cross_branch import Span, align, classify_sentence, load_jsonl
from src.common.metrics import extract_entities
from src.models.llm_ner.sweep import paired_bootstrap

LENGTHS = ("1", "2", "3-4", "5+")
SEEN = ("same_type", "other_type", "unseen")


def length_bin(n: int) -> str:
    return "1" if n == 1 else "2" if n == 2 else "3-4" if n <= 4 else "5+"


def surface(tokens: Sequence[str], s: Span) -> str:
    return " ".join(tokens[s[0]:s[1]]).lower()


def train_lexicon(rows: Dict[str, dict]) -> Dict[str, Counter]:
    """Lower-cased entity surface -> Counter of its entity types in train."""
    lex: Dict[str, Counter] = defaultdict(Counter)
    for r in rows.values():
        for s in extract_entities(r["tags"]):
            lex[surface(r["tokens"], s)][s[2]] += 1
    return lex


def seen_bin(lex: Dict[str, Counter], text: str, etype: str) -> str:
    if text not in lex:
        return "unseen"
    return "same_type" if etype in lex[text] else "other_type"


def boundary_direction(g: Span, p: Span) -> str:
    if g[0] <= p[0] and p[1] <= g[1]:
        return "short"
    if p[0] <= g[0] and g[1] <= p[1]:
        return "long"
    return "shifted"


def majority(spans: List[Set[Span]]) -> Set[Span]:
    """Spans predicted by more than half of the models; they cannot overlap each other,
    because two overlapping spans would need one model to predict both."""
    c = Counter(s for m in spans for s in m)
    return {s for s, n in c.items() if 2 * n > len(spans)}


def _counts(gold: List[Set[Span]], pred: List[Set[Span]]):
    return [(len(g & p), len(p - g), len(g - p)) for g, p in zip(gold, pred)]


def _f1(counts) -> float:
    tp, fp, fn = (sum(c[i] for c in counts) for i in range(3))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def analyze(gold: Dict[str, dict], preds: Dict[str, Dict[str, dict]], ids: Sequence[str],
            lex: Dict[str, Counter], vote_models: Optional[Sequence[str]] = None,
            n_boot: int = 1000, seed: int = 42) -> dict:
    names = list(preds)
    g_sp = [extract_entities(gold[i]["tags"]) for i in ids]
    p_sp = {n: [extract_entities(preds[n][i]["tags"]) for i in ids] for n in names}
    ents = [(i, g) for i, gs in zip(ids, g_sp) for g in sorted(gs)]
    n_gold = len(ents)

    out: Dict[Tuple[str, Span], Dict[str, Tuple[str, Optional[Span]]]] = defaultdict(dict)
    boundary = {}
    for n in names:
        b: Counter = Counter()
        for i, gs, ps in zip(ids, g_sp, p_sp[n]):
            res = classify_sentence(gs, ps)
            for g, (kind, p) in res["gold"].items():
                out[(i, g)][n] = (kind, p)
                if kind == "boundary":
                    b[boundary_direction(g, p)] += 1
            b["fragment"] += sum(k == "boundary" for k in res["pred_extra"].values())
        boundary[n] = {k: b[k] for k in ("short", "long", "shifted", "fragment")}
    wrong = {n: {e for e in ents if out[e][n][0] != "correct"} for n in names}

    strata = defaultdict(list)
    for i, g in ents:
        strata[(g[2], length_bin(g[1] - g[0]),
                seen_bin(lex, surface(gold[i]["tokens"], g), g[2]))].append((i, g))
    false_pos = {n: {(i, s) for i, gs, ps in zip(ids, g_sp, p_sp[n]) for s in ps - gs} for n in names}

    overlap = []
    for a, b in itertools.combinations(names, 2):
        both, union = wrong[a] & wrong[b], wrong[a] | wrong[b]
        expected = len(wrong[a]) * len(wrong[b]) / n_gold
        exp_strat = sum(sum(e in wrong[a] for e in es) * sum(e in wrong[b] for e in es) / len(es)
                        for es in strata.values())
        fp_both, fp_union = false_pos[a] & false_pos[b], false_pos[a] | false_pos[b]
        overlap.append({
            "a": a, "b": b, "wrong_a": len(wrong[a]), "wrong_b": len(wrong[b]),
            "both": len(both), "expected": expected,
            "lift": len(both) / expected if expected else 0.0,
            "expected_stratified": exp_strat,
            "lift_stratified": len(both) / exp_strat if exp_strat else 0.0,
            "jaccard": len(both) / len(union) if union else 0.0,
            "fp_a": len(false_pos[a]), "fp_b": len(false_pos[b]), "fp_both": len(fp_both),
            "fp_jaccard": len(fp_both) / len(fp_union) if fp_union else 0.0,
            # identical wrong answer, "nothing predicted" included
            "same_answer": sum(out[e][a][1] == out[e][b][1] for e in both)})

    single = {n: _counts(g_sp, p_sp[n]) for n in names}
    best = max(names, key=lambda n: _f1(single[n]))
    voters = list(vote_models or names)
    voted = _counts(g_sp, [majority([p_sp[n][k] for n in voters]) for k in range(len(ids))])
    tp, fp, fn = (sum(c[i] for c in voted) for i in range(3))
    vote = {"models": voters, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "f1": _f1(voted),
            "best_single": best, "best_f1": _f1(single[best]),
            **paired_bootstrap(single[best], voted, n_boot, seed)}

    groups = {"length": (LENGTHS, lambda i, g: length_bin(g[1] - g[0])),
              "seen": (SEEN, lambda i, g: seen_bin(lex, surface(gold[i]["tokens"], g), g[2]))}
    factors = {}
    for key, (bins, fn_bin) in groups.items():
        members = defaultdict(list)
        for e in ents:
            members[fn_bin(*e)].append(e)
        factors[key] = {b: {"n": len(members[b]),
                            "recall": {n: 1 - sum(e in wrong[n] for e in members[b]) / len(members[b])
                                       for n in names}}
                        for b in bins if members[b]}

    shared = [e for e in ents if all(e in wrong[n] for n in names)]
    same = [e for e in shared if len({out[e][n][1] for n in names}) == 1]
    kinds = Counter(out[e][names[0]][0] for e in same)
    sizes = Counter(g[2] for _, g in ents)
    by_type = Counter(g[2] for _, g in shared)
    any_wrong = set().union(*wrong.values())
    return {
        "n_sentences": len(ids), "n_gold": n_gold, "models": names, "overlap": overlap,
        "n_wrong_by": {str(k): v for k, v in sorted(
            Counter(sum(e in wrong[n] for n in names) for e in ents).items())},
        "vote": vote, "boundary": boundary, "factors": factors,
        "shared": {"n": len(shared), "of_any_wrong": len(shared) / len(any_wrong) if any_wrong else 0.0,
                   "same_answer": len(same), "same_answer_kinds": dict(kinds),
                   "by_type": {t: {"n": c, "support": sizes[t]} for t, c in by_type.most_common()},
                   "seen": dict(Counter(seen_bin(lex, surface(gold[i]["tokens"], g), g[2])
                                        for i, g in shared)),
                   "same_answer_pairs": [
                       {"gold": a, "pred": b, "n": c} for (a, b), c in Counter(
                           (g[2], out[(i, g)][names[0]][1][2] if out[(i, g)][names[0]][1] else "O")
                           for i, g in same).most_common(8)]},
    }


def to_markdown(results: Dict[str, dict]) -> str:
    L = ["# Mức trùng lặp lỗi giữa các nhánh", ""]
    for scope, r in results.items():
        names = r["models"]
        L += [f"## `{scope}`: {r['n_sentences']} câu, {r['n_gold']} thực thể", "",
              "| A | B | A sai | B sai | Cùng sai | Kỳ vọng nếu độc lập | Tỷ số | Tỷ số phân tầng | Jaccard | Cùng đáp án sai | Dự đoán sai chung | Jaccard dự đoán sai |",
              "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        L += [f"| {o['a']} | {o['b']} | {o['wrong_a']} | {o['wrong_b']} | {o['both']} | "
              f"{o['expected']:.1f} | {o['lift']:.1f} | {o['lift_stratified']:.1f} | {o['jaccard']:.3f} | "
              f"{o['same_answer']} | {o['fp_both']} | {o['fp_jaccard']:.3f} |"
              for o in r["overlap"]]
        v, s = r["vote"], r["shared"]
        L += ["", f"Số thực thể theo số mô hình sai: {r['n_wrong_by']}", "",
              f"Bỏ phiếu ({', '.join(v['models'])}): P {100 * v['precision']:.2f}, R {100 * v['recall']:.2f}, "
              f"F1 {100 * v['f1']:.2f}; tốt nhất đơn lẻ {v['best_single']} {100 * v['best_f1']:.2f}; "
              f"Δ {100 * v['delta_f1']:+.2f}, CI95 {[round(100 * x, 2) for x in v['ci95'] or []]}, "
              f"p {v['p_not_better']}", "",
              "| Mô hình | Thiếu | Dư | Lệch | Mảnh tách |", "| :--- | ---: | ---: | ---: | ---: |"]
        L += [f"| {n} | " + " | ".join(str(x) for x in r["boundary"][n].values()) + " |" for n in names]
        L += ["", "| Nhóm | n | " + " | ".join(names) + " |", "| :--- | ---: " + "| ---: " * len(names) + "|"]
        for key, bins in r["factors"].items():
            L += [f"| {key} {b} | {d['n']} | " + " | ".join(f"{100 * d['recall'][n]:.2f}" for n in names) + " |"
                  for b, d in bins.items()]
        L += ["", f"Mọi mô hình cùng sai: {s['n']} ({100 * s['of_any_wrong']:.1f}% số thực thể có ít nhất một "
              f"mô hình sai); cùng một đáp án sai: {s['same_answer']} {s['same_answer_kinds']}", "",
              f"Theo loại: {s['by_type']}", "", f"Trong train: {s['seen']}", "",
              f"Cặp cùng đáp án: {s['same_answer_pairs']}", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-branch error overlap")
    ap.add_argument("--config", default="configs/cross_branch.yaml")
    ap.add_argument("--out", default="outputs/tables/error_overlap")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    results = {}
    for scope, sc in {**cfg["scopes"], **cfg.get("overlap_scopes", {})}.items():
        gold_path = Path(sc.get("gold_path") or cfg["gold_path"])
        gold = load_jsonl(gold_path)
        preds = {n: load_jsonl(p) for n, p in sc["models"].items()}
        ids = align(gold, preds, list(load_jsonl(sc["ids_from"])) if sc.get("ids_from") else None)
        results[scope] = analyze(gold, preds, ids, train_lexicon(load_jsonl(gold_path.with_name("train.jsonl"))),
                                 sc.get("vote_models"), int(cfg.get("bootstrap", 1000)), int(cfg.get("seed", 42)))
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(results), encoding="utf-8")
    print(f"-> {out}.json / .md")


if __name__ == "__main__":
    main()
