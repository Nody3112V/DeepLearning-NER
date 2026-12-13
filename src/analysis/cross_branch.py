"""Week 5 (TV3): cross-branch error analysis of the three NER branches.

    python -m src.analysis.cross_branch --config configs/cross_branch.yaml
    python -m src.analysis.cross_branch --config configs/cross_branch.yaml --scope subset100

For each scope (a set of sentences + one prediction file per model) it reports:
  * micro / macro F1 and per-type F1 (src.common.metrics, unchanged scoring);
  * an error taxonomy: every gold entity that is not predicted exactly is one error of kind
        boundary       a prediction of the SAME type overlaps it with different boundaries
        type           a prediction with the SAME span has another type (label ambiguity)
        boundary_type  an overlapping prediction differs in both span and type
        missed         no prediction overlaps it
    every remaining prediction is
        boundary       (a fragment) if it overlaps some gold entity, e.g. one entity split in two
        spurious       otherwise;
  * an entity-level confusion matrix gold type x predicted type ("O" = missed / spurious);
  * agreement between models: gold entities found by all / none / only one model, and the
    recall of an oracle that takes any model's correct prediction;
  * paired bootstrap differences of micro-F1 between every pair of models;
  * example sentences whose entity every model got wrong.

A scope may set its own `gold_path` and `dataset` (e.g. VLSP 2016); otherwise the top-level
ones are used.

Outputs per scope ({scope} in the config paths): <table>.json / .md / .tex and two figures
(confusion matrices, error kinds per model).
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from src.common.metrics import compute_metrics, extract_entities
from src.models.llm_ner.sweep import paired_bootstrap, sentence_counts

log = logging.getLogger("analysis.cross_branch")

Span = Tuple[int, int, str]
ERROR_KINDS = ("boundary", "type", "boundary_type", "missed", "spurious")
DEFAULT_DATASET = "PhoNER_COVID19"
KIND_VI = {"boundary": "Sai biên", "type": "Nhầm loại", "boundary_type": "Sai biên + loại",
           "missed": "Bỏ sót", "spurious": "Thừa"}
SHORT_TYPE = {"PATIENT_ID": "PID", "LOCATION": "LOC", "ORGANIZATION": "ORG",
              "SYMPTOM_AND_DISEASE": "SYMPTOM", "TRANSPORTATION": "TRANSP"}


# ------------------------------------------------------------------ matching
def _overlap(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def classify_sentence(gold: Iterable[Span], pred: Iterable[Span]) -> dict:
    """Error events of one sentence.

    Returns {"gold": {span: (kind, matched_pred | None)}, "pred_extra": {span: kind},
             "pairs": [(gold_type | "O", pred_type | "O"), ...]} where kind is "correct" or one
    of ERROR_KINDS, and pairs feed the confusion matrix (one per gold entity + one per spurious).
    """
    gold, pred = set(gold), set(pred)
    exact = gold & pred
    out_gold: Dict[Span, Tuple[str, Optional[Span]]] = {g: ("correct", g) for g in exact}
    pairs = [(g[2], g[2]) for g in exact]
    free = sorted(pred - exact)
    used: set = set()
    for g in sorted(gold - exact):
        cands = [p for p in free if p not in used and _overlap(g, p)]
        if not cands:
            out_gold[g] = ("missed", None)
            pairs.append((g[2], "O"))
            continue
        best = max(cands, key=lambda p: (_overlap(g, p), p[2] == g[2], -p[0]))
        used.add(best)
        if best[:2] == g[:2]:
            kind = "type"
        elif best[2] == g[2]:
            kind = "boundary"
        else:
            kind = "boundary_type"
        out_gold[g] = (kind, best)
        pairs.append((g[2], best[2]))
    extra: Dict[Span, str] = {}
    for p in free:
        if p in used:
            continue
        if any(_overlap(p, g) for g in gold):
            extra[p] = "boundary"
        else:
            extra[p] = "spurious"
            pairs.append(("O", p[2]))
    return {"gold": out_gold, "pred_extra": extra, "pairs": pairs}


# ------------------------------------------------------------------ io
def load_jsonl(path: str | Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[str(r["id"])] = r
    return rows


def align(gold: Dict[str, dict], preds: Dict[str, Dict[str, dict]],
          ids: Optional[Sequence[str]] = None) -> List[str]:
    """Sentence ids scored in a scope: `ids` (or all gold ids) that every model predicted.

    Raises if a model's tokens differ from the gold tokens (wrong granularity / file)."""
    wanted = list(ids) if ids is not None else sorted(gold)
    missing_gold = [i for i in wanted if i not in gold]
    if missing_gold:
        raise ValueError(f"{len(missing_gold)} ids not in the gold file, e.g. {missing_gold[:3]}")
    keep = []
    for i in wanted:
        if not all(i in p for p in preds.values()):
            continue
        for name, p in preds.items():
            if p[i]["tokens"] != gold[i]["tokens"]:
                raise ValueError(f"{name}: tokens of {i} differ from the gold file")
            if len(p[i]["tags"]) != len(gold[i]["tokens"]):
                raise ValueError(f"{name}: len(tags) != len(tokens) at {i}")
        keep.append(i)
    dropped = len(wanted) - len(keep)
    if dropped:
        log.warning("%d sentences skipped: not predicted by every model", dropped)
    return keep


# ------------------------------------------------------------------ analysis
def analyze(gold: Dict[str, dict], preds: Dict[str, Dict[str, dict]], ids: Sequence[str],
            n_boot: int = 1000, seed: int = 42, max_examples: int = 12) -> dict:
    names = list(preds)
    gold_tags = [gold[i]["tags"] for i in ids]
    types = sorted({s[2] for t in gold_tags for s in extract_entities(t)}
                   | {s[2] for p in preds.values() for i in ids for s in extract_entities(p[i]["tags"])})
    labels = types + ["O"]

    per_model: Dict[str, dict] = {}
    outcomes: Dict[Tuple[str, Span], Dict[str, Tuple[str, Optional[Span]]]] = defaultdict(dict)
    for name in names:
        pred_tags = [preds[name][i]["tags"] for i in ids]
        metrics = compute_metrics(gold_tags, pred_tags)
        kinds: Counter = Counter()
        per_type_kinds: Dict[str, Counter] = defaultdict(Counter)
        confusion: Counter = Counter()
        for sid, g_t, p_t in zip(ids, gold_tags, pred_tags):
            res = classify_sentence(extract_entities(g_t), extract_entities(p_t))
            for g, (kind, p) in res["gold"].items():
                outcomes[(sid, g)][name] = (kind, p)
                if kind != "correct":
                    kinds[kind] += 1
                    per_type_kinds[g[2]][kind] += 1
            for p, kind in res["pred_extra"].items():
                kinds[kind] += 1
                per_type_kinds[p[2]][kind] += 1
            confusion.update(res["pairs"])
        o = metrics["overall"]
        per_model[name] = {
            "precision": o["precision"], "recall": o["recall"], "f1": o["f1"],
            "macro_f1": metrics["macro_f1"], "support": o["support"],
            "per_type_f1": {t: m["f1"] for t, m in metrics["per_type"].items()},
            "errors": {k: kinds[k] for k in ERROR_KINDS},
            "n_errors": sum(kinds.values()),
            "errors_by_type": {t: dict(c) for t, c in sorted(per_type_kinds.items())},
            "confusion": [[confusion[(g, p)] for p in labels] for g in labels],
            "top_confusions": [{"gold": g, "pred": p, "n": n} for (g, p), n in confusion.most_common()
                               if g != p][:10],
        }

    # agreement over gold entities
    n_gold = len(outcomes)
    solved_by: Counter = Counter()
    for res in outcomes.values():
        solved_by[tuple(n for n in names if res[n][0] == "correct")] += 1
    agreement = {
        "n_gold": n_gold,
        "all_correct": solved_by.get(tuple(names), 0),
        "none_correct": solved_by.get((), 0),
        "only": {n: solved_by.get((n,), 0) for n in names},
        "oracle_recall": (n_gold - solved_by.get((), 0)) / n_gold if n_gold else 0.0,
    }

    # paired bootstrap of micro-F1 between every pair (b - a)
    counts = {n: sentence_counts(gold_tags, [preds[n][i]["tags"] for i in ids]) for n in names}
    pairwise = []
    for a, b in itertools.combinations(names, 2):
        r = paired_bootstrap(counts[a], counts[b], n_boot, seed) if n_boot > 0 else {}
        pairwise.append({"a": a, "b": b, **r})

    return {"models": names, "n_sentences": len(ids), "labels": labels,
            "per_model": per_model, "agreement": agreement, "pairwise": pairwise,
            "hard_examples": hard_examples(gold, outcomes, names, max_examples)}


def _text(tokens: Sequence[str], span: Optional[Span]) -> str:
    return " ".join(tokens[span[0]:span[1]]) if span else ""


def hard_examples(gold, outcomes, names, k: int) -> List[dict]:
    """Gold entities no model got right; short sentences first, at most 2 per type."""
    cands = [(sid, g) for (sid, g), res in outcomes.items()
             if all(res[n][0] != "correct" for n in names)]
    cands.sort(key=lambda x: (len(gold[x[0]]["tokens"]), x[0], x[1]))
    out, per_type = [], Counter()
    for sid, g in cands:
        if len(out) >= k:
            break
        if per_type[g[2]] >= 2:
            continue
        per_type[g[2]] += 1
        toks = gold[sid]["tokens"]
        out.append({
            "id": sid, "sentence": " ".join(toks), "gold_text": _text(toks, g), "gold_type": g[2],
            "models": {n: {"kind": outcomes[(sid, g)][n][0],
                           "pred_text": _text(toks, outcomes[(sid, g)][n][1]),
                           "pred_type": (outcomes[(sid, g)][n][1] or (0, 0, "O"))[2]}
                       for n in names},
        })
    return out


# ------------------------------------------------------------------ rendering
def _p(x: float) -> str:
    return f"{100 * x:.2f}"


def to_markdown(scope: str, res: dict) -> str:
    names = res["models"]
    L = [f"# Phân tích lỗi chéo ba nhánh — phạm vi `{scope}`", "",
         f"{res['n_sentences']} câu kiểm thử {res.get('dataset', DEFAULT_DATASET)} (mức từ), "
         f"{res['agreement']['n_gold']} thực thể vàng. Chấm điểm bằng `src.common.metrics`.", "",
         "## Chỉ số tổng", "", "| Mô hình | P | R | Micro-F1 | Macro-F1 | Tổng lỗi | "
         + " | ".join(KIND_VI[k] for k in ERROR_KINDS) + " |",
         "| :--- " + "| ---: " * (5 + len(ERROR_KINDS)) + "|"]
    for n in names:
        m = res["per_model"][n]
        L.append(f"| {n} | {_p(m['precision'])} | {_p(m['recall'])} | {_p(m['f1'])} | "
                 f"{_p(m['macro_f1'])} | {m['n_errors']} | "
                 + " | ".join(str(m["errors"][k]) for k in ERROR_KINDS) + " |")
    types = [t for t in res["labels"] if t != "O"]
    L += ["", "## F1 theo loại thực thể", "",
          "| Loại | " + " | ".join(names) + " |", "| :--- " + "| ---: " * len(names) + "|"]
    for t in types:
        L.append(f"| {t} | " + " | ".join(
            _p(res["per_model"][n]["per_type_f1"][t]) if t in res["per_model"][n]["per_type_f1"]
            else "-" for n in names) + " |")
    a = res["agreement"]
    L += ["", "## Mức độ đồng thuận", "",
          f"* Cả {len(names)} mô hình đều đúng: {a['all_correct']} / {a['n_gold']}",
          f"* Không mô hình nào đúng: {a['none_correct']}",
          f"* Oracle recall (đúng ở ít nhất một mô hình): {_p(a['oracle_recall'])}%"]
    L += [f"* Chỉ {n} đúng: {c}" for n, c in a["only"].items()]
    L += ["", "## Kiểm định bootstrap ghép cặp (Micro-F1 của B − A)", "",
          "| A | B | Δ (điểm %) | 95% CI | P(B không tốt hơn) |", "| :--- | :--- | ---: | :--- | ---: |"]
    for r in res["pairwise"]:
        if "delta_f1" in r:
            ci_s = f"[{100 * r['ci95'][0]:+.2f}, {100 * r['ci95'][1]:+.2f}]" if r.get("ci95") is not None else "-"
            p_s = f"{r['p_not_better']:.3f}" if r.get("p_not_better") is not None else "-"
            L.append(f"| {r['a']} | {r['b']} | {100 * r['delta_f1']:+.2f} | "
                     f"{ci_s} | {p_s} |")
    L += ["", "## Cặp nhầm lẫn thường gặp nhất (vàng → dự đoán)", ""]
    for n in names:
        tops = ", ".join(f"{c['gold']}→{c['pred']} ({c['n']})" for c in res["per_model"][n]["top_confusions"][:6])
        L.append(f"* **{n}**: {tops}")
    L += ["", "## Thực thể mà mọi mô hình đều sai", ""]
    for ex in res["hard_examples"]:
        L.append(f"* `{ex['id']}` — **{ex['gold_text']}** ({ex['gold_type']}): {ex['sentence']}")
        for n, m in ex["models"].items():
            got = f"{m['pred_text']} ({m['pred_type']})" if m["pred_text"] else "—"
            L.append(f"  * {n}: {KIND_VI.get(m['kind'], m['kind'])}; dự đoán: {got}")
    return "\n".join(L) + "\n"


def _tex_name(n: str) -> str:
    return n.replace("_", r"\_")


def to_latex(scope: str, res: dict) -> str:
    names = res["models"]
    head = " & ".join(r"\textbf{" + KIND_VI[k] + "}" for k in ERROR_KINDS)
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"\textbf{Mô hình} & \textbf{F1} & " + head + r" \\", r"\midrule"]
    for n in names:
        m = res["per_model"][n]
        f1 = f"{100 * m['f1']:.2f}".replace(".", "{,}")
        L.append(f"{_tex_name(n)} & {f1} & "
                 + " & ".join(str(m["errors"][k]) for k in ERROR_KINDS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Phân loại sự kiện lỗi của từng nhánh (" + str(res["n_sentences"])
          + " câu kiểm thử " + _tex_name(res.get("dataset", DEFAULT_DATASET)) + " mức từ, "
          + str(res["agreement"]["n_gold"])
          + r" thực thể vàng). F1: Micro-F1 (\%).}",
          r"\label{tab:cross-errors-" + scope + "}", r"\end{table}"]
    return "\n".join(L) + "\n"


def plot_confusion(res: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        log.warning("matplotlib not installed - skipping %s", path)
        return False
    names, labels = res["models"], res["labels"]
    short = [SHORT_TYPE.get(t, t) for t in labels]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.6), squeeze=False)
    for ax, n in zip(axes[0], names):
        cm = np.array(res["per_model"][n]["confusion"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6.5,
                            color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(labels)), short, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), short, fontsize=7)
        ax.set_xlabel("dự đoán", fontsize=8)
        ax.set_title(f"{n} (F1 {100 * res['per_model'][n]['f1']:.1f})", fontsize=9)
    axes[0][0].set_ylabel("nhãn vàng", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_error_kinds(res: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed - skipping %s", path)
        return False
    names = res["models"]
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(names) + 1.3))
    left = [0] * len(names)
    colors = ["#4c72b0", "#dd8452", "#8172b3", "#c44e52", "#937860"]
    for k, c in zip(ERROR_KINDS, colors):
        vals = [res["per_model"][n]["errors"][k] for n in names]
        ax.barh(names, vals, left=left, color=c, label=KIND_VI[k])
        left = [l + v for l, v in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlabel("số sự kiện lỗi")
    ax.legend(ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


# ------------------------------------------------------------------ driver
def run_scope(cfg: dict, scope: str, gold: Optional[Dict[str, dict]] = None) -> List[Path]:
    """`gold`: rows of the top-level gold_path; a scope with its own gold_path (another dataset)
    loads that file instead."""
    scfg = cfg["scopes"][scope]
    if scfg.get("gold_path"):
        gold = load_jsonl(scfg["gold_path"])
    elif gold is None:
        gold = load_jsonl(cfg["gold_path"])
    preds = {name: load_jsonl(p) for name, p in scfg["models"].items()}
    ids = list(load_jsonl(scfg["ids_from"])) if scfg.get("ids_from") else None
    ids = align(gold, preds, ids)
    res = analyze(gold, preds, ids, n_boot=int(cfg.get("bootstrap", 1000)),
                  seed=int(cfg.get("seed", 42)), max_examples=int(cfg.get("max_examples", 12)))
    res["scope"] = scope
    res["dataset"] = scfg.get("dataset") or cfg.get("dataset") or DEFAULT_DATASET
    res["files"] = scfg["models"]
    ocfg = cfg["output"]
    base = Path(ocfg["table_path"].format(scope=scope))
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext, text in ((".json", json.dumps(res, ensure_ascii=False, indent=2)),
                      (".md", to_markdown(scope, res)), (".tex", to_latex(scope, res))):
        p = base.with_name(base.name + ext)
        p.write_text(text, encoding="utf-8")
        out.append(p)
    for key, fn in (("confusion_figure", plot_confusion), ("errors_figure", plot_error_kinds)):
        p = Path(ocfg[key].format(scope=scope))
        if fn(res, p):
            out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-branch NER error analysis (Week 5, TV3)")
    ap.add_argument("--config", default="configs/cross_branch.yaml")
    ap.add_argument("--scope", action="append", help="only these scopes (default: all)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gold = load_jsonl(cfg["gold_path"]) if cfg.get("gold_path") else None
    scopes = args.scope or list(cfg["scopes"])
    unknown = [s for s in scopes if s not in cfg["scopes"]]
    if unknown:
        raise ValueError(f"Unknown scope(s) {unknown}; choose from {sorted(cfg['scopes'])}")
    for scope in scopes:
        for p in run_scope(cfg, scope, gold):
            print(f"{scope}: -> {p}")


if __name__ == "__main__":
    main()
