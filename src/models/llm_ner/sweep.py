"""Week 4 (TV3): few-shot sweep of the LLM branch -> results table + figure.

Runs the grid  k in sweep.n_shots  x  selection in sweep.selections  (k = 0 runs once,
zero-shot) on the frozen 100-sentence subset, then builds one table with, per run:
micro/macro F1 (+ 95% bootstrap CI of micro-F1), malformed-output rate, unmatched-entity
rate, median latency (mean in the json) and tokens per sentence. For every k it also reports the paired
bootstrap difference  similarity - random  in micro-F1.

    python -m src.models.llm_ner.sweep --config configs/llm_fewshot.yaml            # run + table
    python -m src.models.llm_ner.sweep --config configs/llm_fewshot.yaml --aggregate-only
    python -m src.models.llm_ner.sweep --config configs/llm_fewshot.yaml --mock noisy  # no API

Resumable: every answered request sits in the client's disk cache, so re-running after a
daily-quota stop only pays for what is missing. The sweep stops at the first run that ends
early (quota / repeated API errors); rows of unfinished runs are marked "partial".

Outputs (sweep.table_path without extension, sweep.figure_path; mock runs get .mock-<mode>):
    <table>.json   all numbers          <table>.md   readable table
    <table>.tex    table for the report <figure>     F1 and latency vs k
Every real (non-mock) run is also written through src.common.logger.ExperimentLogger, the logger
shared with branches 1 and 2: outputs/logs/llm_<tag>_.../ and W&B / TensorBoard when available
(NER_LOGGER selects the backend; --no-log turns it off).
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
from pathlib import Path

import yaml

from src.common.metrics import extract_entities

from .run_zeroshot import load_rows, make_client, output_paths, run, run_tag

log = logging.getLogger("llm.sweep")

DEFAULT_SWEEP = {"n_shots": [0, 1, 3, 5, 10], "selections": ["random", "bm25"],
                 "bootstrap": 1000, "table_path": "outputs/tables/llm_fewshot_sweep",
                 "figure_path": "outputs/figures/llm_fewshot_sweep.png"}


def sweep_cfg(cfg: dict) -> dict:
    return {**DEFAULT_SWEEP, **(cfg.get("sweep") or {})}


def grid(scfg: dict) -> list[tuple[int, str | None]]:
    ks = sorted({int(k) for k in scfg["n_shots"]})
    return ([(0, None)] if 0 in ks else []) + [
        (k, s) for k in ks if k > 0 for s in scfg["selections"]]


def run_cfg(cfg: dict, k: int, selection: str | None) -> dict:
    c = copy.deepcopy(cfg)
    c["prompt"]["n_shot"] = k
    if selection:
        c["prompt"]["selection"] = selection
    return c


# --------------------------------------------------------------- bootstrap
def sentence_counts(gold: list[list[str]], pred: list[list[str]]) -> list[tuple[int, int, int]]:
    """Per-sentence (tp, fp, fn); summing them gives exactly compute_metrics' micro counts."""
    out = []
    for g, p in zip(gold, pred):
        gs, ps = extract_entities(g), extract_entities(p)
        out.append((len(gs & ps), len(ps - gs), len(gs - ps)))
    return out


def _f1(counts, idx) -> float:
    tp = sum(counts[i][0] for i in idx)
    fp = sum(counts[i][1] for i in idx)
    fn = sum(counts[i][2] for i in idx)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _resamples(n: int, n_boot: int, seed: int):
    rng = random.Random(seed)
    for _ in range(n_boot):
        yield [rng.randrange(n) for _ in range(n)]


def _ci(vals: list[float]) -> list[float]:
    vals = sorted(vals)
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(round(0.975 * (len(vals) - 1)))]]


def bootstrap_f1_ci(counts, n_boot: int, seed: int = 0) -> list[float] | None:
    if not counts or n_boot <= 0:
        return None
    return _ci([_f1(counts, idx) for idx in _resamples(len(counts), n_boot, seed)])


def paired_bootstrap(counts_a, counts_b, n_boot: int, seed: int = 0) -> dict:
    """F1(b) - F1(a) on the same sentences; p = share of resamples where b does not beat a."""
    if len(counts_a) != len(counts_b):
        raise ValueError(f"paired_bootstrap requires equal lengths, got {len(counts_a)} != {len(counts_b)}")
    n = len(counts_a)
    if n == 0 or n_boot <= 0:
        return {"delta_f1": 0.0, "ci95": None, "p_not_better": None, "n_sentences": n}
    all_idx = list(range(n))
    diffs = [_f1(counts_b, idx) - _f1(counts_a, idx) for idx in _resamples(n, n_boot, seed)]
    return {"delta_f1": _f1(counts_b, all_idx) - _f1(counts_a, all_idx), "ci95": _ci(diffs),
            "p_not_better": sum(d <= 0 for d in diffs) / len(diffs), "n_sentences": n}


# --------------------------------------------------------------- aggregate
def _aligned(gold_rows: list[dict], pred_path: Path):
    """Gold/pred tag lists for the sentences the run scored, matched by id."""
    pred = {str(r["id"]): r["tags"] for r in load_rows(pred_path)}
    ids = [str(r["id"]) for r in gold_rows if str(r["id"]) in pred]
    gold = {str(r["id"]): r["tags"] for r in gold_rows}
    return ids, [gold[i] for i in ids], [pred[i] for i in ids]


def _per_sentence(cs: dict | None, key: str) -> float | None:
    if not cs or cs.get(key) is None or not cs.get("n_responses"):
        return None
    return cs[key] / cs["n_responses"]


def collect(cfg: dict, mock: str | None = None) -> dict:
    """Read the stats/prediction files of every grid run and build the table rows."""
    scfg = sweep_cfg(cfg)
    gold_rows = load_rows(cfg["data"]["subset"]["gold_path"])
    rows, counts = [], {}
    for k, sel in grid(scfg):
        tag = run_tag(k, sel)
        pred_path, _, stats_path = output_paths(cfg, tag, mock)
        if not stats_path.exists():
            log.warning("missing run %s (%s)", tag, stats_path)
            continue
        s = json.loads(stats_path.read_text(encoding="utf-8"))
        ids, gold, pred = _aligned(gold_rows, pred_path)
        c = sentence_counts(gold, pred)
        counts[tag] = dict(zip(ids, c))
        m, pp, cs = s.get("metrics") or {}, s["postprocess"], s.get("client_stats")
        ov = m.get("overall", {})
        rows.append({
            "tag": tag, "n_shot": k, "selection": sel or "-",
            "n_scored": s["n_scored"], "n_requested": s["n_requested"],
            "partial": bool(s.get("stopped_early")) or s["n_scored"] < s["n_requested"],
            "precision": ov.get("precision"), "recall": ov.get("recall"), "f1": ov.get("f1"),
            "f1_ci95": bootstrap_f1_ci(c, scfg["bootstrap"]), "macro_f1": m.get("macro_f1"),
            "malformed_rate": pp["malformed_rate"], "malformed_reasons": pp["malformed_reasons"],
            "unmatched_rate": pp["unmatched_rate"], "hallucination_rate": pp["hallucination_rate"],
            "mean_latency_s": (cs or {}).get("mean_latency_s"),
            "median_latency_s": (cs or {}).get("median_latency_s"),
            "input_tokens_per_sent": _per_sentence(cs, "input_tokens"),
            "output_tokens_per_sent": _per_sentence(cs, "output_tokens"),
            "thinking_tokens_per_sent": _per_sentence(cs, "thinking_tokens"),
            "model": s.get("model"), "thinking": s.get("thinking"),
            "prompt_version": s.get("prompt_version"),
        })

    sims = [s for s in scfg["selections"] if s != "random"]
    comparisons = []
    for k in sorted({r["n_shot"] for r in rows if r["n_shot"] > 0}):
        a = counts.get(run_tag(k, "random"))
        for sel in sims:
            b = counts.get(run_tag(k, sel))
            if a is None or b is None:
                continue
            common = sorted(set(a) & set(b))
            res = paired_bootstrap([a[i] for i in common], [b[i] for i in common],
                                   scfg["bootstrap"])
            comparisons.append({"n_shot": k, "baseline": "random", "method": sel, **res})
    return {"mock": mock, "subset_gold": cfg["data"]["subset"]["gold_path"],
            "rows": rows, "similarity_vs_random": comparisons}


# ----------------------------------------------------------------- writers
def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}"


def _num(x, fmt=".2f") -> str:
    return "-" if x is None else format(x, fmt)


def _ci_str(ci) -> str:
    return "" if not ci else f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def to_markdown(res: dict) -> str:
    rows = res["rows"]
    head = rows[0] if rows else {}
    lines = [
        "# Nhánh LLM: khảo sát số mẫu ví dụ và cách chọn mẫu"
        + (f" (MOCK: {res['mock']}, không phải kết quả thật)" if res["mock"] else ""),
        "",
        f"Mô hình `{head.get('model')}`, thinking=`{head.get('thinking')}`, prompt "
        f"`{head.get('prompt_version')}`; tập con cố định `{res['subset_gold']}`. "
        "F1 mức thực thể (%), khoảng tin cậy 95% bằng bootstrap theo câu.",
        "",
        "| Chọn mẫu | k | Câu | P | R | Micro-F1 [95% CI] | Macro-F1 | Sai định dạng (%) "
        "| Không khớp (%) | Độ trễ trung vị (s) | Token vào/câu | Token ra/câu |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        n = f"{r['n_scored']}/{r['n_requested']}" + (" (partial)" if r["partial"] else "")
        lines.append(
            f"| {r['selection']} | {r['n_shot']} | {n} | {_pct(r['precision'])} | "
            f"{_pct(r['recall'])} | **{_pct(r['f1'])}**{_ci_str(r['f1_ci95'])} | "
            f"{_pct(r['macro_f1'])} | {_pct(r['malformed_rate'])} | {_pct(r['unmatched_rate'])} | "
            f"{_num(r['median_latency_s'])} | {_num(r['input_tokens_per_sent'], '.0f')} | "
            f"{_num(r['output_tokens_per_sent'], '.0f')} |")
    if res["similarity_vs_random"]:
        lines += ["", "## Chọn theo độ tương đồng so với chọn ngẫu nhiên (paired bootstrap)", "",
                  "| k | Phương pháp | ΔMicro-F1 (điểm %) | 95% CI | P(không tốt hơn) | Câu |",
                  "| ---: | :--- | ---: | :--- | ---: | ---: |"]
        for c in res["similarity_vs_random"]:
            ci_s = f"[{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}]" if c.get("ci95") is not None else "-"
            p_s = f"{c['p_not_better']:.3f}" if c.get("p_not_better") is not None else "-"
            lines.append(f"| {c['n_shot']} | {c['method']} - random | {100 * c['delta_f1']:+.2f} | "
                         f"{ci_s} | {p_s} | {c['n_sentences']} |")
    return "\n".join(lines) + "\n"


def to_latex(res: dict) -> str:
    def esc(s):
        return str(s).replace("_", r"\_")

    body = []
    for r in res["rows"]:
        sel = "--" if r["n_shot"] == 0 else esc(r["selection"])
        f1 = _pct(r["f1"]) + (r"$^\dagger$" if r["partial"] else "")
        ci = r["f1_ci95"]
        ci_s = f"{{\\scriptsize[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]}}" if ci else ""
        body.append(f"{sel} & {r['n_shot']} & {f1} {ci_s} & {_pct(r['macro_f1'])} & "
                    f"{_pct(r['malformed_rate'])} & {_pct(r['unmatched_rate'])} & "
                    f"{_num(r['median_latency_s'])} & {_num(r['input_tokens_per_sent'], '.0f')} \\\\")
    model = esc(res["rows"][0]["model"]) if res["rows"] else "?"
    mock = r" \textbf{MOCK -- không phải kết quả thật.}" if res["mock"] else ""
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\begin{tabular}{lrlrrrrr}", r"\toprule",
        r"\textbf{Chọn mẫu} & $k$ & \textbf{Micro-F1} [95\% CI] & \textbf{Macro-F1} & "
        r"\textbf{Sai định dạng} & \textbf{Không khớp} & \textbf{Độ trễ (s)} & \textbf{Token vào} \\",
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Nhánh LLM (\texttt{{{model}}}) trên tập con cố định 100 câu kiểm thử "
        r"PhoNER\_COVID19 (mức từ) theo số mẫu ví dụ $k$ và cách chọn mẫu. F1 mức thực thể (\%), "
        r"khoảng tin cậy 95\% bằng bootstrap theo câu; sai định dạng: \% câu không đọc được "
        r"thành danh sách thực thể; không khớp: \% thực thể sinh ra không căn được về token; "
        r"độ trễ: trung vị mỗi câu (không tính thời gian chờ thử lại); token vào: độ dài câu lệnh trung bình. "
        r"$^\dagger$ chạy chưa đủ 100 câu." + mock + "}",
        r"\label{tab:llm-fewshot}", r"\end{table*}", ""])


def plot(res: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed - skipping the figure")
        return False
    rows = res["rows"]
    zs = next((r for r in rows if r["n_shot"] == 0), None)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for sel in sorted({r["selection"] for r in rows if r["n_shot"] > 0}):
        pts = ([zs] if zs else []) + sorted(
            (r for r in rows if r["selection"] == sel), key=lambda r: r["n_shot"])
        ks = [r["n_shot"] for r in pts]
        f1 = [100 * (r["f1"] or 0) for r in pts]
        err = [[max(0.0, 100 * ((r["f1"] or 0) - r["f1_ci95"][0])) if r["f1_ci95"] else 0.0 for r in pts],
               [max(0.0, 100 * (r["f1_ci95"][1] - (r["f1"] or 0))) if r["f1_ci95"] else 0.0 for r in pts]]
        ax1.errorbar(ks, f1, yerr=err, marker="o", capsize=3, label=sel)
        lat = [r["median_latency_s"] for r in pts]
        if all(v is not None for v in lat):
            ax2.plot(ks, lat, marker="o", label=sel)
    ax1.set(xlabel="số mẫu ví dụ k", ylabel="Micro-F1 (%)", title="F1 theo k (95% CI)")
    ax2.set(xlabel="số mẫu ví dụ k", ylabel="giây / câu", title="Độ trễ suy luận (trung vị)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        if ax.has_data():
            ax.legend()
    if res["mock"]:
        fig.suptitle(f"MOCK ({res['mock']}) - không phải kết quả thật", color="red")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def write_outputs(cfg: dict, res: dict) -> list[Path]:
    scfg = sweep_cfg(cfg)
    sfx = f".mock-{res['mock']}" if res["mock"] else ""
    base = Path(scfg["table_path"] + sfx)
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext, text in ((".json", json.dumps(res, ensure_ascii=False, indent=2)),
                      (".md", to_markdown(res)), (".tex", to_latex(res))):
        p = base.with_name(base.name + ext)
        p.write_text(text, encoding="utf-8")
        out.append(p)
    fig = Path(scfg["figure_path"])
    fig = fig.with_name(fig.stem + sfx + fig.suffix)
    if plot(res, fig):
        out.append(fig)
    return out


# ------------------------------------------------------------------ logging
LOGGED_KEYS = ("precision", "recall", "f1", "macro_f1", "malformed_rate", "unmatched_rate",
               "hallucination_rate", "mean_latency_s", "median_latency_s",
               "input_tokens_per_sent", "output_tokens_per_sent", "thinking_tokens_per_sent")


def log_runs(cfg: dict, res: dict, backends=None, log_dir=None) -> list[str]:
    """One ExperimentLogger run per sweep row, like the training runs of branches 1 and 2:
    outputs/logs/llm_<tag>_<dataset>_word_n<N>/ (+ W&B / TensorBoard when available).
    Re-running rewrites the same runs instead of appending to them."""
    from src.common.logger import DEFAULT_LOG_DIR, ExperimentLogger

    dataset = cfg["data"]["dataset"]
    names = []
    for r in res["rows"]:
        name = f"llm_{r['tag']}_{dataset}_word_n{r['n_requested']}"
        (Path(log_dir or DEFAULT_LOG_DIR) / name / "metrics.jsonl").unlink(missing_ok=True)
        config = {"branch": "llm_ner", "model": r["model"], "thinking": r["thinking"],
                  "prompt_version": r["prompt_version"], "n_shot": r["n_shot"],
                  "selection": r["selection"], "dataset": dataset, "granularity": "word",
                  "subset_gold": res["subset_gold"], "n_requested": r["n_requested"]}
        with ExperimentLogger(run_name=name, member="tv3", config=config, backends=backends,
                              log_dir=log_dir, tags=["llm_ner", dataset, "word", r["tag"]],
                              verbose=False) as lg:
            metrics = {f"test/{k}": r[k] for k in LOGGED_KEYS if r.get(k) is not None}
            lg.log(metrics, step=0)
            summary = dict(metrics, n_scored=r["n_scored"], partial=r["partial"])
            if r.get("f1_ci95"):
                summary["test/f1_ci95_low"], summary["test/f1_ci95_high"] = r["f1_ci95"]
            lg.log_summary(summary)
        names.append(name)
    return names


# -------------------------------------------------------------------- main
def sweep(cfg: dict, mock: str | None = None, limit: int | None = None,
          client=None, aggregate_only: bool = False, log_to_logger: bool = False) -> dict:
    scfg = sweep_cfg(cfg)
    runs = grid(scfg)
    if not aggregate_only:
        n = limit or cfg["data"]["subset"]["n"]
        log.info("sweep: %d runs x %d sentences = up to %d requests (cached ones are free)",
                 len(runs), n, len(runs) * n)
        if not mock and client is None:
            client = make_client(cfg)
        for k, sel in runs:
            log.info("=== run %s ===", run_tag(k, sel))
            s = run(run_cfg(cfg, k, sel), mock=mock, limit=limit, client=client)
            if s["stopped_early"]:
                log.error("sweep stopped at %s: %s. Re-run later; finished requests are cached.",
                          s["tag"], s["stopped_early"])
                break
    res = collect(cfg, mock)
    for p in write_outputs(cfg, res):
        print(f"-> {p}")
    if log_to_logger and not mock:                         # mock runs are not results: never logged
        for name in log_runs(cfg, res):
            print(f"-> log: {name}")
    print("\n" + to_markdown(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--mock", choices=["oracle", "noisy"], help="offline pipeline test, no API")
    ap.add_argument("--limit", type=int, help="only the first N sentences of the subset")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="only rebuild the table/figure from existing run files")
    ap.add_argument("--no-log", action="store_true",
                    help="do not write the runs to ExperimentLogger (outputs/logs, W&B, TensorBoard)")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):   # Vietnamese text on a cp1252 Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sweep(cfg, mock=args.mock, limit=args.limit, aggregate_only=args.aggregate_only,
          log_to_logger=not args.no_log)


if __name__ == "__main__":
    main()
