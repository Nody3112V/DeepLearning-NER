"""Week 4 sweep: grid runs + aggregation, with a scripted fake model (no API, no network).
    python -m pytest tests/test_sweep.py
"""
import json

from src.common.metrics import compute_metrics
from src.models.llm_ner.api_client import _Raw
from src.models.llm_ner.sweep import (bootstrap_f1_ci, grid, log_runs, paired_bootstrap,
                                      sentence_counts, sweep)
from test_run_zeroshot import FakeClient, QuotaErr, make_env, oracle


def add_sweep(cfg, tmp_path, n_shots=(0, 1, 2)):
    cfg["data"]["train_path"] = cfg["data"]["test_path"]   # tiny pool; own sentence is excluded
    for key in ("predictions_path", "diagnostics_path", "stats_path"):
        p = cfg["output"][key]
        cfg["output"][key] = p.replace(".json", "_{tag}.json")
    cfg["sweep"] = {"n_shots": list(n_shots), "selections": ["random", "bm25"], "bootstrap": 200,
                    "table_path": str(tmp_path / "tab" / "sweep"),
                    "figure_path": str(tmp_path / "fig" / "sweep.png")}
    return cfg


def test_grid_runs_zero_shot_once():
    assert grid({"n_shots": [5, 0, 1], "selections": ["random", "bm25"]}) == [
        (0, None), (1, "random"), (1, "bm25"), (5, "random"), (5, "bm25")]


def test_sentence_counts_match_compute_metrics():
    gold = [["B-AGE", "O", "B-DATE"], ["B-NAME", "I-NAME", "O"], ["O", "O", "O"]]
    pred = [["B-AGE", "O", "O"], ["B-NAME", "O", "O"], ["B-JOB", "O", "O"]]
    c = sentence_counts(gold, pred)
    m = compute_metrics(gold, pred)["overall"]
    assert sum(x[0] for x in c) == m["tp"] and sum(x[1] for x in c) == m["fp"]
    assert sum(x[2] for x in c) == m["fn"]
    lo, hi = bootstrap_f1_ci(c, 300)
    assert 0 <= lo <= m["f1"] <= hi <= 1


def test_paired_bootstrap_detects_a_clear_winner():
    a = [(0, 1, 1)] * 30          # always wrong
    b = [(1, 0, 0)] * 30          # always right
    r = paired_bootstrap(a, b, 200)
    assert r["delta_f1"] == 1.0 and r["p_not_better"] == 0.0 and r["ci95"] == [1.0, 1.0]


def test_sweep_end_to_end_with_cache(tmp_path):
    cfg, by_s = make_env(tmp_path, n=6)
    cfg = add_sweep(cfg, tmp_path)
    c1 = FakeClient(oracle(by_s), tmp_path / "cache.jsonl")
    res = sweep(cfg, client=c1)
    tags = [r["tag"] for r in res["rows"]]
    assert tags == ["zs", "1shot-random", "1shot-bm25", "2shot-random", "2shot-bm25"]
    assert all(r["f1"] == 1.0 and not r["partial"] for r in res["rows"])
    assert all(r["input_tokens_per_sent"] == 10 for r in res["rows"])
    assert {c["n_shot"] for c in res["similarity_vs_random"]} == {1, 2}
    assert all(c["delta_f1"] == 0 for c in res["similarity_vs_random"])
    tab = tmp_path / "tab"
    assert json.loads((tab / "sweep.json").read_text(encoding="utf-8"))["rows"]
    assert r"\label{tab:llm-fewshot}" in (tab / "sweep.tex").read_text(encoding="utf-8")
    assert "2shot" not in (tab / "sweep.md").read_text(encoding="utf-8")  # rows show k, not tags
    # re-run: every request comes from the cache
    c2 = FakeClient(oracle(by_s), tmp_path / "cache.jsonl")
    sweep(cfg, client=c2)
    assert c2.calls == 0


def test_sweep_stops_on_daily_quota_and_marks_partial(tmp_path):
    cfg, by_s = make_env(tmp_path, n=6)
    cfg = add_sweep(cfg, tmp_path)
    good, calls = oracle(by_s), []

    def script(sentence):
        if len(calls) >= 8:                 # zero-shot (6) finishes, 1shot-random stops at 2
            raise QuotaErr("PerDay quota exceeded")
        calls.append(sentence)
        return good(sentence)

    res = sweep(cfg, client=FakeClient(script, tmp_path / "cache.jsonl"))
    by_tag = {r["tag"]: r for r in res["rows"]}
    assert set(by_tag) == {"zs", "1shot-random"}          # the sweep did not go on
    assert not by_tag["zs"]["partial"] and by_tag["1shot-random"]["partial"]
    assert by_tag["1shot-random"]["n_scored"] == 2


def test_mock_sweep_writes_suffixed_outputs(tmp_path):
    cfg, _ = make_env(tmp_path, n=6)
    cfg = add_sweep(cfg, tmp_path, n_shots=(0, 1))
    res = sweep(cfg, mock="oracle")
    assert res["mock"] == "oracle" and len(res["rows"]) == 3
    assert (tmp_path / "tab" / "sweep.mock-oracle.md").exists()
    assert res["rows"][0]["mean_latency_s"] is None      # no API -> no latency


def test_log_runs_writes_one_experiment_logger_run_per_row(tmp_path):
    cfg, by_s = make_env(tmp_path, n=6)
    cfg = add_sweep(cfg, tmp_path, n_shots=(0, 1))
    res = sweep(cfg, client=FakeClient(oracle(by_s), tmp_path / "cache.jsonl"))
    logs = tmp_path / "logs"
    for _ in range(2):                                   # second call rewrites, does not append
        names = log_runs(cfg, res, backends="local", log_dir=logs)
    dataset = cfg["data"]["dataset"]
    assert names == [f"llm_{t}_{dataset}_word_n6" for t in ("zs", "1shot-random", "1shot-bm25")]
    run = logs / names[2]
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["metrics"]["test/f1"] == 1.0
    conf = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert (conf["member"], conf["n_shot"], conf["selection"]) == ("tv3", 1, "bm25")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["test/f1"] == 1.0 and summary["n_scored"] == 6 and summary["partial"] is False
