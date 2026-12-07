"""Week 5 cross-branch error analysis.
    python -m pytest tests/test_cross_branch.py
"""
import json

import pytest

from src.analysis.cross_branch import align, analyze, classify_sentence, run_scope


def kinds(res):
    return ({g: k for g, (k, _) in res["gold"].items()}, res["pred_extra"])


def test_each_error_kind():
    gold = {(0, 2, "LOC"), (3, 4, "PID"), (5, 7, "ORG"), (8, 9, "NAME"), (10, 11, "AGE")}
    pred = {(1, 2, "LOC"),            # boundary (same type, shorter)
            (3, 4, "AGE"),            # type (same span)
            (5, 6, "LOC"),            # boundary + type
            (10, 11, "AGE"),          # correct
            (12, 13, "JOB")}          # spurious; NAME is missed
    g, extra = kinds(classify_sentence(gold, pred))
    assert g == {(0, 2, "LOC"): "boundary", (3, 4, "PID"): "type", (5, 7, "ORG"): "boundary_type",
                 (8, 9, "NAME"): "missed", (10, 11, "AGE"): "correct"}
    assert extra == {(12, 13, "JOB"): "spurious"}


def test_split_entity_second_piece_is_a_boundary_fragment():
    res = classify_sentence({(0, 4, "TRANSPORTATION")},
                            {(0, 1, "TRANSPORTATION"), (2, 4, "TRANSPORTATION")})
    g, extra = kinds(res)
    assert g[(0, 4, "TRANSPORTATION")] == "boundary"
    assert list(extra.values()) == ["boundary"]
    assert ("O", "TRANSPORTATION") not in res["pairs"]        # a fragment is not a spurious entity


def test_confusion_pairs():
    res = classify_sentence({(0, 1, "LOC"), (2, 3, "ORG")}, {(0, 1, "LOC"), (2, 3, "LOC"), (4, 5, "AGE")})
    assert sorted(res["pairs"]) == [("LOC", "LOC"), ("O", "AGE"), ("ORG", "LOC")]


def row(i, tokens, tags):
    return {"id": i, "tokens": tokens, "tags": tags}


def make_data():
    toks = ["a", "b", "c", "d"]
    gold = {"s1": row("s1", toks, ["B-LOC", "I-LOC", "O", "B-AGE"]),
            "s2": row("s2", toks, ["O", "B-NAME", "O", "O"])}
    preds = {
        "A": {"s1": row("s1", toks, ["B-LOC", "I-LOC", "O", "B-AGE"]),
              "s2": row("s2", toks, ["O", "O", "O", "O"])},
        "B": {"s1": row("s1", toks, ["O", "B-LOC", "O", "B-AGE"]),
              "s2": row("s2", toks, ["O", "B-NAME", "O", "B-JOB"])},
    }
    return gold, preds


def test_analyze_counts_and_agreement():
    gold, preds = make_data()
    res = analyze(gold, preds, ["s1", "s2"], n_boot=50)
    assert res["per_model"]["A"]["errors"] == {"boundary": 0, "type": 0, "boundary_type": 0,
                                                "missed": 1, "spurious": 0}
    assert res["per_model"]["B"]["errors"]["boundary"] == 1
    assert res["per_model"]["B"]["errors"]["spurious"] == 1
    a = res["agreement"]
    assert (a["n_gold"], a["all_correct"], a["none_correct"]) == (3, 1, 0)
    assert a["only"] == {"A": 1, "B": 1} and a["oracle_recall"] == 1.0
    assert res["pairwise"][0]["a"] == "A" and res["pairwise"][0]["b"] == "B"
    # confusion rows/cols are labels + "O"; total = gold entities + spurious predictions
    cm = res["per_model"]["B"]["confusion"]
    assert sum(map(sum, cm)) == 3 + 1


def test_align_rejects_other_tokenization():
    gold, preds = make_data()
    preds["B"]["s2"] = row("s2", ["a", "b_c", "d"], ["O", "O", "O"])
    with pytest.raises(ValueError, match="tokens"):
        align(gold, preds)


def test_align_keeps_only_sentences_every_model_has():
    gold, preds = make_data()
    del preds["B"]["s2"]
    assert align(gold, preds) == ["s1"]


def test_run_scope_writes_outputs(tmp_path):
    gold, preds = make_data()
    files = {}
    for name, rows in preds.items():
        p = tmp_path / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows.values()), encoding="utf-8")
        files[name] = str(p)
    cfg = {"bootstrap": 20, "scopes": {"t": {"models": files}},
           "output": {"table_path": str(tmp_path / "tab_{scope}"),
                      "confusion_figure": str(tmp_path / "cm_{scope}.png"),
                      "errors_figure": str(tmp_path / "err_{scope}.png")}}
    out = run_scope(cfg, "t", gold)
    names = {p.name for p in out}
    assert {"tab_t.json", "tab_t.md", "tab_t.tex"} <= names
    tex = (tmp_path / "tab_t.tex").read_text(encoding="utf-8")
    assert r"\label{tab:cross-errors-t}" in tex


def test_scope_with_its_own_gold_file_and_dataset_name(tmp_path):
    gold, preds = make_data()
    files = {}
    for name, rows in preds.items():
        p = tmp_path / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows.values()), encoding="utf-8")
        files[name] = str(p)
    gold_file = tmp_path / "gold.jsonl"
    gold_file.write_text("\n".join(json.dumps(r) for r in gold.values()), encoding="utf-8")
    cfg = {"bootstrap": 20, "dataset": "PhoNER_COVID19",
           "scopes": {"v": {"models": files, "gold_path": str(gold_file), "dataset": "VLSP 2016"}},
           "output": {"table_path": str(tmp_path / "tab_{scope}"),
                      "confusion_figure": str(tmp_path / "cm_{scope}.png"),
                      "errors_figure": str(tmp_path / "err_{scope}.png")}}
    run_scope(cfg, "v", {})                      # the default gold (empty here) is not used
    res = json.loads((tmp_path / "tab_v.json").read_text(encoding="utf-8"))
    assert res["dataset"] == "VLSP 2016" and res["n_sentences"] == 2
    assert "VLSP 2016" in (tmp_path / "tab_v.md").read_text(encoding="utf-8")
    tex = (tmp_path / "tab_v.tex").read_text(encoding="utf-8")
    assert "VLSP 2016" in tex and "PhoNER" not in tex
