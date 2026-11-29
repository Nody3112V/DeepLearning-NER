"""Tests for the few-shot example selector and its use in the LLM runner.

    python -m pytest tests/test_retriever.py
"""
import json
import math
from collections import Counter

import pytest

from src.common.schema import PHONER_ENTITY_TYPES as GOLD_PHONER_TYPES
from src.common.schema import VLSP_ENTITY_TYPES as GOLD_VLSP_TYPES
from src.models.llm_ner.prompt_templates import TYPE_SETS, build_prompt
from src.models.llm_ner.retriever import ExampleRetriever, normalize_tokens

POOL = [
    {"id": "t0", "tokens": ["Bệnh_nhân", "669", "ở", "Hà_Nội", "."], "tags": ["O", "B-PATIENT_ID", "O", "B-LOCATION", "O"]},
    {"id": "t1", "tokens": ["Chuyến_bay", "VN0054", "hạ_cánh", "ở", "Nội_Bài", "."], "tags": ["O", "B-TRANSPORTATION", "O", "O", "B-LOCATION", "O"]},
    {"id": "t2", "tokens": ["Bệnh_nhân", "91", "là", "phi_công", "người", "Anh", "."], "tags": ["O", "B-PATIENT_ID", "O", "B-JOB", "O", "B-LOCATION", "O"]},
    {"id": "t3", "tokens": ["Ngày", "12/3", ",", "Bộ", "Y_tế", "công_bố", "ca", "mới", "."], "tags": ["O", "B-DATE", "O", "B-ORGANIZATION", "I-ORGANIZATION", "O", "O", "O", "O"]},
    {"id": "t4", "tokens": ["Bệnh_nhân", "669", "ở", "Hà_Nội", "."], "tags": ["O", "B-PATIENT_ID", "O", "B-LOCATION", "O"]},  # duplicate of t0
    {"id": "t5", "tokens": ["Bệnh_nhân", "17", "đi", "chuyến_bay", "VN0054", "từ", "London", "về", "Nội_Bài", "."], "tags": ["O", "B-PATIENT_ID", "O", "O", "B-TRANSPORTATION", "O", "B-LOCATION", "O", "B-LOCATION", "O"]},
]


# ----------------------------------------------------------- label contract
def test_prompt_type_names_equal_gold_tag_names():
    # postprocess writes B-<prompt key>; metrics compares it with the gold tag.
    # A renamed key (e.g. PERSON_NAME instead of NAME) silently scores 0 for that type.
    assert set(TYPE_SETS["phoner"]) == set(GOLD_PHONER_TYPES)
    assert set(TYPE_SETS["vlsp"]) == set(GOLD_VLSP_TYPES)


# -------------------------------------------------------------- normalising
def test_normalize_word_and_syllable_level_alike():
    assert normalize_tokens(["Hà_Nội", ",", "TP.HCM"]) == ["hà", "nội", "tp.hcm"]
    assert normalize_tokens(["Hà", "Nội", "(", ")"]) == ["hà", "nội"]


# -------------------------------------------------------------------- bm25
def test_pool_deduplicated_and_length_filtered():
    r = ExampleRetriever(POOL, "bm25")
    assert len(r) == 5  # t4 duplicates t0
    r = ExampleRetriever(POOL, "bm25", max_len=6)
    assert {row["id"] for row in r.pool} == {"t0", "t1"}


def test_bm25_ranks_lexical_overlap_and_matches_formula():
    r = ExampleRetriever(POOL, "bm25", order="descending")
    q = ["Chuyến_bay", "VN0054", "đến", "Nội_Bài"]
    top = r.select(q, 2)
    assert [x["id"] for x in top] == ["t1", "t5"]
    # check one score against the textbook Okapi BM25 formula
    docs = [normalize_tokens(row["tokens"]) for row in r.pool]
    avgdl = sum(map(len, docs)) / len(docs)
    k1, b = 1.5, 0.75

    def bm25(qterms, d):
        tf = Counter(d)
        s = 0.0
        for t in set(qterms):
            df = sum(t in dd for dd in docs)
            if not df:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avgdl))
        return s

    scores = r.scores(q)
    for i, d in enumerate(docs):
        assert scores.get(i, 0.0) == pytest.approx(bm25(normalize_tokens(q), d))


def test_order_ascending_puts_most_similar_last():
    q = ["Chuyến_bay", "VN0054", "đến", "Nội_Bài"]
    asc = ExampleRetriever(POOL, "bm25").select(q, 2)
    desc = ExampleRetriever(POOL, "bm25", order="descending").select(q, 2)
    assert asc == desc[::-1] and asc[-1]["id"] == "t1"


def test_query_itself_and_excluded_ids_never_selected():
    r = ExampleRetriever(POOL, "bm25")
    q = POOL[0]["tokens"]
    for ex in r.select(q, 4):
        assert ex["tokens"] != q
    # same sentence written at syllable level is still recognised as identical
    q_syl = ["Bệnh", "nhân", "669", "ở", "Hà", "Nội", "."]
    assert all(ex["id"] != "t0" for ex in r.select(q_syl, 4))
    assert all(ex["id"] != "t5" for ex in r.select(["chuyến_bay", "VN0054"], 4, exclude_ids=["t5"]))


def test_backfills_when_too_few_matches():
    r = ExampleRetriever(POOL, "bm25")
    got = r.select(["xyzzy"], 3)  # no overlap with anything
    assert len(got) == 3 and len({g["id"] for g in got}) == 3


# ------------------------------------------------------------------- tfidf
def test_tfidf_cosine_in_unit_range_and_ranks_overlap():
    r = ExampleRetriever(POOL, "tfidf", order="descending")
    sc = r.scores(POOL[1]["tokens"])
    assert all(0.0 < v <= 1.0 + 1e-9 for v in sc.values())
    assert max(sc, key=sc.get) == 1  # identical text -> cosine 1 (excluded only in select)
    assert r.select(["Chuyến_bay", "VN0054", "đến", "Nội_Bài"], 1)[0]["id"] == "t1"


# ------------------------------------------------------------------ random
def test_random_is_reproducible_per_sentence_and_seed_dependent():
    q1 = ["câu", "một"]
    q2 = ["câu", "hai"]
    r = ExampleRetriever(POOL, "random", seed=7)
    a = [x["id"] for x in r.select(q1, 3)]
    # same sentence -> same examples, whatever was asked before (cache-friendly resume)
    r.select(q2, 3)
    assert [x["id"] for x in ExampleRetriever(POOL, "random", seed=7).select(q1, 3)] == a
    assert len(set(a)) == 3
    seeds = {tuple(x["id"] for x in ExampleRetriever(POOL, "random", seed=s).select(q1, 3))
             for s in range(10)}
    assert len(seeds) > 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        ExampleRetriever(POOL, "knn")
    with pytest.raises(ValueError):
        ExampleRetriever(POOL, "bm25", max_len=1)
    assert ExampleRetriever(POOL, "bm25").select(["a"], 0) == []


# ---------------------------------------------------------- prompt + runner
def test_examples_rendered_before_query_with_gold_entities():
    ex = ExampleRetriever(POOL, "bm25").select(["Bệnh_nhân", "91", "là", "bác_sĩ"], 2)
    prompt = build_prompt(["Bệnh_nhân", "91", "là", "bác_sĩ"], examples=ex)
    head, query = prompt.rsplit("Sentence: ", 1)
    assert query == "Bệnh nhân 91 là bác sĩ\nOutput:"
    assert "Examples:" in head and '"type": "JOB"' in head


def test_runner_few_shot_oracle(tmp_path):
    from src.models.llm_ner.run_zeroshot import run

    test_rows = [
        {"id": "q0", "tokens": ["Bệnh_nhân", "91", "là", "phi_công", "."], "tags": ["O", "B-PATIENT_ID", "O", "B-JOB", "O"]},
        {"id": "q1", "tokens": ["Anh", "Nguyễn_Văn_A", "đi", "chuyến_bay", "VN0054", "."], "tags": ["O", "B-NAME", "O", "O", "B-TRANSPORTATION", "O"]},
    ]
    paths = {}
    for name, rows in (("train", POOL), ("test", test_rows)):
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = {
        "model": {"name": "fake", "seed": 1, "json_mode": True},
        "rate_limit": {"rpm": None},
        "data": {"dataset": "phoner", "test_path": str(paths["test"]), "train_path": str(paths["train"]),
                 "subset": {"n": 2, "seed": 1, "gold_path": str(tmp_path / "gold.jsonl")}},
        "prompt": {"n_shot": 2, "selection": "bm25", "include_guidelines": True},
        "postprocess": {"repeat": "all", "case_fallback": True},
        "output": {"predictions_path": str(tmp_path / "pred_{tag}.jsonl"),
                   "diagnostics_path": str(tmp_path / "diag_{tag}.jsonl"),
                   "stats_path": str(tmp_path / "stats_{tag}.json")},
    }
    s = run(cfg, mock="oracle")
    assert s["tag"] == "2shot-bm25" and s["n_shot"] == 2
    # NAME and JOB score like every other type (they were 0 with the old prompt names)
    assert s["metrics"]["overall"]["f1"] == 1.0
    assert set(s["metrics"]["per_type"]) == {"PATIENT_ID", "JOB", "NAME", "TRANSPORTATION"}
    diag = [json.loads(line) for line in
            (tmp_path / "diag_2shot-bm25.mock-oracle.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(len(d["shots"]) == 2 for d in diag)
