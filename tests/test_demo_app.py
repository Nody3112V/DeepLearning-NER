"""Week 6 demo: LLM predictor interface + demo backend, no model weights or network needed.
    python -m pytest tests/test_demo_app.py
"""
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

import app as demo  # noqa: E402
from src.models.llm_ner import predictor as llm_predictor  # noqa: E402
from src.models.llm_ner.api_client import BaseLLMClient, _Raw  # noqa: E402
from src.models.llm_ner.predictor import (LLMPredictor, align_tokens,  # noqa: E402
                                          entities_from_tags, simple_tokenize)


# ------------------------------------------------------------------ helpers
def test_simple_tokenize_keeps_dates_and_codes():
    assert simple_tokenize("BN91 (nam) ngày 12/3, TP.HCM.") == \
        ["BN91", "(", "nam", ")", "ngày", "12/3", ",", "TP.HCM", "."]


def test_entities_from_word_tokens_map_to_raw_text():
    sent = "Bệnh nhân 416 điều trị tại Bệnh viện Chợ Rẫy."
    toks = ["Bệnh_nhân", "416", "điều_trị", "tại", "Bệnh_viện", "Chợ_Rẫy", "."]
    tags = ["O", "B-PATIENT_ID", "O", "O", "B-LOCATION", "I-LOCATION", "O"]
    assert entities_from_tags(sent, toks, tags) == [
        {"text": "416", "type": "PATIENT_ID", "start": 10, "end": 13},
        {"text": "Bệnh viện Chợ Rẫy", "type": "LOCATION", "start": 27, "end": 44}]
    assert align_tokens(sent, ["không_có"]) == [(0, 0)]


def test_detokenize():
    assert demo.detokenize(["Bệnh_nhân", "91", "(", "nam", ")", ",", "Hà_Nội", "."]) == \
        "Bệnh nhân 91 (nam), Hà Nội."


# ------------------------------------------------------------------ LLM predictor
class FakeClient(BaseLLMClient):
    provider = "fake"

    def __init__(self, cache_path):
        super().__init__("fake-model", None, 0, 0.0, 0.0, cache_path)
        self.prompts = []

    def _call(self, prompt, system, json_mode, schema, max_tokens):
        self.prompts.append(prompt)
        text = json.dumps([{"text": "416", "type": "PATIENT_ID"},
                           {"text": "Chợ Rẫy", "type": "LOCATION"},
                           {"text": "không có trong câu", "type": "NAME"}], ensure_ascii=False)
        return _Raw(text, "STOP", 10, 5, 0)

    def _classify_error(self, exc):
        return ("fatal", None)


def test_llm_predictor_zero_shot(tmp_path):
    client = FakeClient(tmp_path / "cache.jsonl")
    p = LLMPredictor(n_shot=0, client=client, use_segmenter=False)
    d = p.predict_detailed("Bệnh nhân 416 điều trị tại Bệnh viện Chợ Rẫy.")
    assert d["status"] == "ok"
    assert [(e["text"], e["type"]) for e in d["entities"]] == [("416", "PATIENT_ID"), ("Chợ Rẫy", "LOCATION")]
    assert [i["kind"] for i in d["issues"]] == ["hallucinated"]       # invented entity dropped
    assert p.predict("") == []
    assert p.get_model_info()["n_shot"] == 0


def test_llm_predictor_few_shot_puts_examples_in_prompt(tmp_path):
    import yaml
    train_pool = tmp_path / "train.jsonl"
    train_pool.write_text(
        "\n".join([
            json.dumps({"id": "t1", "tokens": ["Bệnh_nhân", "99", "tại", "Hà_Nội"], "tags": ["O", "B-PATIENT_ID", "O", "B-LOCATION"]}, ensure_ascii=False),
            json.dumps({"id": "t2", "tokens": ["Bệnh_nhân", "100", "tại", "Đà_Nẵng"], "tags": ["O", "B-PATIENT_ID", "O", "B-LOCATION"]}, ensure_ascii=False),
        ]) + "\n",
        encoding="utf-8",
    )
    cfg = yaml.safe_load((ROOT / "configs" / "llm_fewshot.yaml").read_text(encoding="utf-8"))
    cfg["data"]["train_path"] = str(train_pool)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    client = FakeClient(tmp_path / "cache.jsonl")
    p = LLMPredictor(config_path=cfg_path, n_shot=2, selection="bm25", client=client, use_segmenter=False)
    p.predict("Bệnh nhân 416 điều trị tại Bệnh viện Chợ Rẫy.")
    assert client.prompts[-1].count("Sentence:") == 3

    # Also verify graceful fallback to zero-shot if train_path does not exist
    cfg["data"]["train_path"] = str(tmp_path / "missing_train.jsonl")
    cfg_missing = tmp_path / "cfg_missing.yaml"
    cfg_missing.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    p_fallback = LLMPredictor(config_path=cfg_missing, n_shot=2, client=client, use_segmenter=False)
    assert p_fallback.retriever is None


def test_curly_quotes_keep_character_offsets():
    # VnCoreNLP returns straight quotes for a sentence typed with curly ones.
    sent = "Ông nói “Hà Nội” an toàn."
    toks = ["Ông", "nói", '"', "Hà_Nội", '"', "an_toàn", "."]
    assert align_tokens(sent, toks)[2:5] == [(8, 9), (9, 15), (15, 16)]
    tags = ["O", "O", "O", "B-LOCATION", "O", "O", "O"]
    assert entities_from_tags(sent, toks, tags) == [
        {"text": "Hà Nội", "type": "LOCATION", "start": 9, "end": 15}]


def test_module_level_load_predictor_and_predict(tmp_path, monkeypatch):
    client = FakeClient(tmp_path / "cache.jsonl")
    p = llm_predictor.load_predictor(n_shot=0, client=client, use_segmenter=False)
    assert isinstance(p, LLMPredictor) and p.get_model_info()["n_shot"] == 0

    built = []

    def fake_load(config_path, n_shot, selection):
        built.append((n_shot, selection))
        return LLMPredictor(config_path, n_shot=n_shot, selection=selection, client=client,
                            use_segmenter=False)

    monkeypatch.setattr(llm_predictor, "load_predictor", fake_load)
    monkeypatch.setattr(llm_predictor, "_DEFAULT_PREDICTOR", None)
    monkeypatch.setattr(llm_predictor, "_DEFAULT_KEY", None)
    sent = "Bệnh nhân 416 điều trị tại Bệnh viện Chợ Rẫy."
    ents = llm_predictor.predict(sent, n_shot=0)
    assert [(e["text"], e["type"]) for e in ents] == [("416", "PATIENT_ID"), ("Chợ Rẫy", "LOCATION")]
    llm_predictor.predict(sent, n_shot=0)
    assert built == [(0, "bm25")]                    # built once, then reused
    llm_predictor.predict(sent, n_shot=2)
    assert built == [(0, "bm25"), (2, "bm25")]       # other settings -> new predictor


# ------------------------------------------------------------------ demo backend
class FakePredictor:
    def predict_detailed(self, sentence):
        i = sentence.find("Hà Nội")
        ents = [{"text": "Hà Nội", "type": "LOCATION", "start": i, "end": i + 6}] if i >= 0 else []
        return {"entities": ents, "tokens": sentence.split()}


def broken():
    raise ModuleNotFoundError("No module named 'torch'")


@pytest.fixture(scope="module")
def state():
    return demo.DemoState(loaders={"bilstm": FakePredictor, "phobert": broken, "llm": FakePredictor})


def test_unavailable_branch_does_not_break_others(state):
    out = state.predict("Bệnh nhân ở Hà Nội.")
    assert out["results"]["bilstm"]["entities"][0]["text"] == "Hà Nội"
    assert "torch" in out["results"]["phobert"]["error"]
    states = {m["key"]: m["state"] for m in state.models()}
    assert states == {"bilstm": "ready", "phobert": "unavailable", "llm": "ready"}


@pytest.mark.skipif(not (ROOT / demo.SUBSET_PATH).exists(), reason="test data not available")
def test_examples_from_saved_predictions(state):
    assert len(state.examples) == 100
    ex = state.example(state.examples[0])
    assert set(ex["results"]) == {"bilstm", "phobert", "llm"}
    for e in ex["gold"]:
        assert ex["sentence"][e["start"]:e["end"]] == e["text"] and e["text"]
    with pytest.raises(KeyError):
        state.example("nope")


def test_http_api(state):
    server = ThreadingHTTPServer(("127.0.0.1", 0), demo.make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "Nhận dạng thực thể" in html
        models = json.loads(urllib.request.urlopen(base + "/api/models").read())
        assert [m["key"] for m in models] == ["bilstm", "phobert", "llm"]
        req = urllib.request.Request(base + "/api/predict", method="POST",
                                     data=json.dumps({"sentence": "Ở Hà Nội"}).encode(),
                                     headers={"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(req).read())
        assert res["results"]["llm"]["entities"][0]["type"] == "LOCATION"
        bad = urllib.request.Request(base + "/api/predict", method="POST", data=b'{"sentence": " "}')
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(bad)
        assert err.value.code == 400
        for payload in (b'[]', b'{"sentence": "A", "models": 123}'):
            bad_req = urllib.request.Request(base + "/api/predict", method="POST", data=payload)
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(bad_req)
            assert err.value.code == 400
        oversized = urllib.request.Request(base + "/api/predict", method="POST",
                                           data=json.dumps({"sentence": "A" * 70_000}).encode())
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(oversized)
        assert err.value.code == 400
    finally:
        server.shutdown()


def test_offline_fallback_uses_subset_gold_without_processed_data(tmp_path):
    row = {"id": "phoner_word_test_00001", "tokens": ["Ở", "Hà_Nội"], "tags": ["O", "B-LOCATION"]}
    sub_path = tmp_path / demo.SUBSET_PATH
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    for spec in demo.MODEL_SPECS:
        p = tmp_path / spec["pred_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    st = demo.DemoState(root=tmp_path, loaders={s["key"]: FakePredictor for s in demo.MODEL_SPECS})
    assert st.examples == ["phoner_word_test_00001"]
    ex = st.example("phoner_word_test_00001")
    assert ex["gold"][0]["text"] == "Hà Nội"


def test_nfd_vietnamese_keeps_character_offsets():
    import unicodedata
    sent = unicodedata.normalize("NFD", "Bệnh nhân ở Hà Nội.")
    ents = entities_from_tags(sent, ["Bệnh_nhân", "ở", "Hà_Nội", "."], ["O", "O", "B-LOCATION", "O"])
    assert len(ents) == 1 and ents[0]["type"] == "LOCATION"
    assert unicodedata.normalize("NFC", ents[0]["text"]) == "Hà Nội"
    assert sent[ents[0]["start"]:ents[0]["end"]] == ents[0]["text"]
