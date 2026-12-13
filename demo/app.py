"""Week 6 (TV3): demo app - type a Vietnamese sentence, see the entities found by the three branches.

    python demo/app.py                      # http://127.0.0.1:7860
    python demo/app.py --port 8000 --preload

Two modes in the page:
  * "Nhập câu": live prediction with the packaged predictors of every branch
        Branch 1  src.models.bilstm_crf.predictor   (needs torch + outputs/checkpoints/bilstm_crf/...)
        Branch 2  src.models.pretrained.predictor   (needs torch, transformers + outputs/checkpoints/pretrained/...)
        Branch 3  src.models.llm_ner.predictor      (needs GEMINI_API_KEY; answers are cached on disk)
    A branch whose checkpoint, library or key is missing is shown as unavailable with the reason;
    the others keep working.
  * "Câu kiểm thử": the 100 test sentences scored by every branch, read from the saved prediction
    files and compared with the gold labels - works offline, without any model.

Standard library only (http.server); the page is demo/index.html.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.llm_ner.predictor import entities_from_tags  # noqa: E402  (no torch, no API)

log = logging.getLogger("demo")
INDEX_HTML = Path(__file__).with_name("index.html")
MAX_CHARS = 1000

GOLD_PATH = "data/processed/phoner_covid19/word/test.jsonl"
SUBSET_PATH = "outputs/subsets/phoner_test_n100_seed42.gold.jsonl"


def _shared_segmenter():
    from src.common.word_segmenter import get_segmenter
    return get_segmenter()


def _load_bilstm():
    from src.models.bilstm_crf.predictor import load_predictor
    return load_predictor("bilstm_phoner_word", segmenter=_shared_segmenter())


def _load_phobert():
    from src.models.pretrained.predictor import load_predictor
    return load_predictor("phobert_phoner_word", segmenter=_shared_segmenter())


def _load_llm():
    from src.models.llm_ner.predictor import LLMPredictor
    return LLMPredictor(n_shot=10, selection="bm25", segmenter=_shared_segmenter())


# key -> label, branch, saved test predictions (word level, PhoNER_COVID19), loader
MODEL_SPECS: List[Dict[str, Any]] = [
    {"key": "bilstm", "label": "BiLSTM-CharLSTM-CRF", "branch": "Nhánh 1",
     "pred_path": "outputs/predictions/bilstm_crf_test.jsonl", "loader": _load_bilstm},
    {"key": "phobert", "label": "PhoBERT (mức từ)", "branch": "Nhánh 2",
     "pred_path": "outputs/predictions/exp15_phobert_phoner_word_test.jsonl", "loader": _load_phobert},
    {"key": "llm", "label": "Gemini 10 mẫu BM25", "branch": "Nhánh 3",
     "pred_path": "outputs/predictions/llm_10shot-bm25_test.jsonl", "loader": _load_llm},
]


def detokenize(tokens: List[str]) -> str:
    """Readable sentence from word tokens: '_' -> space, no space before , . ) or after (."""
    out = ""
    for t in tokens:
        w = t.replace("_", " ")
        if out and not (w in {",", ".", ")", ":", ";", "!", "?", "%"} or out.endswith("(")):
            out += " "
        out += w
    return out


def _read_jsonl(path: Path) -> Dict[str, dict]:
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[str(r["id"])] = r
    return rows


class ModelSlot:
    """One branch: loaded on first use, load error remembered (not retried on every request)."""

    def __init__(self, spec: Dict[str, Any], loader: Optional[Callable[[], Any]] = None):
        self.spec = spec
        self.loader = loader or spec["loader"]
        self.predictor: Any = None
        self.error: Optional[str] = None
        self._lock = threading.Lock()

    def get(self) -> Any:
        with self._lock:
            if self.predictor is None and self.error is None:
                t0 = time.time()
                try:
                    self.predictor = self.loader()
                    log.info("%s loaded in %.1fs", self.spec["key"], time.time() - t0)
                except Exception as exc:                       # missing torch / checkpoint / key
                    self.error = f"{type(exc).__name__}: {exc}"
                    log.warning("%s unavailable: %s", self.spec["key"], self.error)
            return self.predictor

    def status(self) -> Dict[str, Any]:
        state = "ready" if self.predictor is not None else ("unavailable" if self.error else "not_loaded")
        info = None
        if self.predictor is not None and hasattr(self.predictor, "get_model_info"):
            try:
                info = self.predictor.get_model_info()
            except Exception:
                info = None
        return {"key": self.spec["key"], "label": self.spec["label"], "branch": self.spec["branch"],
                "state": state, "error": self.error, "info": info}


class DemoState:
    def __init__(self, specs: List[Dict[str, Any]] = MODEL_SPECS, root: Path = ROOT,
                 loaders: Optional[Dict[str, Callable[[], Any]]] = None):
        loaders = loaders or {}
        self.slots = {s["key"]: ModelSlot(s, loaders.get(s["key"])) for s in specs}
        subset = _read_jsonl(root / SUBSET_PATH)
        gold = _read_jsonl(root / GOLD_PATH) or subset
        ids = list(subset) or sorted(gold)[:100]
        self.saved = {s["key"]: _read_jsonl(root / s["pred_path"]) for s in specs}
        self.examples = [i for i in ids if i in gold and all(i in p for p in self.saved.values())]
        self.gold = {i: gold[i] for i in self.examples}

    # --- API -------------------------------------------------------------------------------
    def models(self) -> List[Dict[str, Any]]:
        return [slot.status() for slot in self.slots.values()]

    def example_list(self) -> List[Dict[str, str]]:
        return [{"id": i, "sentence": detokenize(self.gold[i]["tokens"])} for i in self.examples]

    def example(self, sid: str) -> Dict[str, Any]:
        if sid not in self.gold:
            raise KeyError(sid)
        toks = self.gold[sid]["tokens"]
        sentence = detokenize(toks)
        return {"id": sid, "sentence": sentence,
                "gold": entities_from_tags(sentence, toks, self.gold[sid]["tags"]),
                "results": {k: {"entities": entities_from_tags(sentence, toks, rows[sid]["tags"])}
                            for k, rows in self.saved.items()}}

    def predict(self, sentence: str, keys: Optional[List[str]] = None) -> Dict[str, Any]:
        sentence = sentence.strip()[:MAX_CHARS]
        if not sentence:
            return {"sentence": "", "results": {}}
        results: Dict[str, Any] = {}
        for key, slot in self.slots.items():
            if keys is not None and key not in keys:
                continue
            pred = slot.get()
            if pred is None:
                results[key] = {"error": slot.error}
                continue
            t0 = time.time()
            try:
                if hasattr(pred, "predict_detailed"):
                    d = pred.predict_detailed(sentence)
                    out = {"entities": d["entities"], "tokens": d.get("tokens", [])}
                else:
                    out = {"entities": pred.predict(sentence)}
                out["latency_s"] = round(time.time() - t0, 3)
                results[key] = out
            except Exception as exc:
                log.exception("%s failed", key)
                results[key] = {"error": f"{type(exc).__name__}: {exc}"}
        return {"sentence": sentence, "results": results}


def make_handler(state: DemoState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/models":
                self._json(state.models())
            elif url.path == "/api/examples":
                self._json(state.example_list())
            elif url.path == "/api/example":
                sid = parse_qs(url.query).get("id", [""])[0]
                try:
                    self._json(state.example(sid))
                except KeyError:
                    self._json({"error": f"unknown id {sid!r}"}, HTTPStatus.NOT_FOUND)
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/predict":
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0 or n > 64_000:
                    raise ValueError(f"invalid Content-Length: {n}")
                raw_bytes = self.rfile.read(n) if n > 0 else b"{}"
                body = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                sentence = body.get("sentence", "")
                if not isinstance(sentence, str) or not sentence.strip():
                    raise ValueError("sentence is empty")
                models = body.get("models")
                if models is not None and (
                    not isinstance(models, list) or not all(isinstance(k, str) for k in models)
                ):
                    raise ValueError("models must be a list of strings")
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._json(state.predict(sentence, models))

        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug("%s - " + fmt, self.address_string(), *args)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Vietnamese NER demo - three branches side by side")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--preload", action="store_true", help="load every model at start-up")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import os
    os.chdir(ROOT)                      # predictors use paths relative to the project root
    state = DemoState()
    if args.preload:
        for slot in state.slots.values():
            slot.get()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Demo NER: http://{args.host}:{args.port}  ({len(state.examples)} câu kiểm thử)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
