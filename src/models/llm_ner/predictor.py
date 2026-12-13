"""LLM branch (TV3) wrapped in the demo interface shared with branches 1 and 2:

    predict(sentence: str) -> [{"text", "type", "start", "end"}]   (character offsets, end exclusive)
    predict_detailed(sentence) -> {"sentence", "tokens", "tags", "entities", "status", "issues"}

Same pipeline as the experiments (run_zeroshot.py): tokens -> BM25 examples from the training
set -> prompt -> Gemini (disk cache) -> postprocess -> BIO tags. Raw text is word-segmented with
VnCoreNLP when it is available, else split into syllables and punctuation.

    from src.models.llm_ner.predictor import LLMPredictor, load_predictor, predict
    LLMPredictor(n_shot=10).predict("Bệnh nhân 416 điều trị tại Bệnh viện Chợ Rẫy.")
    predict("Bệnh nhân 416 điều trị tại Bệnh viện Chợ Rẫy.")      # module level, predictor cached
Needs GEMINI_API_KEY (or an injected client).
"""
from __future__ import annotations

import copy
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.common.metrics import extract_entities

from .postprocess import postprocess
from .prompt_templates import TYPE_SETS, build_messages
from .run_zeroshot import make_client, make_retriever

log = logging.getLogger("llm.predictor")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = str(PROJECT_ROOT / "configs" / "llm_fewshot.yaml")
_TOKEN_RE = re.compile(r"\w+(?:[.,:/\-]\w+)*|[^\w\s]", re.UNICODE)


_QUOTE_MAP = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})


def normalize_quotes(text: str) -> str:
    """Curly quotes -> straight quotes, one character each. VnCoreNLP returns straight quotes,
    so without this a token `"` is not found in a sentence typed with “ ” and its span is empty."""
    return text.translate(_QUOTE_MAP)


def simple_tokenize(text: str) -> List[str]:
    """Syllables and punctuation, keeping '12/3', '28-9', 'TP.HCM' together."""
    return _TOKEN_RE.findall(text)


def _nfc_with_map(text: str) -> Tuple[str, List[int]]:
    """Normalize text to NFC while mapping each NFC char index back to original char index."""
    if unicodedata.is_normalized("NFC", text):
        return text, list(range(len(text) + 1))
    nfc_chars: List[str] = []
    idx_map: List[int] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]) != 0:
            j += 1
        chunk_nfc = unicodedata.normalize("NFC", text[i:j])
        for ch in chunk_nfc:
            nfc_chars.append(ch)
            idx_map.append(i)
        i = j
    idx_map.append(n)
    return "".join(nfc_chars), idx_map


def align_tokens(sentence: str, tokens: Sequence[str]) -> List[Tuple[int, int]]:
    """Character span of every token in `sentence` (syllables of a word joined by '_' may be
    separated by spaces in the raw text). A token that cannot be found gets an empty span."""
    norm_sent, idx_map = _nfc_with_map(normalize_quotes(sentence))
    spans, cur = [], 0
    for tok in tokens:
        tok = unicodedata.normalize("NFC", normalize_quotes(tok))
        parts = [p for p in tok.split("_") if p] or [tok]
        pat = r"[\s_]*".join(re.escape(p) for p in parts)
        window_end = min(len(norm_sent), cur + max(48, len(tok) * 4))
        m = re.compile(pat).search(norm_sent, cur, window_end)
        if m:
            spans.append((idx_map[m.start()], idx_map[m.end()]))
            cur = m.end()
        else:
            orig_cur = idx_map[cur]
            spans.append((orig_cur, orig_cur))
    return spans


def entities_from_tags(sentence: str, tokens: Sequence[str], tags: Sequence[str]) -> List[Dict[str, Any]]:
    """BIO tags -> entities with character offsets in `sentence` (same convention as metrics.py)."""
    if not sentence or not tokens or not tags:
        return []
    offs = align_tokens(sentence, tokens)
    out = []
    for s, e, etype in sorted(extract_entities(list(tags))):
        if s < 0 or e <= s or e > len(offs):
            continue
        start, end = offs[s][0], offs[e - 1][1]
        out.append({"text": sentence[start:end], "type": etype, "start": start, "end": end})
    return out


class LLMPredictor:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, n_shot: Optional[int] = 10,
                 selection: Optional[str] = "bm25", client: Any = None, segmenter: Any = None,
                 use_segmenter: bool = True):
        cfg_p = Path(config_path)
        if not cfg_p.exists() and not cfg_p.is_absolute() and (PROJECT_ROOT / cfg_p).exists():
            cfg_p = PROJECT_ROOT / cfg_p
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg)
        if n_shot is not None:
            cfg["prompt"]["n_shot"] = n_shot
        if selection is not None:
            cfg["prompt"]["selection"] = selection
        train_p = cfg.get("data", {}).get("train_path")
        if train_p and not Path(train_p).exists() and not Path(train_p).is_absolute():
            alt_train = PROJECT_ROOT / train_p
            if alt_train.exists():
                cfg["data"]["train_path"] = str(alt_train)
        self.cfg = cfg
        self.types = TYPE_SETS[cfg["data"]["dataset"]]
        self.n_shot = int(cfg["prompt"].get("n_shot") or 0)
        self.client = client if client is not None else make_client(cfg)
        train_exists = bool(cfg.get("data", {}).get("train_path") and Path(cfg["data"]["train_path"]).exists())
        if self.n_shot > 0 and not train_exists:
            log.warning("Train pool %r missing; falling back to zero-shot prediction.", cfg.get("data", {}).get("train_path"))
            self.retriever = None
        else:
            self.retriever = make_retriever(cfg)
        self._segmenter = segmenter
        self._use_segmenter = use_segmenter

    def tokenize(self, sentence: str) -> List[str]:
        if self._use_segmenter:
            try:
                if self._segmenter is None:
                    from src.common.word_segmenter import get_segmenter
                    self._segmenter = get_segmenter()
                toks = self._segmenter.segment_text(sentence)
                if toks:
                    return toks
            except Exception as exc:                       # no Java / VnCoreNLP
                log.warning("VnCoreNLP unavailable (%s); using syllable tokens", exc)
                if self._segmenter is None:
                    self._use_segmenter = False
        return simple_tokenize(sentence)

    def predict_detailed(self, sentence: str) -> Dict[str, Any]:
        if not isinstance(sentence, str) or not sentence.strip():
            return {"sentence": sentence or "", "tokens": [], "tags": [], "entities": [],
                    "status": "empty", "issues": []}
        tokens = self.tokenize(sentence)
        examples = self.retriever.select(tokens, self.n_shot) if self.retriever else None
        pcfg, ppcfg = self.cfg["prompt"], self.cfg["postprocess"]
        system, prompt = build_messages(tokens, include_guidelines=pcfg["include_guidelines"],
                                        entity_types=self.types, examples=examples)
        r = self.client.generate(prompt, system=system, json_mode=self.cfg["model"]["json_mode"])
        finish_reason = r.finish_reason or "UNKNOWN"
        failure = None if finish_reason == "STOP" else "finish_" + finish_reason.lower().split(":")[0]
        res = postprocess(tokens, r.text, list(self.types), repeat=ppcfg["repeat"],
                          case_fallback=ppcfg["case_fallback"], failure_reason=failure)
        return {"sentence": sentence, "tokens": tokens, "tags": res.tags,
                "entities": entities_from_tags(sentence, tokens, res.tags),
                "status": res.status, "issues": res.issues}

    def predict(self, sentence: str) -> List[Dict[str, Any]]:
        return self.predict_detailed(sentence)["entities"]

    def get_model_info(self) -> Dict[str, Any]:
        m = self.cfg["model"]
        sel = self.cfg["prompt"].get("selection") if self.n_shot else None
        return {"model_name": m["name"], "thinking": m.get("thinking"), "n_shot": self.n_shot,
                "selection": sel, "dataset": self.cfg["data"]["dataset"]}


# ----------------------------------------------------------------- module-level interface
# Same two entry points as src.models.bilstm_crf.predictor and src.models.pretrained.predictor.
_DEFAULT_PREDICTOR: Optional[LLMPredictor] = None
_DEFAULT_KEY: Optional[Tuple[str, Optional[int], Optional[str]]] = None


def load_predictor(config_path: str | Path = DEFAULT_CONFIG, n_shot: Optional[int] = 10,
                   selection: Optional[str] = "bm25", client: Any = None, segmenter: Any = None,
                   use_segmenter: bool = True) -> LLMPredictor:
    """Best configuration of the report by default: 10 demonstrations chosen with BM25."""
    return LLMPredictor(config_path=config_path, n_shot=n_shot, selection=selection,
                        client=client, segmenter=segmenter, use_segmenter=use_segmenter)


def predict(sentence: str, config_path: str | Path = DEFAULT_CONFIG, n_shot: Optional[int] = 10,
            selection: Optional[str] = "bm25") -> List[Dict[str, Any]]:
    """predict(sentence) -> [{"text", "type", "start", "end"}]; the predictor is built once and
    reused while the arguments stay the same. Needs GEMINI_API_KEY."""
    global _DEFAULT_PREDICTOR, _DEFAULT_KEY
    key = (str(config_path), n_shot, selection)
    if _DEFAULT_PREDICTOR is None or _DEFAULT_KEY != key:
        _DEFAULT_PREDICTOR = load_predictor(config_path, n_shot, selection)
        _DEFAULT_KEY = key
    return _DEFAULT_PREDICTOR.predict(sentence)
