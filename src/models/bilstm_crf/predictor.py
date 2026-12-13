"""
predictor.py - Đóng gói mô hình BiLSTM-Char-CRF (Nhánh 1 - TV1) thành giao diện suy luận
thống nhất cho Demo (demo/app.py) và đánh giá.

Giao diện chuẩn khớp với TV2 & TV3:
    predict(sentence: str) -> List[Dict[str, Any]]
    Mỗi thực thể: {"text": str, "type": str, "start": int, "end": int}
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from src.common.logger import DEFAULT_LOG_DIR
from src.common.metrics import extract_entities
from src.common.word_segmenter import WordSegmenter, get_segmenter
from src.models.bilstm_crf.char_encoder import build_char_encoder
from src.models.bilstm_crf.crf import CRF
from src.models.bilstm_crf.model import BiLSTMCRF
from src.models.bilstm_crf.vocab import PAD_IDX, Vocabulary

logger = logging.getLogger(__name__)

# Danh mục checkpoint mặc định của Nhánh 1 để TV3 dễ tích hợp vào demo/app.py
PRESET_CHECKPOINTS: Dict[str, str] = {
    "bilstm_phoner_word": "outputs/checkpoints/bilstm_crf/ablation_bilstm_char_lstm_crf",
    "bilstm_phoner_syllable": "outputs/checkpoints/bilstm_crf/w5_bilstm_char_lstm_crf_phoner_syllable",
    "bilstm_vlsp_word": "outputs/checkpoints/bilstm_crf/w5_bilstm_char_lstm_crf_vlsp_word",
    "bilstm_vlsp_syllable": "outputs/checkpoints/bilstm_crf/w5_bilstm_char_lstm_crf_vlsp_syllable",
}

_PUNCT_EDGE_RE = re.compile(r"""^([(\[{"'“‘«]+)?(.*?)([)\]},"';:!?…”’»]+)?$""")
# Từ ghép thuần chữ cái kiểu VnCoreNLP (loại mã chứa số như COVID_19, BN_416, _01)
_COMPOUND_WORD_RE = re.compile(r"^[A-Za-zÀ-ỹĐđ]+(?:_[A-Za-zÀ-ỹĐđ]+)+$")
_VI_DIACRITIC_RE = re.compile(r"[À-ỹĐđ]")


def _is_presegmented_word_text(sentence: str) -> bool:
    """Nhận diện văn bản đã tách từ sẵn bằng dấu '_' (tránh nhầm mã số như COVID_19, BN_416)."""
    if "_" not in sentence:
        return False
    tokens = _simple_tokenize(sentence)
    word_tokens = [t for t in tokens if any(ch.isalnum() for ch in t)]
    if not word_tokens:
        return False
    compounds = [t for t in word_tokens if _COMPOUND_WORD_RE.match(t)]
    if not compounds:
        return False
    if len(compounds) >= 2:
        return True
    # Chỉ có 1 token chữ_chữ: coi là đã tách từ nếu câu ngắn hoặc token có dấu tiếng Việt
    return len(word_tokens) <= 4 or bool(_VI_DIACRITIC_RE.search(compounds[0]))


def _simple_tokenize(raw_text: str) -> List[str]:
    """Tách âm tiết và dấu câu cơ bản (dùng cho mức syllable hoặc fallback khi thiếu VnCoreNLP)."""
    tokens: List[str] = []
    for piece in raw_text.strip().split():
        if not piece:
            continue
        m = _PUNCT_EDGE_RE.match(piece)
        if not m:
            tokens.append(piece)
            continue
        lead, core, trail = m.group(1) or "", m.group(2) or "", m.group(3) or ""
        if lead:
            tokens.extend(list(lead))
        if core:
            if core.endswith(".") and len(core) > 1 and not core.endswith(".."):
                stem = core[:-1]
                if (len(stem) <= 2 and stem.isupper()) or "." in stem:
                    tokens.append(core)
                else:
                    tokens.extend([stem, "."])
            else:
                tokens.append(core)
        if trail:
            tokens.extend(list(trail))
    return tokens


def _nfc_with_map(text: str) -> Tuple[str, List[int]]:
    """Chuẩn hóa văn bản sang NFC và giữ bảng ánh xạ chỉ số ký tự về chuỗi gốc."""
    if unicodedata.is_normalized("NFC", text):
        return text, list(range(len(text) + 1))
    nfc_chars: List[str] = []
    idx_map: List[int] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]) != 0:
            j += 1
        for ch in unicodedata.normalize("NFC", text[i:j]):
            nfc_chars.append(ch)
            idx_map.append(i)
        i = j
    idx_map.append(n)
    return "".join(nfc_chars), idx_map


def _align_tokens_to_offsets(sentence: str, tokens: List[str]) -> List[Tuple[int, int]]:
    """Ánh xạ từng token (kể cả từ ghép có '_') về tọa độ ký tự (start, end) an toàn trong câu gốc."""
    spans: List[Tuple[int, int]] = []
    quote_map = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
    norm_sent, idx_map = _nfc_with_map(sentence.translate(quote_map))
    norm_sent_lower = norm_sent.lower()
    n = len(norm_sent)
    cursor = 0

    for tok in tokens:
        while cursor < n and norm_sent[cursor].isspace():
            cursor += 1

        tok_norm = unicodedata.normalize("NFC", tok.translate(quote_map))
        clean_chars = [ch for ch in tok_norm if not ch.isspace() and ch != "_"]
        if not clean_chars:
            tok_start = cursor
            while cursor < n and norm_sent[cursor] == "_":
                cursor += 1
            spans.append((idx_map[tok_start], idx_map[cursor]))
            continue

        scan = cursor
        tok_start = -1
        matched = True
        for ch in clean_chars:
            while scan < n and (norm_sent[scan].isspace() or norm_sent[scan] == "_"):
                scan += 1
            ch_low = ch.lower()
            if scan < n and norm_sent_lower[scan] == ch_low:
                if tok_start == -1:
                    tok_start = scan
                scan += 1
            else:
                look = norm_sent_lower.find(ch_low, scan, min(n, scan + 8))
                if look != -1:
                    if tok_start == -1:
                        tok_start = look
                    scan = look + 1
                else:
                    matched = False
                    break

        if matched and tok_start != -1:
            spans.append((idx_map[tok_start], idx_map[scan]))
            cursor = scan
        else:
            end_fallback = min(n, cursor + len(clean_chars))
            spans.append((idx_map[cursor], idx_map[end_fallback]))
            cursor = end_fallback

    return spans


class BiLSTMCRFPredictor:
    """Bộ suy luận chuẩn hóa cho nhánh BiLSTM-Char-CRF (Thành viên 1)."""

    def __init__(
        self,
        checkpoint_dir: str = PRESET_CHECKPOINTS["bilstm_phoner_word"],
        config_path: str = "configs/bilstm_crf.yaml",
        granularity: Optional[str] = None,
        device: Optional[str] = None,
        use_segmenter: bool = True,
        segmenter: Optional[WordSegmenter] = None,
    ) -> None:
        resolved_dir = PRESET_CHECKPOINTS.get(str(checkpoint_dir), str(checkpoint_dir))
        self.ckpt_dir = Path(resolved_dir)
        self.config_path = str(config_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Ưu tiên nạp config.json đi kèm checkpoint (hoặc trong outputs/logs/<exp_name>/)
        ckpt_cfg = self.ckpt_dir / "config.json"
        log_cfg = DEFAULT_LOG_DIR / self.ckpt_dir.name / "config.json"
        if ckpt_cfg.exists():
            self.cfg = json.loads(ckpt_cfg.read_text(encoding="utf-8"))
        elif log_cfg.exists():
            self.cfg = json.loads(log_cfg.read_text(encoding="utf-8"))
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f)

        self.granularity = granularity or self.cfg.get("data", {}).get("granularity", "word")
        self.dataset = self.cfg.get("data", {}).get("dataset", "phoner_covid19")

        vocab_path = self.ckpt_dir / "vocab.json"
        weights_path = self.ckpt_dir / "best_model.pt"
        if not vocab_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy best_model.pt hoặc vocab.json trong thư mục: {self.ckpt_dir}"
            )

        self.vocab = Vocabulary.load(str(vocab_path))
        self.max_word_len = int(self.cfg.get("data", {}).get("max_word_len", 25))
        self.model = self._build_and_load_model(weights_path)
        self._segmenter = segmenter

        if self.granularity == "word" and use_segmenter and self._segmenter is None:
            try:
                self._segmenter = get_segmenter()
            except Exception as exc:
                logger.warning(
                    "Không khởi tạo được VnCoreNLP (%s); tự chuyển sang tách token cơ bản.", exc
                )

    def _build_and_load_model(self, weights_path: Path) -> BiLSTMCRF:
        model_cfg = self.cfg["model"]
        char_encoder, char_out_dim = None, 0
        if model_cfg.get("use_char_encoder", True):
            char_encoder, char_out_dim = build_char_encoder(model_cfg, len(self.vocab.char2idx))

        crf_layer = None
        if model_cfg.get("use_crf", True):
            crf_layer = CRF(
                num_tags=len(self.vocab.tag2idx),
                idx2tag=self.vocab.idx2tag,
                constrain_bio=model_cfg.get("constrain_bio_decode", True),
            )

        model = BiLSTMCRF(
            vocab_size=len(self.vocab.word2idx),
            num_tags=len(self.vocab.tag2idx),
            word_emb_dim=model_cfg["word_emb_dim"],
            bilstm_hidden_dim=model_cfg["bilstm_hidden_dim"],
            bilstm_num_layers=model_cfg["bilstm_num_layers"],
            dropout=model_cfg["dropout"],
            char_encoder=char_encoder,
            char_out_dim=char_out_dim,
            crf=crf_layer,
        ).to(self.device)

        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model

    def tokenize(self, sentence: str, presegmented: Optional[bool] = None) -> List[str]:
        if not isinstance(sentence, str) or not sentence.strip():
            return []
        # Chỉ bỏ qua VnCoreNLP khi người gọi đánh dấu presegmented=True hoặc phát hiện rõ từ ghép dạng từ_ghép
        is_preseg = (
            presegmented
            if presegmented is not None
            else (self.granularity == "word" and _is_presegmented_word_text(sentence))
        )
        if self.granularity == "word" and is_preseg:
            return _simple_tokenize(sentence)
        if self.granularity == "word" and self._segmenter is not None:
            try:
                return self._segmenter.segment_text(sentence)
            except Exception as exc:
                logger.warning("Lỗi VnCoreNLP khi tách từ (%s); dùng fallback cơ bản.", exc)
        return _simple_tokenize(sentence)

    @torch.inference_mode()
    def predict_tokens(self, tokens: List[str]) -> List[str]:
        """Nhận danh sách token đã tách và trả về chuỗi nhãn BIO tương ứng."""
        if not tokens:
            return []

        word_ids_list = self.vocab.encode_words(tokens)
        char_ids_list = self.vocab.encode_chars(tokens, max_word_len=self.max_word_len)
        seq_len = len(word_ids_list)
        max_w = max(3, max((len(c) for c in char_ids_list), default=3))

        word_ids = torch.tensor([word_ids_list], dtype=torch.long, device=self.device)
        char_ids_cpu = torch.full((1, seq_len, max_w), PAD_IDX, dtype=torch.long)
        for j, chars in enumerate(char_ids_list):
            char_ids_cpu[0, j, : len(chars)] = torch.tensor(chars, dtype=torch.long)
        char_ids = char_ids_cpu.to(self.device)

        mask = torch.ones((1, seq_len), dtype=torch.bool, device=self.device)
        lengths = torch.tensor([seq_len], dtype=torch.long, device=self.device)

        pred_ids = self.model.decode(word_ids, mask, lengths, char_ids=char_ids)[0]
        return self.vocab.decode_tags(pred_ids)

    def predict_detailed(
        self, sentence: str, presegmented: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Trả về đầy đủ tokens, chuỗi nhãn BIO và danh sách thực thể đã căn chỉnh tọa độ."""
        if not isinstance(sentence, str) or not sentence.strip():
            return {"sentence": sentence or "", "tokens": [], "tags": [], "entities": []}

        tokens = self.tokenize(sentence, presegmented=presegmented)
        tags = self.predict_tokens(tokens)
        offsets = _align_tokens_to_offsets(sentence, tokens)

        entities: List[Dict[str, Any]] = []
        for s_tok, e_tok, etype in sorted(extract_entities(tags)):
            char_start = offsets[s_tok][0]
            char_end = offsets[e_tok - 1][1]
            entities.append(
                {
                    "text": sentence[char_start:char_end],
                    "type": etype,
                    "start": char_start,
                    "end": char_end,
                }
            )

        return {
            "sentence": sentence,
            "tokens": tokens,
            "tags": tags,
            "entities": entities,
        }

    def predict(
        self, sentence: str, presegmented: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """Hàm suy luận chuẩn cho demo/app.py."""
        return self.predict_detailed(sentence, presegmented=presegmented)["entities"]

    def get_model_info(self) -> Dict[str, Any]:
        """Trả về metadata mô hình phục vụ hiển thị trên giao diện Demo."""
        mcfg = self.cfg.get("model", {})
        char_part = mcfg.get("char_encoder_type", "none").upper() if mcfg.get("use_char_encoder", True) else "NoChar"
        crf_part = "CRF" if mcfg.get("use_crf", True) else "Softmax"
        return {
            "model_name": f"BiLSTM-{char_part}-{crf_part}",
            "dataset": self.dataset,
            "granularity": self.granularity,
            "num_labels": len(self.vocab.tag2idx),
            "entity_types": sorted({t[2:] for t in self.vocab.tag2idx if t != "O" and "-" in t}),
            "device": str(self.device),
            "checkpoint_dir": str(self.ckpt_dir),
        }


# Singleton cache để hàm predict(sentence) cấp module không nạp lại mô hình nhiều lần
_DEFAULT_PREDICTOR: Optional[BiLSTMCRFPredictor] = None
_DEFAULT_PREDICTOR_KEY: Optional[Tuple[str, str, Optional[str]]] = None


def load_predictor(
    name_or_path: str = "bilstm_phoner_word",
    config_path: str = "configs/bilstm_crf.yaml",
    granularity: Optional[str] = None,
    device: Optional[str] = None,
    use_segmenter: bool = True,
    segmenter: Optional[WordSegmenter] = None,
) -> BiLSTMCRFPredictor:
    """Hàm tiện ích đồng bộ với Nhánh 2 cho TV3 nạp nhanh theo tên preset hoặc đường dẫn."""
    return BiLSTMCRFPredictor(
        checkpoint_dir=name_or_path,
        config_path=config_path,
        granularity=granularity,
        device=device,
        use_segmenter=use_segmenter,
        segmenter=segmenter,
    )


def predict(
    sentence: str,
    checkpoint_dir: str = PRESET_CHECKPOINTS["bilstm_phoner_word"],
    config_path: str = "configs/bilstm_crf.yaml",
    granularity: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Hàm chuẩn cấp module: predict(sentence: str) -> List[Dict]."""
    global _DEFAULT_PREDICTOR, _DEFAULT_PREDICTOR_KEY
    resolved = str(Path(PRESET_CHECKPOINTS.get(str(checkpoint_dir), str(checkpoint_dir))))
    key = (resolved, str(config_path), granularity)
    if _DEFAULT_PREDICTOR is None or _DEFAULT_PREDICTOR_KEY != key:
        _DEFAULT_PREDICTOR = BiLSTMCRFPredictor(
            checkpoint_dir=resolved,
            config_path=config_path,
            granularity=granularity,
        )
        _DEFAULT_PREDICTOR_KEY = key
    return _DEFAULT_PREDICTOR.predict(sentence)


if __name__ == "__main__":
    sample = "Bệnh nhân 416 là nam, 57 tuổi, điều trị tại Bệnh viện Đà Nẵng ngày 24/7."
    print("Câu vào:", sample)
    print("Thực thể:", predict(sample))
