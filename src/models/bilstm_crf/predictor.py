"""
predictor.py - Đóng gói mô hình BiLSTM-Char-CRF (Nhánh 1 - TV1) thành giao diện suy luận
thống nhất cho Demo (demo/app.py) và đánh giá.

Giao diện chuẩn khớp với TV2 & TV3:
    predict(sentence: str) -> List[Dict[str, Any]]
    Mỗi thực thể: {"text": str, "type": str, "start": int, "end": int}
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from src.common.metrics import extract_entities
from src.common.word_segmenter import get_segmenter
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


def _align_tokens_to_offsets(sentence: str, tokens: List[str]) -> List[Tuple[int, int]]:
    """Ánh xạ từng token (kể cả từ ghép có '_') về tọa độ ký tự (start, end) trong câu gốc."""
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    n = len(sentence)

    for tok in tokens:
        pieces = [p for p in tok.split("_") if p] or [tok]
        start_idx: Optional[int] = None
        end_idx: int = cursor

        for piece in pieces:
            pos = sentence.find(piece, cursor)
            if pos == -1:
                pos = sentence.lower().find(piece.lower(), cursor)
            if pos != -1:
                if start_idx is None:
                    start_idx = pos
                cursor = pos + len(piece)
                end_idx = cursor

        if start_idx is None:
            start_idx = min(cursor, n)
            end_idx = start_idx
        offsets.append((start_idx, end_idx))

    return offsets


class BiLSTMCRFPredictor:
    """Bộ suy luận chuẩn hóa cho nhánh BiLSTM-Char-CRF (Thành viên 1)."""

    def __init__(
        self,
        checkpoint_dir: str = PRESET_CHECKPOINTS["bilstm_phoner_word"],
        config_path: str = "configs/bilstm_crf.yaml",
        granularity: str = "word",
        device: Optional[str] = None,
        use_segmenter: bool = True,
    ) -> None:
        self.ckpt_dir = Path(checkpoint_dir)
        self.granularity = granularity
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        vocab_path = self.ckpt_dir / "vocab.json"
        weights_path = self.ckpt_dir / "best_model.pt"
        if not vocab_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy best_model.pt hoặc vocab.json trong thư mục: {self.ckpt_dir}"
            )

        self.vocab = Vocabulary.load(str(vocab_path))
        self.max_word_len = int(self.cfg["data"].get("max_word_len", 25))
        self.model = self._build_and_load_model(weights_path)
        self._segmenter = None

        if self.granularity == "word" and use_segmenter:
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

    def tokenize(self, sentence: str) -> List[str]:
        if not isinstance(sentence, str) or not sentence.strip():
            return []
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
        char_ids = torch.full((1, seq_len, max_w), PAD_IDX, dtype=torch.long, device=self.device)
        for j, chars in enumerate(char_ids_list):
            char_ids[0, j, : len(chars)] = torch.tensor(chars, dtype=torch.long, device=self.device)

        mask = torch.ones((1, seq_len), dtype=torch.bool, device=self.device)
        lengths = torch.tensor([seq_len], dtype=torch.long, device=self.device)

        pred_ids = self.model.decode(word_ids, mask, lengths, char_ids=char_ids)[0]
        return self.vocab.decode_tags(pred_ids)

    def predict_detailed(self, sentence: str) -> Dict[str, Any]:
        """Trả về đầy đủ tokens, chuỗi nhãn BIO và danh sách thực thể đã căn chỉnh tọa độ."""
        if not isinstance(sentence, str) or not sentence.strip():
            return {"sentence": sentence or "", "tokens": [], "tags": [], "entities": []}

        tokens = self.tokenize(sentence)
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

    def predict(self, sentence: str) -> List[Dict[str, Any]]:
        """Hàm suy luận chuẩn cho demo/app.py."""
        return self.predict_detailed(sentence)["entities"]


# Singleton cache để hàm predict(sentence) cấp module không nạp lại mô hình nhiều lần
_DEFAULT_PREDICTOR: Optional[BiLSTMCRFPredictor] = None


def predict(
    sentence: str,
    checkpoint_dir: str = PRESET_CHECKPOINTS["bilstm_phoner_word"],
    config_path: str = "configs/bilstm_crf.yaml",
    granularity: str = "word",
) -> List[Dict[str, Any]]:
    """Hàm chuẩn cấp module: predict(sentence: str) -> List[Dict]."""
    global _DEFAULT_PREDICTOR
    if (
        _DEFAULT_PREDICTOR is None
        or str(_DEFAULT_PREDICTOR.ckpt_dir) != str(Path(checkpoint_dir))
        or _DEFAULT_PREDICTOR.granularity != granularity
    ):
        _DEFAULT_PREDICTOR = BiLSTMCRFPredictor(
            checkpoint_dir=checkpoint_dir,
            config_path=config_path,
            granularity=granularity,
        )
    return _DEFAULT_PREDICTOR.predict(sentence)


if __name__ == "__main__":
    sample = "Bệnh nhân 416 là nam, 57 tuổi, điều trị tại Bệnh viện Đà Nẵng ngày 24/7."
    print("Câu vào:", sample)
    print("Thực thể:", predict(sample))
