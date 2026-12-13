"""
tests_bilstm.py - Bộ unit test cho nhánh 1 (BiLSTM-Char-CRF - Thành viên 1).

Kiểm tra:
  1. Vocabulary: xây từ điển word/char/tag từ JSONL, giữ nguyên viết hoa, <PAD>/<UNK>, save/load.
  2. NERDataset & collate_ner_batch: đệm động theo lô, mask nhị phân, lengths, char_ids, max_seq_len=None.
  3. BiLSTMCRF (Baseline): kích thước emissions/forward, Masked CrossEntropyLoss bỏ qua padding,
     lan truyền ngược gradient (padding_idx không đổi), và giải mã decode đúng độ dài từng câu.
  4. CharEncoder (CharCNN & CharLSTM): kích thước đầu ra, mask token đệm bằng 0, lan truyền gradient.
  5. CRF: đối chiếu Forward (log-partition) và Viterbi với vét cạn trên câu ngắn,
     bất biến với padding, NLL >= 0, ràng buộc chuyển tiếp BIO và tích hợp toàn bộ BiLSTM-Char-CRF.
  6. BiLSTMCRFPredictor & predict(): căn chỉnh tọa độ ký tự (kể cả Unicode NFD, ngoặc kép cong),
     gọi VnCoreNLP an toàn với mã có '_', đầu vào rỗng và cache theo cấu hình/granularity.
"""
import itertools
import json
import math
import tempfile
import unicodedata
import unittest
from pathlib import Path
from typing import List
from unittest import mock

import torch
import yaml

from src.models.bilstm_crf.char_encoder import CharCNN, CharLSTM, build_char_encoder
from src.models.bilstm_crf.crf import CRF
from src.models.bilstm_crf.dataset import create_dataloader
from src.models.bilstm_crf.model import BiLSTMCRF
from src.models.bilstm_crf.vocab import PAD_IDX, UNK_IDX, Vocabulary


SAMPLE_RECORDS = [
    {
        "id": "phoner_word_train_00001",
        "dataset": "phoner_covid19",
        "granularity": "word",
        "tokens": ["Bệnh_nhân", "18", "tại", "Hà_Nội"],
        "tags": ["O", "B-PATIENT_ID", "O", "B-LOCATION"],
    },
    {
        "id": "phoner_word_train_00002",
        "dataset": "phoner_covid19",
        "granularity": "word",
        "tokens": ["Bệnh_nhân", "nam", "25", "tuổi", "điều_trị", "tại", "Bệnh_viện", "Nhiệt_đới"],
        "tags": ["O", "B-GENDER", "B-AGE", "O", "O", "O", "B-LOCATION", "I-LOCATION"],
    },
]


class TestBiLSTMBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.jsonl_path = str(Path(self.tmpdir.name) / "sample.jsonl")
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for rec in SAMPLE_RECORDS:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self.vocab = Vocabulary()
        self.vocab.build_from_jsonl(self.jsonl_path, min_word_freq=1)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_vocabulary_build_encode_and_roundtrip(self) -> None:
        self.assertEqual(self.vocab.word2idx["<PAD>"], PAD_IDX)
        self.assertEqual(self.vocab.word2idx["<UNK>"], UNK_IDX)
        self.assertIn("Hà_Nội", self.vocab.word2idx)
        self.assertNotIn("hà_nội", self.vocab.word2idx)  # Giữ nguyên hoa/thường

        # Encode từ đã biết và OOV
        encoded = self.vocab.encode_words(["Hà_Nội", "Từ_Ngoài_Từ_Điển"])
        self.assertEqual(encoded[1], UNK_IDX)
        self.assertNotEqual(encoded[0], UNK_IDX)

        # Round-trip encode/decode tags
        tags = ["O", "B-LOCATION", "I-LOCATION"]
        self.assertEqual(self.vocab.decode_tags(self.vocab.encode_tags(tags)), tags)

        # Round-trip save/load
        vocab_file = str(Path(self.tmpdir.name) / "vocab.json")
        self.vocab.save(vocab_file)
        loaded = Vocabulary.load(vocab_file)
        self.assertEqual(loaded.word2idx, self.vocab.word2idx)
        self.assertEqual(loaded.char2idx, self.vocab.char2idx)
        self.assertEqual(loaded.tag2idx, self.vocab.tag2idx)
        self.assertEqual(loaded.idx2tag, self.vocab.idx2tag)

    def test_vocabulary_vlsp_canonical_tag_order(self) -> None:
        from src.common.schema import VLSP_BIO_TAGS

        vlsp_path = str(Path(self.tmpdir.name) / "vlsp_sample.jsonl")
        with open(vlsp_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "id": "vlsp_word_train_00001",
                        "dataset": "vlsp",
                        "granularity": "word",
                        "tokens": ["Nguyễn_Văn_A", "tại", "Hà_Nội"],
                        "tags": ["B-PER", "O", "B-LOC"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        vlsp_vocab = Vocabulary()
        vlsp_vocab.build_from_jsonl(vlsp_path, min_word_freq=1)
        # Giữ nguyên thứ tự chuẩn VLSP_BIO_TAGS ("O": 0) kể cả khi tập nhỏ không chứa hết 9 nhãn
        self.assertEqual(vlsp_vocab.tag2idx["O"], 0)
        self.assertEqual(list(vlsp_vocab.tag2idx.keys()), list(VLSP_BIO_TAGS))

    def test_dataloader_dynamic_padding_and_mask(self) -> None:
        loader = create_dataloader(
            self.jsonl_path, self.vocab, batch_size=2, shuffle=False, max_seq_len=32, max_word_len=15
        )
        batch = next(iter(loader))

        # Câu 1 dài 4, câu 2 dài 8 -> max_seq_len trong batch phải là 8
        self.assertEqual(tuple(batch["word_ids"].shape), (2, 8))
        self.assertEqual(tuple(batch["tag_ids"].shape), (2, 8))
        self.assertEqual(tuple(batch["mask"].shape), (2, 8))
        self.assertEqual(batch["lengths"].tolist(), [4, 8])

        # Kiểm tra mask và padding của câu ngắn (câu 0)
        self.assertTrue(batch["mask"][0, :4].all().item())
        self.assertFalse(batch["mask"][0, 4:].any().item())
        self.assertTrue((batch["word_ids"][0, 4:] == PAD_IDX).all().item())

        # Kiểm tra char_ids có chiều (B, T, W)
        self.assertEqual(batch["char_ids"].ndim, 3)
        self.assertEqual(batch["char_ids"].shape[:2], (2, 8))

    def test_bilstm_forward_masked_loss_backward_and_decode(self) -> None:
        torch.manual_seed(42)
        loader = create_dataloader(self.jsonl_path, self.vocab, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        model = BiLSTMCRF(
            vocab_size=len(self.vocab.word2idx),
            num_tags=len(self.vocab.tag2idx),
            word_emb_dim=32,
            bilstm_hidden_dim=64,
            bilstm_num_layers=1,
            dropout=0.1,
        )

        # 1. Shape emissions & nn.Module.forward()
        emissions = model(batch["word_ids"], batch["lengths"])
        self.assertEqual(tuple(emissions.shape), (2, 8, len(self.vocab.tag2idx)))

        # 2. Masked CrossEntropyLoss phải bỏ qua hoàn toàn các vị trí padding (~mask), kể cả mask int
        model.eval()
        loss_orig = model.compute_loss(batch["word_ids"], batch["tag_ids"], batch["mask"], batch["lengths"])
        loss_int_mask = model.compute_loss(
            batch["word_ids"], batch["tag_ids"], batch["mask"].long(), batch["lengths"]
        )
        self.assertAlmostEqual(loss_orig.item(), loss_int_mask.item(), places=6)
        modified_tags = batch["tag_ids"].clone()
        modified_tags[0, 4:] = len(self.vocab.tag2idx) - 1  # Đổi nhãn tại vị trí padding
        loss_mod = model.compute_loss(batch["word_ids"], modified_tags, batch["mask"], batch["lengths"])
        self.assertAlmostEqual(loss_orig.item(), loss_mod.item(), places=6)

        # 3. Backward pass: gradient lan truyền tốt, padding_idx=0 giữ grad bằng 0
        model.train()
        loss = model.compute_loss(batch["word_ids"], batch["tag_ids"], batch["mask"], batch["lengths"])
        loss.backward()
        self.assertIsNotNone(model.hidden2tag.weight.grad)
        self.assertIsNotNone(model.word_embedding.weight.grad)
        self.assertEqual(model.word_embedding.weight.grad[PAD_IDX].abs().sum().item(), 0.0)

        # 4. Decode trả về đúng độ dài gốc (loại bỏ padding)
        model.eval()
        decoded = model.decode(batch["word_ids"], batch["mask"], batch["lengths"])
        self.assertEqual([len(seq) for seq in decoded], [4, 8])

    def test_dataloader_no_truncation_when_max_seq_len_none(self) -> None:
        loader_full = create_dataloader(
            self.jsonl_path, self.vocab, batch_size=2, shuffle=False, max_seq_len=None
        )
        batch_full = next(iter(loader_full))
        self.assertEqual(batch_full["lengths"].tolist(), [4, 8])

        loader_trunc = create_dataloader(
            self.jsonl_path, self.vocab, batch_size=2, shuffle=False, max_seq_len=3
        )
        batch_trunc = next(iter(loader_trunc))
        self.assertEqual(batch_trunc["lengths"].tolist(), [3, 3])

    def test_odd_hidden_dim_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BiLSTMCRF(vocab_size=10, num_tags=5, bilstm_hidden_dim=65)


class TestCharEncoderAndCRF(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.jsonl_path = str(Path(self.tmpdir.name) / "sample.jsonl")
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for rec in SAMPLE_RECORDS:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self.vocab = Vocabulary()
        self.vocab.build_from_jsonl(self.jsonl_path, min_word_freq=1)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_char_cnn_and_char_lstm_shapes_and_padding_mask(self) -> None:
        torch.manual_seed(42)
        loader = create_dataloader(self.jsonl_path, self.vocab, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        char_ids = batch["char_ids"]  # (2, 8, W)

        for enc_type, expected_dim in (("cnn", 16), ("lstm", 32)):
            cfg = {
                "char_encoder_type": enc_type,
                "char_emb_dim": 12,
                "char_hidden_dim": 16,
                "char_kernel_size": 3,
                "dropout": 0.1,
            }
            enc, out_dim = build_char_encoder(cfg, len(self.vocab.char2idx))
            self.assertEqual(out_dim, expected_dim)
            self.assertIsInstance(enc, CharCNN if enc_type == "cnn" else CharLSTM)

            enc.eval()
            out = enc(char_ids)
            self.assertEqual(tuple(out.shape), (2, 8, expected_dim))

            # Câu 0 có 4 token thật -> vị trí 4..7 là <PAD>, đầu ra phải bằng 0 tuyệt đối
            self.assertEqual(out[0, 4:].abs().sum().item(), 0.0)

            # Kiểm tra gradient lan truyền và PAD_IDX giữ grad = 0
            enc.train()
            loss = enc(char_ids).sum()
            loss.backward()
            self.assertIsNotNone(enc.char_embedding.weight.grad)
            self.assertEqual(enc.char_embedding.weight.grad[PAD_IDX].abs().sum().item(), 0.0)

    def test_char_cnn_invariant_to_char_padding(self) -> None:
        torch.manual_seed(0)
        enc = CharCNN(char_vocab_size=20, char_emb_dim=8, num_filters=12, kernel_size=3, dropout=0.0)
        # Đặt bias dương lớn để lộ lỗi nếu <PAD> chưa bị che trước max-pooling
        with torch.no_grad():
            enc.conv.bias.fill_(5.0)
        enc.eval()

        short_ids = torch.tensor([[[2, 3, 4, 0], [0, 0, 0, 0]]])  # (1, 2, 4)
        padded_ids = torch.zeros((1, 2, 16), dtype=torch.long)     # (1, 2, 16)
        padded_ids[:, :, :4] = short_ids

        out_short = enc(short_ids)
        out_padded = enc(padded_ids)
        self.assertTrue(torch.allclose(out_short, out_padded, atol=1e-6))
        self.assertEqual(out_padded[0, 1].abs().sum().item(), 0.0)
        self.assertFalse(torch.isnan(out_padded).any().item())

    def test_crf_bio_constrained_decode_prevents_invalid_transitions(self) -> None:
        idx2tag = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-LOC", 4: "I-LOC"}
        crf = CRF(num_tags=5, idx2tag=idx2tag, constrain_bio=True)
        with torch.no_grad():
            crf.start_transitions.zero_()
            crf.end_transitions.zero_()
            crf.transitions.zero_()

        # Cố tình đẩy emission cực lớn vào các nhãn I-* tại vị trí bất hợp lệ:
        # t=0: I-PER (cấm sau START), t=1: O, t=2: I-LOC (cấm sau O), t=3: B-PER, t=4: I-LOC (cấm sau B-PER)
        emissions = torch.zeros(1, 5, 5)
        emissions[0, 0, 2] = 50.0  # I-PER ở đầu câu
        emissions[0, 1, 0] = 50.0  # O
        emissions[0, 2, 4] = 50.0  # I-LOC sau O
        emissions[0, 3, 1] = 50.0  # B-PER
        emissions[0, 4, 4] = 50.0  # I-LOC sau B-PER
        mask = torch.ones(1, 5, dtype=torch.bool)

        # Giải mã có ràng buộc BIO phải loại bỏ 100% chuyển tiếp bất hợp lệ
        constrained_ids = crf.decode(emissions, mask, constrain_bio=True)[0]
        constrained_tags = [idx2tag[i] for i in constrained_ids]
        prev = "O"
        for tag in constrained_tags:
            if tag.startswith("I-"):
                self.assertNotEqual(prev, "O")
                self.assertEqual(prev[2:], tag[2:])
            prev = tag

        # Kiểm tra buffer non-persistent không làm thay đổi state_dict của checkpoint cũ
        self.assertNotIn("start_allowed", crf.state_dict())
        self.assertNotIn("trans_allowed", crf.state_dict())

    def test_crf_forward_and_viterbi_match_brute_force(self) -> None:
        torch.manual_seed(7)
        num_tags = 4
        crf = CRF(num_tags=num_tags)
        with torch.no_grad():
            crf.start_transitions.copy_(torch.randn(num_tags))
            crf.end_transitions.copy_(torch.randn(num_tags))
            crf.transitions.copy_(torch.randn(num_tags, num_tags))

        # Batch 3 câu với độ dài thật khác nhau: 1, 3, 4 (max_len = 4)
        lengths = [1, 3, 4]
        batch_size, max_len = len(lengths), max(lengths)
        emissions = torch.randn(batch_size, max_len, num_tags)
        tags = torch.randint(0, num_tags, (batch_size, max_len))
        mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for b, L in enumerate(lengths):
            mask[b, :L] = True

        # Tính vét cạn log Z(x) và chuỗi tối ưu cho từng câu
        brute_log_z = []
        brute_best_paths = []
        brute_gold_scores = []

        def seq_score(b_idx: int, seq: tuple) -> float:
            s = crf.start_transitions[seq[0]].item() + emissions[b_idx, 0, seq[0]].item()
            for t in range(1, len(seq)):
                s += crf.transitions[seq[t - 1], seq[t]].item() + emissions[b_idx, t, seq[t]].item()
            s += crf.end_transitions[seq[-1]].item()
            return s

        for b, L in enumerate(lengths):
            all_scores = []
            best_s, best_seq = -float("inf"), None
            for seq in itertools.product(range(num_tags), repeat=L):
                sc = seq_score(b, seq)
                all_scores.append(sc)
                if sc > best_s:
                    best_s, best_seq = sc, list(seq)
            m = max(all_scores)
            log_z = m + math.log(sum(math.exp(sc - m) for sc in all_scores))
            brute_log_z.append(log_z)
            brute_best_paths.append(best_seq)
            brute_gold_scores.append(seq_score(b, tuple(tags[b, :L].tolist())))

        # So sánh CRF với vét cạn
        nll_per_sent = crf(emissions, tags, mask, reduction="none")
        for b in range(batch_size):
            expected_nll = brute_log_z[b] - brute_gold_scores[b]
            self.assertAlmostEqual(nll_per_sent[b].item(), expected_nll, places=5)
            self.assertGreaterEqual(nll_per_sent[b].item(), -1e-6)

        decoded = crf.decode(emissions, mask)
        self.assertEqual(decoded, brute_best_paths)

    def test_crf_mask_ignores_padding(self) -> None:
        torch.manual_seed(11)
        num_tags = 5
        crf = CRF(num_tags=num_tags)
        emissions = torch.randn(2, 6, num_tags)
        tags = torch.randint(0, num_tags, (2, 6))
        mask = torch.tensor(
            [
                [True, True, False, False, False, False],
                [True, True, True, True, True, False],
            ]
        )

        loss_orig = crf(emissions, tags, mask)
        pred_orig = crf.decode(emissions, mask)

        # Thay đổi mạnh emissions và tags ở các vị trí padding (~mask)
        mod_emissions = emissions.clone()
        mod_tags = tags.clone()
        mod_emissions[~mask] = 999.0
        mod_tags[~mask] = num_tags - 1

        loss_mod = crf(mod_emissions, mod_tags, mask)
        pred_mod = crf.decode(mod_emissions, mask)

        self.assertAlmostEqual(loss_orig.item(), loss_mod.item(), places=6)
        self.assertEqual(pred_orig, pred_mod)

    def test_full_bilstm_char_crf_end_to_end(self) -> None:
        torch.manual_seed(42)
        loader = create_dataloader(self.jsonl_path, self.vocab, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        for enc_type in ("cnn", "lstm"):
            char_enc, char_out_dim = build_char_encoder(
                {
                    "char_encoder_type": enc_type,
                    "char_emb_dim": 12,
                    "char_hidden_dim": 16,
                    "char_kernel_size": 3,
                    "dropout": 0.1,
                },
                len(self.vocab.char2idx),
            )
            crf = CRF(num_tags=len(self.vocab.tag2idx))
            model = BiLSTMCRF(
                vocab_size=len(self.vocab.word2idx),
                num_tags=len(self.vocab.tag2idx),
                word_emb_dim=32,
                bilstm_hidden_dim=64,
                bilstm_num_layers=1,
                dropout=0.1,
                char_encoder=char_enc,
                char_out_dim=char_out_dim,
                crf=crf,
            )

            model.train()
            loss = model.compute_loss(
                batch["word_ids"],
                batch["tag_ids"],
                batch["mask"],
                batch["lengths"],
                char_ids=batch["char_ids"],
            )
            self.assertGreaterEqual(loss.item(), 0.0)
            loss.backward()
            self.assertIsNotNone(model.word_embedding.weight.grad)
            self.assertIsNotNone(model.char_encoder.char_embedding.weight.grad)
            self.assertIsNotNone(model.crf.transitions.grad)
            self.assertIsNotNone(model.crf.start_transitions.grad)
            self.assertIsNotNone(model.crf.end_transitions.grad)

            model.eval()
            preds = model.decode(
                batch["word_ids"],
                batch["mask"],
                batch["lengths"],
                char_ids=batch["char_ids"],
            )
            self.assertEqual([len(p) for p in preds], [4, 8])


class TestBiLSTMCRFPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.jsonl_path = str(self.tmp_path / "sample.jsonl")
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for rec in SAMPLE_RECORDS:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self.vocab = Vocabulary()
        self.vocab.build_from_jsonl(self.jsonl_path, min_word_freq=1)
        self.vocab.save(str(self.tmp_path / "vocab.json"))

        cfg = {
            "data": {"max_word_len": 25},
            "model": {
                "word_emb_dim": 16,
                "use_char_encoder": True,
                "char_encoder_type": "lstm",
                "char_emb_dim": 8,
                "char_hidden_dim": 10,
                "bilstm_hidden_dim": 32,
                "bilstm_num_layers": 1,
                "dropout": 0.1,
                "use_crf": True,
                "constrain_bio_decode": True,
            },
        }
        self.cfg_path = str(self.tmp_path / "cfg.yaml")
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        char_enc, char_dim = build_char_encoder(cfg["model"], len(self.vocab.char2idx))
        crf = CRF(
            num_tags=len(self.vocab.tag2idx),
            idx2tag=self.vocab.idx2tag,
            constrain_bio=True,
        )
        model = BiLSTMCRF(
            vocab_size=len(self.vocab.word2idx),
            num_tags=len(self.vocab.tag2idx),
            word_emb_dim=16,
            bilstm_hidden_dim=32,
            bilstm_num_layers=1,
            dropout=0.1,
            char_encoder=char_enc,
            char_out_dim=char_dim,
            crf=crf,
        )
        torch.save(model.state_dict(), self.tmp_path / "best_model.pt")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_align_tokens_to_offsets_with_underscores(self) -> None:
        from src.models.bilstm_crf.predictor import _align_tokens_to_offsets

        sent = "Bệnh nhân 18 điều trị tại Hà Nội ngày 24/7."
        tokens = ["Bệnh_nhân", "18", "điều_trị", "tại", "Hà_Nội", "ngày", "24/7", "."]
        offsets = _align_tokens_to_offsets(sent, tokens)
        self.assertEqual(len(offsets), len(tokens))
        self.assertEqual(sent[offsets[0][0] : offsets[0][1]], "Bệnh nhân")
        self.assertEqual(sent[offsets[4][0] : offsets[4][1]], "Hà Nội")
        self.assertEqual(sent[offsets[6][0] : offsets[6][1]], "24/7")

    def test_align_tokens_handles_curly_quotes_without_cursor_jump(self) -> None:
        from src.models.bilstm_crf.predictor import _align_tokens_to_offsets

        sent = '“Bệnh nhân 18” điều trị tại Hà Nội, nói "ổn".'
        # Giả lập VnCoreNLP chuẩn hóa ngoặc kép cong thành ASCII '"'
        tokens = ['"', "Bệnh_nhân", "18", '"', "điều_trị", "tại", "Hà_Nội", ",", "nói", '"', "ổn", '"', "."]
        offsets = _align_tokens_to_offsets(sent, tokens)
        self.assertEqual(sent[offsets[2][0] : offsets[2][1]], "18")
        self.assertEqual(sent[offsets[6][0] : offsets[6][1]], "Hà Nội")
        self.assertEqual(sent[offsets[10][0] : offsets[10][1]], "ổn")

    def test_predictor_interface_and_empty_inputs(self) -> None:
        from src.models.bilstm_crf.predictor import BiLSTMCRFPredictor

        # Lưu thêm config.json ngay trong checkpoint_dir để kiểm tra cơ chế tự nạp config
        with open(self.cfg_path, "r", encoding="utf-8") as f:
            cfg_obj = yaml.safe_load(f)
        (self.tmp_path / "config.json").write_text(
            json.dumps(cfg_obj, ensure_ascii=False), encoding="utf-8"
        )

        predictor = BiLSTMCRFPredictor(
            checkpoint_dir=str(self.tmp_path),
            config_path="non_existent_fallback.yaml",
            granularity="word",
            device="cpu",
            use_segmenter=False,
        )

        # Đầu vào rỗng không làm sập demo
        self.assertEqual(predictor.predict(""), [])
        self.assertEqual(predictor.predict("   "), [])

        # Kiểm tra get_model_info()
        info = predictor.get_model_info()
        self.assertEqual(info["model_name"], "BiLSTM-LSTM-CRF")
        self.assertEqual(info["granularity"], "word")
        self.assertEqual(info["num_labels"], len(self.vocab.tag2idx))

        # Suy luận câu có từ OOV và đối chiếu tọa độ ký tự
        sent = "Bệnh nhân 18 điều trị tại Hà Nội (Việt Nam)."
        detail = predictor.predict_detailed(sent)
        self.assertEqual(len(detail["tokens"]), len(detail["tags"]))
        for ent in detail["entities"]:
            self.assertEqual(set(ent.keys()), {"text", "type", "start", "end"})
            self.assertEqual(sent[ent["start"] : ent["end"]], ent["text"])

        # Câu đã tách từ sẵn có dấu '_' vẫn tách và căn chỉnh tọa độ chính xác
        seg_sent = "Bệnh_nhân 18 tại Hà_Nội."
        seg_detail = predictor.predict_detailed(seg_sent)
        self.assertEqual(seg_detail["tokens"], ["Bệnh_nhân", "18", "tại", "Hà_Nội", "."])
        for ent in seg_detail["entities"]:
            self.assertEqual(seg_sent[ent["start"] : ent["end"]], ent["text"])

        # Kiểm tra predict_tokens
        tags = predictor.predict_tokens(["Bệnh_nhân", "18", "tại", "Hà_Nội"])
        self.assertEqual(len(tags), 4)

    def test_tokenize_underscore_codes_still_call_segmenter(self) -> None:
        from src.models.bilstm_crf.predictor import BiLSTMCRFPredictor

        class _FakeSegmenter:
            def __init__(self) -> None:
                self.calls: List[str] = []

            def segment_text(self, text: str) -> List[str]:
                self.calls.append(text)
                return ["Bệnh_nhân", "COVID_19", "tại", "Hà_Nội", "."]

        fake_seg = _FakeSegmenter()
        predictor = BiLSTMCRFPredictor(
            checkpoint_dir=str(self.tmp_path),
            config_path=self.cfg_path,
            granularity="word",
            device="cpu",
            use_segmenter=True,
            segmenter=fake_seg,
        )

        # Câu chứa mã COVID_19, BN_416 hoặc định danh snake_case dài vẫn phải gọi VnCoreNLP
        toks_covid = predictor.tokenize("Bệnh nhân COVID_19 điều trị tại Hà Nội.")
        self.assertEqual(toks_covid, ["Bệnh_nhân", "COVID_19", "tại", "Hà_Nội", "."])
        self.assertEqual(len(fake_seg.calls), 1)

        predictor.tokenize("Mã BN_416 nhập viện tại Đà Nẵng.")
        self.assertEqual(len(fake_seg.calls), 2)

        predictor.tokenize("Lỗi ở hàm word_segmenter khi tách câu tại Bệnh viện Bạch Mai.")
        self.assertEqual(len(fake_seg.calls), 3)

        # Câu đã tách từ sẵn kiểu VnCoreNLP phải bypass segmenter
        toks_preseg = predictor.tokenize("Bệnh_nhân 18 điều_trị tại Hà_Nội.")
        self.assertEqual(toks_preseg, ["Bệnh_nhân", "18", "điều_trị", "tại", "Hà_Nội", "."])
        self.assertEqual(len(fake_seg.calls), 3)

        # Cờ presegmented=False ép gọi segmenter kể cả khi có từ ghép
        predictor.tokenize("Bệnh_nhân 18 tại Hà_Nội.", presegmented=False)
        self.assertEqual(len(fake_seg.calls), 4)

        # Cờ presegmented=True ép bỏ qua segmenter kể cả khi không có từ ghép
        toks_forced = predictor.tokenize("Bệnh nhân COVID_19 tại Hà Nội.", presegmented=True)
        self.assertEqual(toks_forced, ["Bệnh", "nhân", "COVID_19", "tại", "Hà", "Nội", "."])
        self.assertEqual(len(fake_seg.calls), 4)

    def test_crf_length_one_batch_and_nfd_alignment_and_predict_cache(self) -> None:
        from src.models.bilstm_crf import predictor as bilstm_pred_mod
        from src.models.bilstm_crf.predictor import _align_tokens_to_offsets

        # 1. Batch toàn câu độ dài 1 (seq_len == 1) trên CRF
        crf = CRF(num_tags=3)
        em = torch.randn(2, 1, 3)
        tags = torch.randint(0, 3, (2, 1))
        mask = torch.ones(2, 1, dtype=torch.bool)
        loss = crf(em, tags, mask)
        self.assertFalse(torch.isnan(loss).item())
        self.assertEqual([len(p) for p in crf.decode(em, mask)], [1, 1])

        # 2. Căn chỉnh Unicode NFD trả về đúng lát cắt trong chuỗi gốc
        nfd_sent = unicodedata.normalize("NFD", "Bệnh nhân tại Hà Nội.")
        offs = _align_tokens_to_offsets(nfd_sent, ["Bệnh_nhân", "tại", "Hà_Nội", "."])
        self.assertEqual(unicodedata.normalize("NFC", nfd_sent[offs[2][0] : offs[2][1]]), "Hà Nội")

        # 3. Module-level predict() reload khi chuyển granularity="syllable" -> None
        with open(self.cfg_path, "r", encoding="utf-8") as f:
            cfg_obj = yaml.safe_load(f)
        (self.tmp_path / "config.json").write_text(
            json.dumps(cfg_obj, ensure_ascii=False), encoding="utf-8"
        )
        created: List[object] = []

        class _StubPredictor(bilstm_pred_mod.BiLSTMCRFPredictor):
            def __init__(self, **kw):
                super().__init__(use_segmenter=False, **kw)
                created.append(kw.get("granularity"))

        with mock.patch.object(bilstm_pred_mod, "BiLSTMCRFPredictor", _StubPredictor), \
                mock.patch.object(bilstm_pred_mod, "_DEFAULT_PREDICTOR", None), \
                mock.patch.object(bilstm_pred_mod, "_DEFAULT_PREDICTOR_KEY", None):
            bilstm_pred_mod.predict("Hà Nội", checkpoint_dir=str(self.tmp_path), granularity="syllable")
            bilstm_pred_mod.predict("Hà Nội", checkpoint_dir=str(self.tmp_path), granularity="syllable")
            bilstm_pred_mod.predict("Hà Nội", checkpoint_dir=str(self.tmp_path))
        self.assertEqual(created, ["syllable", None])


if __name__ == "__main__":
    unittest.main()
