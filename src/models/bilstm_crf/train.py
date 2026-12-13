import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from src.common.logger import DEFAULT_LOG_DIR, ExperimentLogger
from src.common.metrics import compute_metrics, format_report
from src.common.schema import NERSample, save_jsonl
from src.models.bilstm_crf.char_encoder import build_char_encoder
from src.models.bilstm_crf.crf import CRF
from src.models.bilstm_crf.dataset import create_dataloader
from src.models.bilstm_crf.model import BiLSTMCRF
from src.models.bilstm_crf.vocab import Vocabulary



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate(
    model: BiLSTMCRF,
    dataloader,
    vocab: Vocabulary,
    device: torch.device,
    save_predictions_path: Optional[str] = None,
    dataset_name: str = "phoner_covid19",
    granularity: str = "word",
) -> Tuple[float, Dict]:
    model.eval()
    total_loss = 0.0
    all_true: List[List[str]] = []
    all_pred: List[List[str]] = []
    pred_samples: List[NERSample] = []

    with torch.no_grad():
        for batch in dataloader:
            word_ids = batch["word_ids"].to(device)
            char_ids = batch["char_ids"].to(device)
            tag_ids = batch["tag_ids"].to(device)
            mask = batch["mask"].to(device)
            lengths = batch["lengths"].to(device)

            emissions = model.get_emissions(word_ids, lengths, char_ids=char_ids)
            mask_bool = mask.bool()
            if model.crf is not None:
                loss = model.crf(emissions, tag_ids, mask_bool)
                pred_id_seqs = model.crf.decode(emissions, mask_bool)
            else:
                if mask_bool.any():
                    masked_tags = tag_ids.masked_fill(~mask_bool, -100)
                    loss = F.cross_entropy(
                        emissions.reshape(-1, model.num_tags),
                        masked_tags.reshape(-1),
                        ignore_index=-100,
                    )
                else:
                    loss = emissions.sum() * 0.0
                pred_ids_t = emissions.argmax(dim=-1)
                pred_id_seqs = [
                    pred_ids_t[i, :seq_len].tolist()
                    for i, seq_len in enumerate(lengths.tolist())
                ]
            total_loss += loss.item()

            for i, seq_len in enumerate(lengths.tolist()):
                true_ids = tag_ids[i, :seq_len].tolist()
                pred_tags = vocab.decode_tags(pred_id_seqs[i])
                all_true.append(vocab.decode_tags(true_ids))
                all_pred.append(pred_tags)

                if save_predictions_path is not None:
                    pred_samples.append(
                        NERSample(
                            id=batch["ids"][i],
                            dataset=dataset_name,
                            granularity=granularity,
                            tokens=batch["tokens"][i],
                            tags=pred_tags,
                        )
                    )

    if save_predictions_path is not None:
        out_path = Path(save_predictions_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_jsonl(pred_samples, str(out_path))

    avg_loss = total_loss / max(len(dataloader), 1)
    metrics = compute_metrics(all_true, all_pred)
    return avg_loss, metrics



def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện nhánh BiLSTM-CRF (Thành viên 1)")
    parser.add_argument("--config", type=str, default="configs/bilstm_crf.yaml")
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--dataset", type=str, choices=["phoner_covid19", "vlsp"], default=None)
    parser.add_argument("--granularity", type=str, choices=["word", "syllable"], default=None)
    parser.add_argument("--char-type", type=str, choices=["cnn", "lstm"], default=None)
    parser.add_argument("--char-hidden-dim", type=int, default=None, help="Số filters (CharCNN) hoặc hidden_dim mỗi chiều (CharLSTM)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-char", action="store_true", help="Tắt tầng CharEncoder")
    parser.add_argument("--no-crf", action="store_true", help="Tắt tầng CRF (dùng CrossEntropy)")
    parser.add_argument("--no-wandb", action="store_true", help="Tắt log lên Weights & Biases")
    parser.add_argument("--eval-only", action="store_true", help="Chỉ nạp checkpoint có sẵn để đánh giá tập test (không huấn luyện lại)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Đường dẫn thư mục checkpoint chứa best_model.pt & vocab.json khi chạy --eval-only")
    parser.add_argument("--pred-out", type=str, default=None, help="Đường dẫn tệp JSONL xuất dự đoán tập test")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Nếu --eval-only và thư mục checkpoint (hoặc logs) có sẵn config.json thì ưu tiên nạp cấu hình đó
    ckpt_override = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if args.eval_only:
        probe_dir = ckpt_override or (
            Path(cfg["logging"]["checkpoint_dir"]) / (args.exp_name or cfg["experiment_name"])
        )
        ckpt_cfg = probe_dir / "config.json"
        log_cfg = DEFAULT_LOG_DIR / probe_dir.name / "config.json"
        if ckpt_cfg.exists():
            cfg = json.loads(ckpt_cfg.read_text(encoding="utf-8"))
        elif log_cfg.exists():
            cfg = json.loads(log_cfg.read_text(encoding="utf-8"))

    # Ghi đè cấu hình từ CLI để hỗ trợ hỗ trợ ablation & đa tập dữ liệu mà không sửa YAML
    orig_ds = cfg["data"]["dataset"]
    orig_gran = cfg["data"]["granularity"]
    if args.dataset is not None or args.granularity is not None:
        ds = args.dataset or orig_ds
        gran = args.granularity or orig_gran
        cfg["data"]["dataset"] = ds
        cfg["data"]["granularity"] = gran
        cfg["data"]["train_path"] = f"data/processed/{ds}/{gran}/train.jsonl"
        cfg["data"]["dev_path"] = f"data/processed/{ds}/{gran}/dev.jsonl"
        cfg["data"]["test_path"] = f"data/processed/{ds}/{gran}/test.jsonl"
        if not args.eval_only and args.exp_name is None and (ds != orig_ds or gran != orig_gran):
            cfg["experiment_name"] = f"bilstm_crf_{ds}_{gran}"
    if args.char_type is not None:
        cfg["model"]["char_encoder_type"] = args.char_type
        if not args.no_char:
            cfg["model"]["use_char_encoder"] = True
    if args.char_hidden_dim is not None:
        cfg["model"]["char_hidden_dim"] = args.char_hidden_dim
    if args.lr is not None:
        cfg["train"]["learning_rate"] = args.lr
    if args.dropout is not None:
        cfg["model"]["dropout"] = args.dropout
    if args.hidden_dim is not None:
        cfg["model"]["bilstm_hidden_dim"] = args.hidden_dim
    if args.seed is not None:
        cfg["seed"] = args.seed

    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_char = cfg["model"].get("use_char_encoder", False) and not args.no_char
    use_crf = cfg["model"].get("use_crf", False) and not args.no_crf
    cfg["model"]["use_char_encoder"] = use_char
    cfg["model"]["use_crf"] = use_crf
    num_epochs = args.epochs if args.epochs is not None else cfg["train"]["num_epochs"]
    exp_name = args.exp_name or cfg["experiment_name"]
    cfg["train"]["num_epochs"] = num_epochs
    cfg["experiment_name"] = exp_name

    print(f"=== Thiết bị huấn luyện: {device} | Thí nghiệm: {exp_name} ===")

    ckpt_dir = ckpt_override if ckpt_override is not None else (Path(cfg["logging"]["checkpoint_dir"]) / exp_name)

    # 1. Xây hoặc nạp từ điển
    if args.eval_only:
        vocab_path = ckpt_dir / "vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"Không tìm thấy vocab.json tại: {vocab_path}")
        vocab = Vocabulary.load(str(vocab_path))
    else:
        vocab = Vocabulary()
        vocab.build_from_jsonl(
            cfg["data"]["train_path"],
            min_word_freq=cfg["data"].get("min_word_freq", 1),
        )
    print(
        f"Vocab -> Words: {len(vocab.word2idx)} | Chars: {len(vocab.char2idx)} | Tags: {len(vocab.tag2idx)}"
    )

    # 2. Khởi tạo DataLoader
    bs = cfg["train"]["batch_size"]
    max_seq_len = cfg["data"].get("max_seq_len", 256)
    max_word_len = cfg["data"].get("max_word_len", 25)

    test_loader = create_dataloader(
        cfg["data"]["test_path"], vocab, batch_size=bs, shuffle=False,
        max_seq_len=None, max_word_len=max_word_len,
    )
    if not args.eval_only:
        train_loader = create_dataloader(
            cfg["data"]["train_path"], vocab, batch_size=bs, shuffle=True,
            max_seq_len=max_seq_len, max_word_len=max_word_len,
        )
        dev_loader = create_dataloader(
            cfg["data"]["dev_path"], vocab, batch_size=bs, shuffle=False,
            max_seq_len=None, max_word_len=max_word_len,
        )

    # 3. Khởi tạo CharEncoder và CRF theo cấu hình
    char_encoder, char_out_dim = None, 0
    if use_char:
        char_encoder, char_out_dim = build_char_encoder(cfg["model"], len(vocab.char2idx))

    crf_layer = None
    if use_crf:
        crf_layer = CRF(
            num_tags=len(vocab.tag2idx),
            idx2tag=vocab.idx2tag,
            constrain_bio=cfg["model"].get("constrain_bio_decode", True),
        )

    # 4. Khởi tạo mô hình
    model = BiLSTMCRF(
        vocab_size=len(vocab.word2idx),
        num_tags=len(vocab.tag2idx),
        word_emb_dim=cfg["model"]["word_emb_dim"],
        bilstm_hidden_dim=cfg["model"]["bilstm_hidden_dim"],
        bilstm_num_layers=cfg["model"]["bilstm_num_layers"],
        dropout=cfg["model"]["dropout"],
        char_encoder=char_encoder,
        char_out_dim=char_out_dim,
        crf=crf_layer,
    ).to(device)

    if cfg["model"].get("freeze_word_emb", False):
        model.word_embedding.weight.requires_grad = False

    # Chế độ chỉ đánh giá từ checkpoint có sẵn (phục vụ scripts/reproduce_main_table.sh)
    if args.eval_only:
        weights_path = ckpt_dir / "best_model.pt"
        if not weights_path.exists():
            raise FileNotFoundError(f"Không tìm thấy trọng số best_model.pt tại: {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        pred_out_path = args.pred_out or (
            f"outputs/predictions/{exp_name}_test.jsonl"
            if args.exp_name is not None
            else f"outputs/predictions/{ckpt_dir.name}_test.jsonl"
        )
        test_loss, test_metrics = evaluate(
            model,
            test_loader,
            vocab,
            device,
            save_predictions_path=pred_out_path,
            dataset_name=cfg["data"]["dataset"],
            granularity=cfg["data"]["granularity"],
        )
        print(f"\n=== ĐÁNH GIÁ CHECKPOINT ({ckpt_dir.name}) ===")
        print(f"Đã lưu dự đoán tại: {pred_out_path}")
        print(
            f"Test Loss: {test_loss:.4f} | Precision: {test_metrics['overall']['precision']*100:.2f}% | "
            f"Recall: {test_metrics['overall']['recall']*100:.2f}% | "
            f"Micro-F1: {test_metrics['overall']['f1']*100:.2f}% | "
            f"Macro-F1: {test_metrics['macro_f1']*100:.2f}%"
        )
        print(format_report(test_metrics))
        return

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt_name = str(cfg["train"].get("optimizer", "adamw")).lower()
    lr = float(cfg["train"]["learning_rate"])
    weight_decay = float(cfg["train"]["weight_decay"])
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(trainable_params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"optimizer không hợp lệ: {opt_name!r} (hỗ trợ: adamw, adam, sgd)")

    sched_name = str(cfg["train"].get("lr_scheduler", "reduce_on_plateau")).lower()
    if sched_name == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=cfg["train"]["lr_factor"],
            patience=cfg["train"]["lr_patience"],
        )
    elif sched_name == "none":
        scheduler = None
    else:
        raise ValueError(f"lr_scheduler không hợp lệ: {sched_name!r} (hỗ trợ: reduce_on_plateau, none)")

    # 5. Chuẩn bị thư mục lưu checkpoint và W&B
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(str(ckpt_dir / "vocab.json"))
    (ckpt_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    use_wandb = bool(cfg["logging"].get("use_wandb", True)) and not args.no_wandb

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_dev_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []
    last_epoch = 0

    with ExperimentLogger(
        run_name=exp_name,
        project=cfg["logging"].get("project_name", "vietnamese-ner-acl"),
        config=cfg,
        member="tv1",
        tags=["bilstm_crf", cfg["data"]["dataset"], cfg["data"]["granularity"]],
        backends=None if use_wandb else "local",
        verbose=False,
    ) as logger:
        for epoch in range(1, num_epochs + 1):
            last_epoch = epoch
            t0 = time.time()
            model.train()
            train_loss_sum = 0.0

            for batch in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{num_epochs}", leave=False):
                word_ids = batch["word_ids"].to(device)
                char_ids = batch["char_ids"].to(device)
                tag_ids = batch["tag_ids"].to(device)
                mask = batch["mask"].to(device)
                lengths = batch["lengths"].to(device)

                optimizer.zero_grad()
                loss = model.compute_loss(word_ids, tag_ids, mask, lengths, char_ids=char_ids)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg["train"]["grad_clip"])
                optimizer.step()
                train_loss_sum += loss.item()

            train_loss = train_loss_sum / max(len(train_loader), 1)
            dev_loss, dev_metrics = evaluate(model, dev_loader, vocab, device)
            dev_f1 = dev_metrics["overall"]["f1"]
            lr_now = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step(dev_f1)
            elapsed = time.time() - t0

            history.append({"epoch": epoch, "time_sec": round(elapsed, 1)})

            logger.log(
                {"train/loss": train_loss, "dev/loss": dev_loss, "lr": lr_now, "time_sec": elapsed},
                step=epoch,
            )
            logger.log_ner_metrics(dev_metrics, prefix="dev", step=epoch)

            improved = ""
            if dev_f1 > best_dev_f1:
                best_dev_f1 = dev_f1
                best_epoch = epoch
                patience_counter = 0
                torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
                improved = " <-- BEST"
            else:
                patience_counter += 1

            print(
                f"Epoch {epoch:02d} | train_loss: {train_loss:.4f} | dev_loss: {dev_loss:.4f} | "
                f"dev_F1: {dev_f1*100:.2f}% | lr: {lr_now:.1e} | {elapsed:.1f}s{improved}"
            )

            if patience_counter >= cfg["train"]["early_stopping_patience"]:
                print(f"Dừng sớm (Early Stopping) tại epoch {epoch}.")
                break

        # 6. Đánh giá mô hình tốt nhất trên tập test
        pred_out_path = args.pred_out or (
            f"outputs/predictions/{exp_name}_test.jsonl"
            if args.exp_name is not None
            else cfg["logging"].get("prediction_out", f"outputs/predictions/{exp_name}_test.jsonl")
        )

        best_ckpt = ckpt_dir / "best_model.pt"
        if best_ckpt.exists():
            model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
        test_loss, test_metrics = evaluate(
            model,
            test_loader,
            vocab,
            device,
            save_predictions_path=pred_out_path,
            dataset_name=cfg["data"]["dataset"],
            granularity=cfg["data"]["granularity"],
        )

        test_metrics_path = Path("outputs/tables") / f"{exp_name}_test_metrics.json"
        test_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(test_metrics_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment_name": exp_name,
                    "dataset": cfg["data"]["dataset"],
                    "granularity": cfg["data"]["granularity"],
                    "best_dev_f1": round(best_dev_f1, 4),
                    "test_loss": round(test_loss, 4),
                    **test_metrics,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"\n=== KẾT QUẢ TẬP TEST ({exp_name}) ===")
        print(f"Đã lưu metrics tại: {test_metrics_path}")
        print(f"Đã lưu dự đoán tại: {pred_out_path}")
        print(
            f"Test Loss: {test_loss:.4f} | Precision: {test_metrics['overall']['precision']*100:.2f}% | "
            f"Recall: {test_metrics['overall']['recall']*100:.2f}% | "
            f"Micro-F1: {test_metrics['overall']['f1']*100:.2f}% | "
            f"Macro-F1: {test_metrics['macro_f1']*100:.2f}%"
        )
        print(format_report(test_metrics))

        total_training_time_s = round(sum(r["time_sec"] for r in history), 2)
        max_gpu_memory_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
            if device.type == "cuda"
            else None
        )

        logger.log_ner_metrics(test_metrics, prefix="test", step=last_epoch + 1)
        summary_payload = {
            "best_epoch": best_epoch,
            "best_dev_f1": best_dev_f1,
            "total_training_time_s": total_training_time_s,
            "test_loss": test_loss,
            "test_precision": test_metrics["overall"]["precision"],
            "test_recall": test_metrics["overall"]["recall"],
            "test_micro_f1": test_metrics["overall"]["f1"],
            "test_macro_f1": test_metrics["macro_f1"],
        }
        if max_gpu_memory_mb is not None:
            summary_payload["max_gpu_memory_mb"] = max_gpu_memory_mb
        logger.log_summary(summary_payload)


if __name__ == "__main__":
    main()
