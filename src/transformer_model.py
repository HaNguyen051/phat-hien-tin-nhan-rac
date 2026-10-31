"""Tinh chỉnh (fine-tune) mô hình Transformer DistilBERT - Sinh viên 3.

Chạy:  python -m src.transformer_model      (cần chạy src.preprocess trước)
Lần đầu chạy sẽ tải mô hình distilbert-base-uncased (~270MB) từ Hugging Face.
Huấn luyện trên CPU mất khoảng 10-30 phút tùy máy.

Các bước:
  1. Làm sạch nhẹ (light_clean) - giữ nguyên câu chữ để Transformer tự hiểu ngữ cảnh.
  2. Tách từ con (WordPiece) bằng tokenizer có sẵn của DistilBERT, cắt về max_length.
  3. Lấy DistilBERT đã tiền huấn luyện, thêm 1 lớp phân loại 2 lớp trên vectơ token [CLS].
  4. Huấn luyện tiếp toàn bộ mô hình bằng Trainer của Hugging Face, đánh giá sau mỗi epoch,
     giữ lại epoch có F1 (spam) trên validation cao nhất.

Đầu ra:
  - models/distilbert/   (mô hình + tokenizer, KHÔNG đẩy lên GitHub vì nặng ~260MB)
  - reports/results/distilbert_log.csv, train_info_distilbert.json
"""
import os
import shutil
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainingArguments,
)

from src.config import ID2LABEL, LABEL2ID, MODEL_NAMES, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, ensure_dirs
from src.preprocess import light_clean, load_split
from src.utils import format_metrics, save_train_info, set_seed, spam_metrics

# Siêu tham số (-> Bảng 2.8)
CONFIG = {
    "checkpoint": "distilbert-base-uncased",  # mô hình tiền huấn luyện trên Hugging Face
    "max_length": 64,      # số token tối đa; tin dài hơn bị cắt (chỉ ~1% tin vượt quá)
    "batch_size": 16,
    "lr": 3e-5,            # tốc độ học nhỏ vì chỉ "tinh chỉnh" mô hình đã học sẵn
    "epochs": 3,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,   # 10% bước đầu tăng dần tốc độ học từ 0 lên lr
}

MODEL_DIR = MODELS_DIR / "distilbert"
CHECKPOINT_DIR = MODELS_DIR / "distilbert_checkpoints"  # thư mục tạm khi huấn luyện


def to_dataset(df, tokenizer):
    """Chuyển DataFrame thành Dataset của Hugging Face đã được tách từ."""
    ds = Dataset.from_dict({
        "text": [light_clean(t) for t in df["text"]],
        "label": df["label"].tolist(),
    })
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=CONFIG["max_length"]),
        batched=True,
        remove_columns=["text"],
    )


def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def compute_metrics(eval_pred):
    """Trainer gọi hàm này sau mỗi epoch để tính độ đo trên tập validation."""
    logits, labels = eval_pred
    return spam_metrics(labels, softmax(logits)[:, 1])


def main():
    ensure_dirs()
    set_seed(RANDOM_STATE)
    torch.set_num_threads(os.cpu_count() or 1)

    train_df = load_split("train")
    val_df = load_split("val")

    print(f"Tải tokenizer và mô hình {CONFIG['checkpoint']} ...")
    # Sẽ có bảng báo MISSING/UNEXPECTED: đó là BÌNH THƯỜNG. Lớp phân loại (classifier)
    # chưa có trong mô hình gốc nên được khởi tạo ngẫu nhiên rồi học trong quá trình tinh chỉnh.
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["checkpoint"])
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["checkpoint"], num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )

    # Kiểm tra max_length đã đủ dài chưa
    n_tokens = [len(tokenizer(light_clean(t))["input_ids"]) for t in train_df["text"]]
    covered = np.mean(np.array(n_tokens) <= CONFIG["max_length"]) * 100
    print(f"Số token/tin: trung bình {np.mean(n_tokens):.1f}, phân vị 99% {np.percentile(n_tokens, 99):.0f}"
          f" -> max_length = {CONFIG['max_length']} giữ trọn {covered:.1f}% tin nhắn")

    train_ds = to_dataset(train_df, tokenizer)
    val_ds = to_dataset(val_df, tokenizer)

    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=64,
        learning_rate=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
        warmup_steps=CONFIG["warmup_ratio"],  # số thực trong [0, 1) = tỉ lệ trên tổng số bước
        eval_strategy="epoch",          # đánh giá trên validation sau mỗi epoch
        save_strategy="epoch",
        load_best_model_at_end=True,    # cuối cùng lấy lại epoch tốt nhất
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        seed=RANDOM_STATE,
        use_cpu=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),  # đệm theo tin dài nhất trong từng batch
        compute_metrics=compute_metrics,
    )

    start = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - start

    eval_result = trainer.evaluate()
    val_metrics = {k: eval_result[f"eval_{k}"] for k in ("accuracy", "precision", "recall", "f1")}
    print(f"\nThời gian huấn luyện: {train_time / 60:.1f} phút")
    print(f"Validation (epoch tốt nhất): {format_metrics(val_metrics)}")

    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print(f"Đã lưu mô hình vào {MODEL_DIR}")

    log = pd.DataFrame(trainer.state.log_history)
    log.to_csv(RESULTS_DIR / "distilbert_log.csv", index=False)
    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)  # xóa checkpoint tạm cho nhẹ ổ đĩa
    eval_log = log.dropna(subset=["eval_f1"])
    best_epoch = int(eval_log.loc[eval_log["eval_f1"].idxmax(), "epoch"])

    save_train_info("distilbert", {
        "model": MODEL_NAMES["distilbert"],
        "config": CONFIG,
        "num_params": sum(p.numel() for p in model.parameters()),
        "token_coverage_pct": covered,
        "best_epoch": best_epoch,
        "val_metrics": val_metrics,
        "train_time_sec": train_time,
    })


def load_predictor(model_name="distilbert"):
    """Tải mô hình đã lưu, trả về hàm predict_proba(danh_sách_tin_nhắn) -> xác suất spam."""
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()

    def predict_proba(texts, batch_size=64):
        texts = [light_clean(t) for t in texts]
        probs = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, padding=True,
                            max_length=CONFIG["max_length"], return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits
            probs.append(torch.softmax(logits, dim=-1)[:, 1].numpy())
        return np.concatenate(probs)

    return predict_proba


if __name__ == "__main__":
    main()
