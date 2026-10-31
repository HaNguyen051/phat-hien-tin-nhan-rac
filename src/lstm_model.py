"""Mô hình LSTM hai chiều (BiLSTM) bằng PyTorch - Sinh viên 2.

Chạy:  python -m src.lstm_model      (cần chạy src.preprocess trước)

Các bước:
  1. Làm sạch tin nhắn (clean_text) rồi tách từ theo dấu cách.
  2. Xây từ điển từ tập train: chỉ giữ từ xuất hiện >= min_freq lần,
     thêm 2 token đặc biệt <pad> = 0 (đệm) và <unk> = 1 (từ lạ).
  3. Đổi mỗi tin nhắn thành dãy chỉ số, cắt/đệm về cùng độ dài max_len.
  4. Mô hình: Embedding -> BiLSTM -> nối trạng thái ẩn cuối của 2 chiều
             -> Dropout -> Linear -> sigmoid ra xác suất spam.
  5. Huấn luyện: BCEWithLogitsLoss có pos_weight (bù mất cân bằng), Adam,
     dừng sớm khi F1 trên tập validation không tăng sau `patience` epoch.

Đầu ra:
  - models/lstm.pt                         (trọng số + từ điển + cấu hình)
  - reports/figures/lstm_training_curve.png (Hình 2.9)
  - reports/results/lstm_history.csv, train_info_lstm.json
"""
import copy
import time
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.config import MODEL_NAMES, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, ensure_dirs
from src.plot_style import save_fig, setup_style
from src.preprocess import clean_text, load_split
from src.utils import format_metrics, save_train_info, set_seed, spam_metrics

# Siêu tham số (-> Bảng 2.7). Muốn thử nghiệm thì sửa ở đây.
CONFIG = {
    "min_freq": 2,         # từ xuất hiện ít hơn 2 lần trong train -> coi là <unk>
    "max_len": 60,         # độ dài chuỗi tối đa (khoảng phân vị 99% số token, xem eda_summary.json)
    "embed_dim": 100,      # số chiều vectơ nhúng của mỗi từ
    "hidden_dim": 64,      # số đơn vị ẩn của LSTM (mỗi chiều)
    "num_layers": 1,       # số lớp LSTM xếp chồng
    "bidirectional": True, # BiLSTM: đọc câu theo cả 2 chiều trái->phải và phải->trái
    "dropout": 0.5,
    "batch_size": 64,
    "lr": 1e-3,            # tốc độ học của Adam
    "max_epochs": 20,
    "patience": 4,         # dừng sớm nếu F1 validation không tăng sau 4 epoch
}

PAD, UNK = "<pad>", "<unk>"
MODEL_PATH = MODELS_DIR / "lstm.pt"


# =====================================================================
# 1. TỪ ĐIỂN VÀ MÃ HÓA
# =====================================================================

def tokenize(text):
    return clean_text(text).split()


def build_vocab(texts, min_freq):
    """Từ điển ánh xạ từ -> chỉ số, xây CHỈ từ tập train."""
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {PAD: 0, UNK: 1}
    for word, count in counter.most_common():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    """Đổi tin nhắn thành dãy chỉ số độ dài max_len. Trả về (dãy chỉ số, độ dài thật)."""
    ids = [vocab.get(word, vocab[UNK]) for word in tokenize(text)][:max_len]
    if not ids:  # tin nhắn rỗng sau khi làm sạch (ví dụ chỉ có ":)")
        ids = [vocab[UNK]]
    length = len(ids)
    ids = ids + [vocab[PAD]] * (max_len - length)
    return ids, length


class SMSDataset(Dataset):
    """Dataset của PyTorch: mỗi phần tử là (dãy chỉ số, độ dài, nhãn)."""

    def __init__(self, texts, labels, vocab, max_len):
        encoded = [encode(t, vocab, max_len) for t in texts]
        self.ids = torch.tensor([e[0] for e in encoded], dtype=torch.long)
        self.lengths = torch.tensor([e[1] for e in encoded], dtype=torch.long)
        self.labels = torch.tensor(list(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.lengths[i], self.labels[i]


# =====================================================================
# 2. MÔ HÌNH
# =====================================================================

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, bidirectional, dropout):
        super().__init__()
        # padding_idx=0: vectơ của <pad> luôn bằng 0 và không được cập nhật
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.bidirectional = bidirectional
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), 1)

    def forward(self, ids, lengths):
        x = self.embedding(ids)  # (batch, max_len, embed_dim)
        # "Đóng gói" chuỗi để LSTM bỏ qua phần <pad> phía sau, chỉ đọc đúng độ dài thật
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)  # h_n: (num_layers * số_chiều, batch, hidden_dim)
        if self.bidirectional:
            # Nối trạng thái ẩn cuối của chiều xuôi (h_n[-2]) và chiều ngược (h_n[-1])
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h = h_n[-1]
        return self.fc(self.dropout(h)).squeeze(1)  # logit; sigmoid(logit) = xác suất spam


def build_model(vocab_size, config):
    return LSTMClassifier(
        vocab_size, config["embed_dim"], config["hidden_dim"],
        config["num_layers"], config["bidirectional"], config["dropout"],
    )


# =====================================================================
# 3. HUẤN LUYỆN
# =====================================================================

def run_epoch(model, loader, loss_fn, optimizer=None):
    """Chạy qua toàn bộ dữ liệu 1 lần. Có optimizer -> huấn luyện, không có -> chỉ đánh giá."""
    training = optimizer is not None
    model.train(training)  # bật/tắt dropout
    total_loss, all_probs, all_labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for ids, lengths, labels in loader:
            logits = model(ids, lengths)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # chặn đạo hàm bùng nổ
                optimizer.step()
            total_loss += loss.item() * len(labels)
            all_probs.append(torch.sigmoid(logits).detach())
            all_labels.append(labels)
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy().astype(int)
    return total_loss / len(loader.dataset), probs, labels


def plot_history(history, best_epoch):
    df = pd.DataFrame(history)
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(df["epoch"], df["train_loss"], marker="o", linewidth=2, color="#2a78d6", label="train")
    ax_loss.plot(df["epoch"], df["val_loss"], marker="o", linewidth=2, color="#eb6834", label="validation")
    ax_loss.set_title("Hàm mất mát (BCE)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()
    ax_f1.plot(df["epoch"], df["val_f1"], marker="o", linewidth=2, color="#2a78d6")
    ax_f1.set_title("F1 (spam) trên tập validation")
    ax_f1.set_xlabel("Epoch")
    for ax in (ax_loss, ax_f1):
        ax.axvline(best_epoch, color="#52514e", linestyle="--", linewidth=1)
        ax.set_xticks(df["epoch"])
    ax_f1.annotate(f"tốt nhất: epoch {best_epoch}", xy=(best_epoch, ax_f1.get_ylim()[0]),
                   xytext=(5, 6), textcoords="offset points", fontsize=9, color="#52514e")
    save_fig(fig, "lstm_training_curve.png")


def main():
    ensure_dirs()
    setup_style()
    set_seed(RANDOM_STATE)

    train_df = load_split("train")
    val_df = load_split("val")

    vocab = build_vocab(train_df["text"], CONFIG["min_freq"])
    print(f"Kích thước từ điển: {len(vocab)} từ (min_freq = {CONFIG['min_freq']})")

    train_ds = SMSDataset(train_df["text"], train_df["label"], vocab, CONFIG["max_len"])
    val_ds = SMSDataset(val_df["text"], val_df["label"], vocab, CONFIG["max_len"])
    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(RANDOM_STATE))
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"])

    # pos_weight = số ham / số spam: lỗi bỏ sót một tin spam bị phạt nặng hơn
    n_spam = int(train_df["label"].sum())
    n_ham = len(train_df) - n_spam
    pos_weight = n_ham / n_spam
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

    model = build_model(len(vocab), CONFIG)
    n_params = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"Số tham số: {n_params:,} | pos_weight = {pos_weight:.2f}\n")
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])

    history = []
    best_f1, best_epoch, best_state, bad_epochs = -1.0, 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        train_loss, _, _ = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_probs, val_labels = run_epoch(model, val_loader, loss_fn)
        m = spam_metrics(val_labels, val_probs)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_precision": m["precision"], "val_recall": m["recall"], "val_f1": m["f1"]})
        print(f"Epoch {epoch:2d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"val P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f}")

        if m["f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = m["f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())  # giữ lại trọng số tốt nhất
        else:
            bad_epochs += 1
            if bad_epochs >= CONFIG["patience"]:
                print(f"Dừng sớm: F1 không tăng sau {CONFIG['patience']} epoch")
                break
    train_time = time.perf_counter() - start

    # Lấy lại trọng số ở epoch tốt nhất rồi lưu cùng từ điển và cấu hình
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "vocab": vocab, "config": CONFIG}, MODEL_PATH)
    print(f"\nEpoch tốt nhất: {best_epoch} (val F1 = {best_f1:.4f}) | "
          f"thời gian huấn luyện {train_time:.1f}s")
    print(f"Đã lưu mô hình: {MODEL_PATH.name}")

    pd.DataFrame(history).to_csv(RESULTS_DIR / "lstm_history.csv", index=False)
    plot_history(history, best_epoch)

    _, val_probs, val_labels = run_epoch(model, val_loader, loss_fn)
    val_metrics = spam_metrics(val_labels, val_probs)
    print(f"Validation (epoch tốt nhất): {format_metrics(val_metrics)}")
    save_train_info("lstm", {
        "model": MODEL_NAMES["lstm"],
        "config": CONFIG,
        "vocab_size": len(vocab),
        "num_params": n_params,
        "pos_weight": pos_weight,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_metrics": val_metrics,
        "train_time_sec": train_time,
    })


# =====================================================================
# 4. DỰ ĐOÁN (dùng cho evaluate.py và app.py)
# =====================================================================

def load_predictor(model_name="lstm"):
    """Tải mô hình đã lưu, trả về hàm predict_proba(danh_sách_tin_nhắn) -> xác suất spam."""
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    config, vocab = checkpoint["config"], checkpoint["vocab"]
    model = build_model(len(vocab), config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    def predict_proba(texts):
        encoded = [encode(t, vocab, config["max_len"]) for t in texts]
        ids = torch.tensor([e[0] for e in encoded], dtype=torch.long)
        lengths = torch.tensor([e[1] for e in encoded], dtype=torch.long)
        with torch.no_grad():
            return torch.sigmoid(model(ids, lengths)).numpy()

    return predict_proba


if __name__ == "__main__":
    main()
