"""Các hàm nhỏ dùng chung: tính độ đo cho lớp spam, lưu thông tin huấn luyện."""
import json
import random

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import RESULTS_DIR, THRESHOLD


def spam_metrics(y_true, spam_proba, threshold=THRESHOLD):
    """Tính Accuracy và Precision/Recall/F1 của lớp spam (lớp dương = 1).

    spam_proba: xác suất là spam do mô hình dự đoán, >= threshold thì coi là spam.
    """
    y_pred = (np.asarray(spam_proba) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def format_metrics(m):
    return " | ".join(f"{k} = {v:.4f}" for k, v in m.items())


def save_train_info(model_name, info):
    """Lưu siêu tham số, thời gian huấn luyện... vào reports/results/train_info_<tên>.json.

    src/evaluate.py đọc lại file này để lấy thời gian huấn luyện cho Bảng 2.9.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"train_info_{model_name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)
    print(f"Đã lưu thông tin huấn luyện: {path.name}")


def load_train_info(model_name):
    path = RESULTS_DIR / f"train_info_{model_name}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed):
    """Cố định mọi nguồn ngẫu nhiên (Python, NumPy, PyTorch) để kết quả lặp lại được."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
