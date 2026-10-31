"""Đánh giá và so sánh các mô hình trên CÙNG một tập test - Sinh viên 3.

Chạy:  python -m src.evaluate      (cần huấn luyện các mô hình trước;
                                    mô hình nào chưa huấn luyện sẽ tự bỏ qua)

Đầu ra:
  reports/results/comparison.csv        -> Bảng 2.9  (so sánh các mô hình)
  reports/results/misclassified.csv     -> Bảng 2.10 (tin nhắn bị phân loại sai)
  reports/results/test_predictions.csv  (xác suất spam của từng mô hình cho từng tin)
  reports/figures/cm_<mô hình>.png      -> Hình 2.7, 2.8, 2.10, 2.11 (ma trận nhầm lẫn)
  reports/figures/compare_metrics.png   -> Hình 2.13 (Precision, Recall, F1)
  reports/figures/compare_pr_curve.png  -> Hình 2.14 (đường cong Precision-Recall)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.config import MODEL_NAMES, RESULTS_DIR, THRESHOLD, ensure_dirs
from src.plot_style import BLUE_CMAP, MODEL_COLORS, TEXT_PRIMARY, save_fig, setup_style
from src.predictor import available_models, load_predictor
from src.preprocess import load_split
from src.utils import load_train_info, spam_metrics


def plot_confusion_matrix(y_true, y_pred, model_name):
    # Thứ tự giống Bảng 1.1: hàng/cột đầu là spam (lớp dương), sau là ham
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    cell_names = [["TP", "FN"], ["FP", "TN"]]
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap=BLUE_CMAP)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else TEXT_PRIMARY
            ax.text(j, i, f"{cm[i, j]}\n({cell_names[i][j]})", ha="center", va="center",
                    fontsize=13, color=color)
    ax.set_xticks([0, 1], ["Spam", "Ham"])
    ax.set_yticks([0, 1], ["Spam", "Ham"])
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(MODEL_NAMES[model_name])
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_fig(fig, f"cm_{model_name}.png")


def plot_metrics_bar(results, models):
    metrics = ["precision", "recall", "f1"]
    labels = ["Precision (spam)", "Recall (spam)", "F1 (spam)"]
    x = np.arange(len(metrics))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, name in enumerate(models):
        values = [results[name][m] for m in metrics]
        positions = x - 0.4 + width * (k + 0.5)
        ax.bar(positions, values, width=width * 0.92, color=MODEL_COLORS[name], label=MODEL_NAMES[name])
        for pos, value in zip(positions, values):
            ax.text(pos, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8,
                    color=TEXT_PRIMARY, rotation=90)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, -0.1))
    save_fig(fig, "compare_metrics.png")


def plot_pr_curves(y_true, probas):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, proba in probas.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        color = MODEL_COLORS[name]
        ax.plot(recall, precision, linewidth=2, color=color, label=f"{MODEL_NAMES[name]} (AP = {ap:.3f})")
        # Điểm làm việc thực tế ở ngưỡng 0.5
        m = spam_metrics(y_true, proba)
        ax.plot(m["recall"], m["precision"], "o", markersize=8, color=color,
                markeredgecolor="white", markeredgewidth=1.5)
    # Các mô hình đều tốt nên đường cong dồn về góc trên phải -> phóng to vùng đó
    ax.set_xlabel("Recall (spam) - phóng to vùng 0.7 đến 1")
    ax.set_ylabel("Precision (spam)")
    ax.set_xlim(0.7, 1.005)
    ax.set_ylim(0.6, 1.01)
    ax.legend(loc="lower left", title="Chấm tròn: điểm làm việc ở ngưỡng 0.5",
              title_fontsize=9, alignment="left")
    save_fig(fig, "compare_pr_curve.png")


def main():
    ensure_dirs()
    setup_style()
    test_df = load_split("test")
    texts, y_true = test_df["text"].tolist(), test_df["label"].to_numpy()

    models = available_models()
    if not models:
        raise SystemExit("Chưa có mô hình nào. Hãy chạy các lệnh huấn luyện trước (xem README.md).")
    missing = [MODEL_NAMES[m] for m in MODEL_NAMES if m not in models]
    if missing:
        print(f"Bỏ qua mô hình chưa huấn luyện: {', '.join(missing)}")
    print(f"Đánh giá {len(models)} mô hình trên {len(texts)} tin nhắn của tập test\n")

    rows, results, probas = [], {}, {}
    for name in models:
        predict_proba = load_predictor(name)
        predict_proba(texts[:8])  # chạy thử để thời gian đo không tính lần khởi động đầu tiên

        start = time.perf_counter()
        proba = predict_proba(texts)
        predict_time = time.perf_counter() - start

        y_pred = (proba >= THRESHOLD).astype(int)
        m = spam_metrics(y_true, proba)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        results[name], probas[name] = m, proba

        train_time = load_train_info(name).get("train_time_sec")
        rows.append({
            "Mô hình": MODEL_NAMES[name],
            "Accuracy": m["accuracy"],
            "Precision (spam)": m["precision"],
            "Recall (spam)": m["recall"],
            "F1 (spam)": m["f1"],
            "PR-AUC": average_precision_score(y_true, proba),
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "Thời gian huấn luyện (s)": round(train_time, 2) if train_time else None,
            "Thời gian dự đoán (ms/tin)": 1000 * predict_time / len(texts),
        })
        plot_confusion_matrix(y_true, y_pred, name)

    # ---- Bảng 2.9 ----
    comparison = pd.DataFrame(rows)
    comparison.round(4).to_csv(RESULTS_DIR / "comparison.csv", index=False, encoding="utf-8-sig")
    print("\nKẾT QUẢ TRÊN TẬP TEST:")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(comparison.round(4).to_string(index=False))

    plot_metrics_bar(results, models)
    plot_pr_curves(y_true, probas)

    # ---- Bảng 2.10: tin nhắn bị phân loại sai ----
    predictions = test_df[["text", "label_name"]].copy()
    wrong_count = np.zeros(len(test_df), dtype=int)
    for name in models:
        predictions[f"p_spam_{name}"] = probas[name].round(4)
        wrong_count += ((probas[name] >= THRESHOLD).astype(int) != y_true)
    predictions["so_mo_hinh_sai"] = wrong_count
    predictions.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    wrong = predictions[predictions["so_mo_hinh_sai"] > 0].sort_values("so_mo_hinh_sai", ascending=False)
    wrong.to_csv(RESULTS_DIR / "misclassified.csv", index=False, encoding="utf-8-sig")
    print(f"\nCó {len(wrong)} tin nhắn bị ít nhất 1 mô hình phân loại sai "
          f"(đã lưu misclassified.csv). Một số tin bị nhiều mô hình sai nhất:")
    for _, row in wrong.head(8).iterrows():
        print(f"  [{row['label_name']}, sai {row['so_mo_hinh_sai']}/{len(models)}] {row['text'][:110]}")


if __name__ == "__main__":
    main()
