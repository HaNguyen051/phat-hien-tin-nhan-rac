"""Phân tích khám phá dữ liệu (EDA) - Sinh viên 1.

Chạy:  python -m src.eda      (cần chạy src.preprocess trước)

Vẽ các hình cho mục 2.1.2 của báo cáo:
  - Hình 2.1: eda_label_distribution.png   (số lượng ham/spam)
  - Hình 2.2: eda_length_distribution.png  (phân bố độ dài tin nhắn theo nhãn)
  - Hình 2.3: eda_top_words_spam.png       (20 từ xuất hiện nhiều nhất trong spam)
  - Thêm   : eda_top_words_ham.png         (20 từ nhiều nhất trong ham, để so sánh)
"""
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import RESULTS_DIR, ensure_dirs
from src.plot_style import LABEL_COLORS, TEXT_PRIMARY, save_fig, setup_style
from src.preprocess import clean_text, load_split


def plot_label_distribution(df):
    counts = df["label_name"].value_counts().reindex(["ham", "spam"])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(counts.index, counts.values, width=0.55,
                  color=[LABEL_COLORS["ham"], LABEL_COLORS["spam"]])
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 40,
                f"{value} ({100 * value / len(df):.1f}%)",
                ha="center", va="bottom", color=TEXT_PRIMARY)
    ax.set_ylabel("Số tin nhắn")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="x", visible=False)
    save_fig(fig, "eda_label_distribution.png")


def plot_length_distribution(df):
    lengths = df["text"].str.len()
    bins = np.arange(0, 260, 10)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in ["ham", "spam"]:
        values = lengths[df["label_name"] == label].clip(upper=250)
        color = LABEL_COLORS[label]
        # density=True: chuẩn hóa để so sánh hình dạng phân bố dù số lượng ham nhiều hơn spam
        ax.hist(values, bins=bins, density=True, histtype="stepfilled", alpha=0.3, color=color)
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{label} (trung vị {int(values.median())} ký tự)")
    ax.set_xlabel("Độ dài tin nhắn (ký tự, các tin dài hơn 250 được gộp vào cột cuối)")
    ax.set_ylabel("Mật độ")
    ax.legend()
    save_fig(fig, "eda_length_distribution.png")


def top_words(texts, n=20):
    counter = Counter()
    for text in texts:
        counter.update(w for w in clean_text(text).split() if w not in ENGLISH_STOP_WORDS)
    return counter.most_common(n)


def plot_top_words(df, label, filename):
    words = top_words(df.loc[df["label_name"] == label, "text"])
    names = [w for w, _ in words][::-1]   # đảo ngược để từ nhiều nhất nằm trên cùng
    values = [c for _, c in words][::-1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(names, values, height=0.65, color=LABEL_COLORS[label])
    for y, value in enumerate(values):
        ax.text(value + max(values) * 0.01, y, str(value), va="center", fontsize=9,
                color=TEXT_PRIMARY)
    ax.set_xlabel("Số lần xuất hiện")
    ax.grid(axis="y", visible=False)
    save_fig(fig, filename)
    return words


def main():
    ensure_dirs()
    setup_style()
    # Gộp 3 tập lại = toàn bộ dữ liệu sau khi loại trùng
    df = pd.concat([load_split("train"), load_split("val"), load_split("test")],
                   ignore_index=True)
    print(f"Phân tích {len(df)} tin nhắn (sau khi loại trùng)")

    plot_label_distribution(df)
    plot_length_distribution(df)
    spam_words = plot_top_words(df, "spam", "eda_top_words_spam.png")
    ham_words = plot_top_words(df, "ham", "eda_top_words_ham.png")

    # Số token sau khi làm sạch -> căn cứ chọn độ dài chuỗi tối đa cho LSTM
    n_tokens = df["text"].map(lambda t: len(clean_text(t).split()))
    summary = {
        "so_tin_nhan": len(df),
        "do_dai_ky_tu_trung_vi": {
            lb: int(df.loc[df["label_name"] == lb, "text"].str.len().median())
            for lb in ["ham", "spam"]
        },
        "so_token_sau_lam_sach": {
            "trung_binh": round(float(n_tokens.mean()), 1),
            "phan_vi_95": int(np.percentile(n_tokens, 95)),
            "phan_vi_99": int(np.percentile(n_tokens, 99)),
            "lon_nhat": int(n_tokens.max()),
        },
        "top_tu_spam": spam_words,
        "top_tu_ham": ham_words,
    }
    with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nĐộ dài trung vị (ký tự):", summary["do_dai_ky_tu_trung_vi"])
    print("Số token sau làm sạch:", summary["so_token_sau_lam_sach"])
    print("Top 10 từ spam:", [w for w, _ in spam_words[:10]])
    print("Top 10 từ ham :", [w for w, _ in ham_words[:10]])


if __name__ == "__main__":
    main()
