"""Mô hình học máy truyền thống: Naive Bayes và SVM - Sinh viên 1.

Chạy:  python -m src.classic      (cần chạy src.preprocess trước)

Quy trình của mỗi mô hình (gói trong một Pipeline của scikit-learn):
    văn bản gốc -> clean_text -> TF-IDF (unigram + bigram) -> bộ phân loại
Nhờ gói thành Pipeline nên:
  - Lưu/tải mô hình chỉ cần một file .joblib.
  - Khi dự đoán chỉ cần đưa văn bản gốc vào, Pipeline tự làm sạch và tính TF-IDF.
  - TF-IDF chỉ được học (fit) trên dữ liệu huấn luyện, không bị lộ thông tin tập test.

Siêu tham số được chọn bằng GridSearchCV: kiểm định chéo 5 phần trên tập train,
tiêu chí là F1 của lớp spam. Kết quả trên tập test được tính chung cho cả
4 mô hình trong src/evaluate.py.
"""
import time

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import MODEL_NAMES, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, THRESHOLD, ensure_dirs
from src.preprocess import clean_text, load_split
from src.utils import format_metrics, save_train_info, spam_metrics


def make_tfidf():
    return TfidfVectorizer(
        preprocessor=clean_text,  # làm sạch bằng hàm trong src/preprocess.py
        token_pattern=r"\S+",     # văn bản đã sạch -> tách theo dấu cách, giữ nguyên <url>, <phone>...
        ngram_range=(1, 2),       # dùng cả từ đơn và cặp 2 từ liền nhau ("free entry", "call now")
    )


def build_naive_bayes():
    pipeline = Pipeline([
        ("tfidf", make_tfidf()),
        ("clf", MultinomialNB()),
    ])
    param_grid = {
        # Có loại từ dừng (the, a, is...) hay không -> để dữ liệu quyết định
        "tfidf__stop_words": [None, "english"],
        # alpha: hệ số làm trơn Laplace, tránh xác suất bằng 0 với từ chưa gặp
        "clf__alpha": [0.01, 0.03, 0.1, 0.3, 1.0],
    }
    return pipeline, param_grid


def build_svm():
    # LinearSVC chỉ cho ra "điểm" (khoảng cách tới siêu phẳng), KHÔNG cho ra xác suất.
    # Bọc trong CalibratedClassifierCV để đổi điểm đó thành xác suất spam,
    # cần cho app demo (hiện xác suất) và vẽ đường cong Precision-Recall.
    pipeline = Pipeline([
        ("tfidf", make_tfidf()),
        ("clf", CalibratedClassifierCV(LinearSVC(max_iter=5000), cv=3)),
    ])
    param_grid = {
        "tfidf__stop_words": [None, "english"],
        # C: hệ số phạt; C lớn -> ít chấp nhận lỗi trên tập train, lề hẹp hơn
        "clf__estimator__C": [0.1, 0.3, 1, 3, 10, 30, 100],
        # "balanced": tăng trọng số cho lớp spam (lớp thiểu số)
        "clf__estimator__class_weight": [None, "balanced"],
    }
    return pipeline, param_grid


def train_one(model_name, pipeline, param_grid, train_df, val_df):
    print("=" * 70)
    print(f"Huấn luyện {MODEL_NAMES[model_name]}")
    print("=" * 70)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipeline, param_grid, scoring="f1", cv=cv, n_jobs=-1)

    start = time.perf_counter()
    search.fit(train_df["text"], train_df["label"])
    grid_time = time.perf_counter() - start

    best_model = search.best_estimator_
    print(f"Siêu tham số tốt nhất: {search.best_params_}")
    print(f"F1 kiểm định chéo (trên train): {search.best_score_:.4f}")
    print(f"Thời gian tìm siêu tham số: {grid_time:.1f}s | "
          f"huấn luyện lại mô hình tốt nhất: {search.refit_time_:.2f}s")

    # Đánh giá trên tập validation
    val_proba = best_model.predict_proba(val_df["text"])[:, 1]
    val_pred = (val_proba >= THRESHOLD).astype(int)
    val_metrics = spam_metrics(val_df["label"], val_proba)
    print("\nKết quả trên tập VALIDATION:")
    print(classification_report(val_df["label"], val_pred, target_names=["ham", "spam"], digits=4))

    # Lưu mô hình và thông tin huấn luyện
    model_path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(best_model, model_path)
    print(f"Đã lưu mô hình: {model_path.name}")

    vocab_size = len(best_model.named_steps["tfidf"].vocabulary_)
    save_train_info(model_name, {
        "model": MODEL_NAMES[model_name],
        "best_params": search.best_params_,
        "cv_f1": search.best_score_,
        "val_metrics": val_metrics,
        "tfidf_vocab_size": vocab_size,
        "train_time_sec": search.refit_time_,  # thời gian huấn luyện 1 lần với siêu tham số tốt nhất
        "grid_search_time_sec": grid_time,
    })

    # Bảng kết quả của mọi tổ hợp siêu tham số -> có thể đưa vào báo cáo để nhận xét
    cv_table = pd.DataFrame(search.cv_results_)
    keep = [c for c in cv_table.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
    cv_table[keep].sort_values("rank_test_score").to_csv(
        RESULTS_DIR / f"grid_search_{model_name}.csv", index=False, encoding="utf-8-sig"
    )
    print(f"TF-IDF có {vocab_size} đặc trưng | Validation: {format_metrics(val_metrics)}\n")


def load_predictor(model_name):
    """Tải mô hình đã lưu, trả về hàm predict_proba(danh_sách_tin_nhắn) -> xác suất spam."""
    model = joblib.load(MODELS_DIR / f"{model_name}.joblib")

    def predict_proba(texts):
        return model.predict_proba(list(texts))[:, 1]

    return predict_proba


def main():
    ensure_dirs()
    train_df = load_split("train")
    val_df = load_split("val")
    print(f"Train: {len(train_df)} tin | Validation: {len(val_df)} tin\n")

    train_one("naive_bayes", *build_naive_bayes(), train_df, val_df)
    train_one("svm", *build_svm(), train_df, val_df)


if __name__ == "__main__":
    main()
