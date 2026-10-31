"""Đầu mối tải 4 mô hình theo cùng một cách - dùng cho evaluate.py và app.py.

Mỗi mô hình đều có hàm load_predictor() trả về một hàm
    predict_proba(danh_sách_tin_nhắn) -> mảng xác suất spam
nên nơi gọi không cần biết bên trong là scikit-learn hay PyTorch.
"""
from src.config import MODEL_NAMES, MODELS_DIR

# File/thư mục cần có để coi là mô hình đã được huấn luyện
MODEL_FILES = {
    "naive_bayes": MODELS_DIR / "naive_bayes.joblib",
    "svm": MODELS_DIR / "svm.joblib",
    "lstm": MODELS_DIR / "lstm.pt",
    "distilbert": MODELS_DIR / "distilbert" / "config.json",
}


def available_models():
    """Danh sách các mô hình đã huấn luyện xong (theo thứ tự trong MODEL_NAMES)."""
    return [name for name in MODEL_NAMES if MODEL_FILES[name].exists()]


def load_predictor(model_name):
    # Import bên trong hàm: chỉ nạp torch/transformers khi thực sự dùng tới -> khởi động nhanh hơn
    if model_name in ("naive_bayes", "svm"):
        from src.classic import load_predictor as load
    elif model_name == "lstm":
        from src.lstm_model import load_predictor as load
    elif model_name == "distilbert":
        from src.transformer_model import load_predictor as load
    else:
        raise ValueError(f"Không có mô hình tên '{model_name}'. Chọn một trong: {list(MODEL_NAMES)}")
    return load(model_name)
