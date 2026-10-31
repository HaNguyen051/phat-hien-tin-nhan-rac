"""Cấu hình dùng chung cho toàn bộ dự án: đường dẫn, hằng số, tên mô hình.

Mọi file khác đều import từ đây, nên muốn đổi đường dẫn hay random_state
thì chỉ cần sửa một chỗ.
"""
from pathlib import Path

# Thư mục gốc của dự án (thư mục chứa src/)
ROOT_DIR = Path(__file__).resolve().parent.parent

# ---- Dữ liệu ----
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_FILE = DATA_DIR / "raw" / "SMSSpamCollection"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "val.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"

# ---- Mô hình và kết quả ----
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
RESULTS_DIR = ROOT_DIR / "reports" / "results"

# Cố định hạt giống ngẫu nhiên để lần chạy nào cũng ra cùng kết quả
RANDOM_STATE = 42

# Tỉ lệ chia tập: 70% train, 15% validation, 15% test
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Quy ước nhãn: spam là lớp dương (positive) = 1
LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {0: "ham", 1: "spam"}

# Ngưỡng xác suất: >= 0.5 thì coi là spam
THRESHOLD = 0.5

# Tên rút gọn (dùng trong code, tên file) -> tên hiển thị (dùng trong báo cáo, app)
MODEL_NAMES = {
    "naive_bayes": "Naive Bayes",
    "svm": "SVM (LinearSVC)",
    "lstm": "LSTM",
    "distilbert": "Transformer (DistilBERT)",
}


def ensure_dirs():
    """Tạo các thư mục đầu ra nếu chưa có."""
    for d in (PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
