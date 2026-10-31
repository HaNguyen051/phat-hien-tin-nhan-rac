"""Tiền xử lý dữ liệu - Sinh viên 1.

Chạy:  python -m src.preprocess

Các bước:
  1. Đọc file gốc SMSSpamCollection (tự tải từ UCI nếu chưa có).
  2. Thống kê dữ liệu trước và sau khi loại trùng (-> Bảng 2.1).
  3. Loại các tin nhắn trùng lặp.
  4. Chia phân tầng train/validation/test = 70/15/15, lưu ra CSV.
     Cả 4 mô hình đều đọc chung 3 file này -> so sánh công bằng.
  5. In ví dụ tin nhắn trước và sau khi làm sạch (-> Hình 2.6).

File này cũng chứa hai hàm làm sạch mà các mô hình khác import:
  - clean_text(): làm sạch kỹ, dùng cho Naive Bayes, SVM, LSTM.
  - light_clean(): làm sạch nhẹ, dùng cho DistilBERT.
"""
import csv
import html
import io
import re
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_URL, ID2LABEL, LABEL2ID, RANDOM_STATE, RAW_DATA_FILE, RESULTS_DIR,
    TEST_FILE, TEST_SIZE, TRAIN_FILE, VAL_FILE, VAL_SIZE, ensure_dirs,
)

# =====================================================================
# 1. LÀM SẠCH VĂN BẢN
# =====================================================================
# Số điện thoại, đường link, ký hiệu tiền là dấu hiệu rất mạnh của spam.
# Vì vậy KHÔNG xóa chúng mà thay bằng một token chung, ví dụ:
#   "Call 09061701461 to claim £900"  ->  "call <phone> to claim <money>"
# Như vậy mô hình học được "tin có số điện thoại" thay vì phải nhớ từng số cụ thể.

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL_RE = re.compile(
    r"https?://\S+|www\.\S+|\b[\w.-]+\.(?:com|net|org|co\.uk|biz|info)\b\S*"
)
# Tiền: £1.50, $100, £100,000, 150p (150 pence), 3GBP hoặc ký hiệu £ đứng riêng
MONEY_RE = re.compile(r"[£$€]\s?\d+(?:[.,]\d+)*|\b\d+(?:\.\d+)?\s?(?:p|gbp)\b|[£$€]")
# Số điện thoại: dãy từ 8 ký tự số trở lên (có thể có dấu gạch ngang),
# hoặc viết tách nhóm bằng dấu cách như "0800 123 4567"
PHONE_RE = re.compile(r"\+?\d[\d-]{6,}\d|\b\d{3,5} \d{3,4} ?\d{3,4}\b")
# Các con số còn lại (mã số, ngày tháng, số lượng...)
NUM_RE = re.compile(r"\d+")
# Dữ liệu gốc đã che sẵn một số con số bằng "&lt;#&gt;" và "&lt;DECIMAL&gt;"
PLACEHOLDER_RE = re.compile(r"<#>|<decimal>")
# Sau khi thay thế, chỉ giữ lại token đặc biệt hoặc từ gồm chữ cái (cho phép dấu ' như don't)
TOKEN_RE = re.compile(r"<(?:url|email|phone|money|num)>|[a-z]+(?:'[a-z]+)?")


def clean_text(text):
    """Làm sạch kỹ cho Naive Bayes, SVM và LSTM.

    Trả về chuỗi các từ cách nhau bởi dấu cách, ví dụ:
    "WINNER!! Call 09061701461. Claim £900" -> "winner call <phone> claim <money>"
    """
    text = html.unescape(str(text))   # "&lt;" -> "<", "&amp;" -> "&"
    text = text.lower()               # chuyển về chữ thường
    text = PLACEHOLDER_RE.sub(" <num> ", text)
    # Thứ tự quan trọng: email trước url (vì email chứa ".com"), tiền trước số điện thoại
    text = EMAIL_RE.sub(" <email> ", text)
    text = URL_RE.sub(" <url> ", text)
    text = MONEY_RE.sub(" <money> ", text)
    text = PHONE_RE.sub(" <phone> ", text)
    text = NUM_RE.sub(" <num> ", text)
    # Lấy ra các token hợp lệ -> tự động bỏ dấu câu, ký tự đặc biệt
    tokens = TOKEN_RE.findall(text)
    return " ".join(tokens)


def light_clean(text):
    """Làm sạch nhẹ cho DistilBERT: chỉ giải mã HTML và chuẩn hóa khoảng trắng.

    Transformer đã được tiền huấn luyện trên văn bản tự nhiên, nên cần giữ
    nguyên dấu câu, con số... để mô hình tự hiểu ngữ cảnh.
    """
    text = html.unescape(str(text))
    return " ".join(text.split())


# =====================================================================
# 2. ĐỌC DỮ LIỆU
# =====================================================================

def download_raw_data():
    """Tải file zip từ UCI và giải nén file SMSSpamCollection vào data/raw/."""
    print(f"Chưa có dữ liệu, đang tải từ {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL) as response:
        content = response.read()
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        RAW_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        RAW_DATA_FILE.write_bytes(z.read("SMSSpamCollection"))
    print(f"Đã lưu vào {RAW_DATA_FILE}")


def load_raw_data():
    """Đọc file gốc: mỗi dòng gồm  nhãn <TAB> nội dung tin nhắn."""
    if not RAW_DATA_FILE.exists():
        download_raw_data()
    df = pd.read_csv(
        RAW_DATA_FILE,
        sep="\t",
        header=None,
        names=["label_name", "text"],
        quoting=csv.QUOTE_NONE,  # tin nhắn có chứa dấu ", không được coi là ký tự trích dẫn
        encoding="utf-8",
    )
    df["label"] = df["label_name"].map(LABEL2ID)
    return df


def load_split(name):
    """Đọc một tập đã chia: name là "train", "val" hoặc "test".

    Trả về DataFrame có các cột: label (0/1), label_name (ham/spam), text (nội dung gốc).
    """
    path = {"train": TRAIN_FILE, "val": VAL_FILE, "test": TEST_FILE}[name]
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Hãy chạy trước: python -m src.preprocess")
    # keep_default_na=False để tin nhắn như "NA" không bị đọc thành giá trị rỗng
    return pd.read_csv(path, keep_default_na=False)


# =====================================================================
# 3. THỐNG KÊ VÀ CHIA TẬP
# =====================================================================

def describe(df):
    """Thống kê số lượng, tỉ lệ, độ dài trung bình theo từng nhãn (Bảng 2.1)."""
    rows = []
    for label_id, label_name in ID2LABEL.items():
        part = df[df["label"] == label_id]
        rows.append({
            "Nhãn": label_name.capitalize(),
            "Số tin nhắn": len(part),
            "Tỉ lệ (%)": round(100 * len(part) / len(df), 1),
            "Độ dài TB (ký tự)": round(part["text"].str.len().mean(), 1),
            "Độ dài TB (từ)": round(part["text"].str.split().str.len().mean(), 1),
        })
    rows.append({
        "Nhãn": "Tổng",
        "Số tin nhắn": len(df),
        "Tỉ lệ (%)": 100.0,
        "Độ dài TB (ký tự)": round(df["text"].str.len().mean(), 1),
        "Độ dài TB (từ)": round(df["text"].str.split().str.len().mean(), 1),
    })
    return pd.DataFrame(rows)


def split_data(df):
    """Chia phân tầng (stratified) để tỉ lệ spam ở 3 tập giống nhau."""
    train_df, temp_df = train_test_split(
        df,
        test_size=VAL_SIZE + TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=temp_df["label"],
        random_state=RANDOM_STATE,
    )
    return train_df, val_df, test_df


def main():
    ensure_dirs()

    # --- Đọc dữ liệu gốc ---
    df = load_raw_data()
    print(f"Đọc được {len(df)} tin nhắn từ {RAW_DATA_FILE.name}\n")
    stats_raw = describe(df)
    print("Thống kê dữ liệu GỐC:")
    print(stats_raw.to_string(index=False), "\n")

    # --- Loại trùng lặp ---
    # Nếu cùng một tin nằm ở cả train và test thì mô hình như được "lộ đề",
    # điểm trên tập test sẽ cao hơn thực tế. Vì vậy phải loại trùng TRƯỚC khi chia.
    n_dup = df.duplicated(subset="text").sum()
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"Loại {n_dup} tin nhắn trùng lặp -> còn {len(df)} tin nhắn\n")
    stats = describe(df)
    print("Thống kê dữ liệu SAU KHI LOẠI TRÙNG (dùng cho Bảng 2.1):")
    print(stats.to_string(index=False), "\n")
    stats_raw.to_csv(RESULTS_DIR / "data_stats_raw.csv", index=False, encoding="utf-8-sig")
    stats.to_csv(RESULTS_DIR / "data_stats.csv", index=False, encoding="utf-8-sig")

    # --- Chia tập và lưu lại ---
    train_df, val_df, test_df = split_data(df)
    columns = ["label", "label_name", "text"]
    train_df[columns].to_csv(TRAIN_FILE, index=False)
    val_df[columns].to_csv(VAL_FILE, index=False)
    test_df[columns].to_csv(TEST_FILE, index=False)

    split_rows = []
    for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        split_rows.append({
            "Tập": name,
            "Số tin nhắn": len(part),
            "Ham": int((part["label"] == 0).sum()),
            "Spam": int((part["label"] == 1).sum()),
            "Tỉ lệ spam (%)": round(100 * part["label"].mean(), 1),
        })
    split_stats = pd.DataFrame(split_rows)
    split_stats.to_csv(RESULTS_DIR / "split_stats.csv", index=False, encoding="utf-8-sig")
    print("Kết quả chia tập:")
    print(split_stats.to_string(index=False), "\n")
    print(f"Đã lưu: {TRAIN_FILE.name}, {VAL_FILE.name}, {TEST_FILE.name} vào {TRAIN_FILE.parent}\n")

    # --- Ví dụ trước/sau khi làm sạch (Hình 2.6) ---
    examples = pd.concat([
        train_df[train_df["label"] == 1].sample(4, random_state=RANDOM_STATE),
        train_df[train_df["label"] == 0].sample(2, random_state=RANDOM_STATE),
    ])
    examples = examples.assign(text_clean=examples["text"].map(clean_text))
    examples[["label_name", "text", "text_clean"]].to_csv(
        RESULTS_DIR / "cleaning_examples.csv", index=False, encoding="utf-8-sig"
    )
    print("Ví dụ tin nhắn trước và sau khi làm sạch:")
    for _, row in examples.iterrows():
        print(f"[{row['label_name']}]")
        print(f"  Trước: {row['text']}")
        print(f"  Sau  : {row['text_clean']}")


if __name__ == "__main__":
    main()
