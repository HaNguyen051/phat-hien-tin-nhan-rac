# Phát hiện tin nhắn rác (SMS Spam Detection)

Bài tập lớn học phần **Trí tuệ nhân tạo**, Trường Đại học Công nghiệp Hà Nội.

Chương trình phân loại tin nhắn SMS tiếng Anh thành **ham** (tin thường) hoặc **spam** (tin rác).
Nhóm xây dựng và so sánh 4 mô hình, từ học máy truyền thống đến học sâu, trên bộ dữ liệu
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection),
kèm một ứng dụng demo để kiểm tra tin nhắn bất kỳ. Toàn bộ chạy trên CPU.

| Mô hình | Biểu diễn văn bản | Thư viện |
|---|---|---|
| Naive Bayes (MultinomialNB) | TF-IDF (1–2-gram) | scikit-learn |
| SVM (LinearSVC) | TF-IDF (1–2-gram) | scikit-learn |
| BiLSTM | Embedding học cùng mô hình | PyTorch |
| DistilBERT (tinh chỉnh) | WordPiece + Transformer tiền huấn luyện | Hugging Face Transformers |

## Kết quả trên tập test (776 tin nhắn, 98 spam)

| Mô hình | Accuracy | Precision | Recall | **F1** | PR-AUC | Thời gian huấn luyện | Dự đoán (ms/tin) |
|---|---|---|---|---|---|---|---|
| Naive Bayes | 0,990 | 0,979 | 0,939 | 0,958 | 0,980 | 0,2 giây | 0,04 |
| SVM (LinearSVC) | 0,991 | 0,989 | 0,939 | 0,963 | **0,990** | 0,3 giây | 0,04 |
| BiLSTM | 0,981 | 0,919 | 0,929 | 0,924 | 0,952 | 25 giây | 0,07 |
| DistilBERT | **0,992** | **0,989** | **0,949** | **0,969** | 0,988 | 9,5 phút | 15,5 |

Precision/Recall/F1 tính cho lớp spam, ngưỡng 0,5. Thời gian đo trên CPU Intel i5-13400.
DistilBERT cho F1 cao nhất. SVM chỉ kém DistilBERT đúng 1 tin spam, nhưng dự đoán nhanh hơn khoảng 400 lần.

![So sánh các mô hình](reports/figures/compare_metrics.png)

## Cấu trúc thư mục

```
phat-hien-tin-nhan-rac/
├── data/
│   ├── raw/SMSSpamCollection     # dữ liệu gốc từ UCI (5.574 tin nhắn)
│   └── processed/                # train.csv / val.csv / test.csv (đã loại trùng, chia 70/15/15)
├── src/
│   ├── config.py                 # đường dẫn, hằng số dùng chung
│   ├── preprocess.py             # làm sạch văn bản, loại trùng, chia tập
│   ├── eda.py                    # phân tích khám phá dữ liệu, vẽ biểu đồ
│   ├── classic.py                # TF-IDF + Naive Bayes, SVM
│   ├── lstm_model.py             # mô hình BiLSTM (PyTorch)
│   ├── transformer_model.py      # tinh chỉnh DistilBERT
│   ├── evaluate.py               # so sánh các mô hình trên tập test
│   ├── predictor.py              # tải mô hình theo một giao diện chung
│   ├── plot_style.py             # kiểu vẽ biểu đồ dùng chung
│   └── utils.py                  # hàm tính độ đo, lưu thông tin huấn luyện
├── models/                       # mô hình đã huấn luyện (DistilBERT không đưa lên GitHub)
├── reports/
│   ├── figures/                  # hình dùng trong báo cáo
│   └── results/                  # bảng kết quả (.csv, .json)
├── docs/                         # báo cáo (.docx)
├── app.py                        # ứng dụng demo (Gradio)
└── requirements.txt
```

## Cài đặt (Windows)

Yêu cầu: **Python 3.11**, RAM từ 8GB (khuyên dùng 16GB khi huấn luyện DistilBERT).

```powershell
git clone <đường-dẫn-repo>
cd phat-hien-tin-nhan-rac
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Chạy chương trình

Chạy các lệnh dưới đây tại thư mục gốc của dự án, sau khi đã kích hoạt môi trường ảo.

```powershell
python -m src.preprocess          # 1. làm sạch, loại trùng, chia train/val/test
python -m src.eda                 # 2. vẽ biểu đồ phân tích dữ liệu
python -m src.classic             # 3. huấn luyện Naive Bayes + SVM   (~15 giây)
python -m src.lstm_model          # 4. huấn luyện BiLSTM              (~30 giây)
python -m src.transformer_model   # 5. tinh chỉnh DistilBERT          (~10-30 phút trên CPU)
python -m src.evaluate            # 6. so sánh các mô hình trên tập test
python app.py                     # 7. mở demo tại http://127.0.0.1:7860
```

- Repo đã có sẵn dữ liệu đã chia và các mô hình Naive Bayes, SVM, LSTM, nên có thể chạy ngay
  `python app.py`. Riêng DistilBERT (~260MB) vượt giới hạn của GitHub nên cần chạy bước 5 để có.
- Nếu bước 6 hoặc 7 chưa có DistilBERT thì chương trình tự bỏ qua và dùng 3 mô hình còn lại.
- Nếu terminal hiện lỗi font tiếng Việt, chạy `set PYTHONIOENCODING=utf-8` (cmd) hoặc
  `$env:PYTHONIOENCODING="utf-8"` (PowerShell) trước.

## Phân công

| Thành viên | Công việc |
|---|---|
| Sinh viên 1 | Tiền xử lý, phân tích dữ liệu; Naive Bayes và SVM (`preprocess.py`, `eda.py`, `classic.py`) |
| Sinh viên 2 | Mô hình LSTM (`lstm_model.py`) |
| Sinh viên 3 | Tinh chỉnh DistilBERT; so sánh kết quả; ứng dụng demo (`transformer_model.py`, `evaluate.py`, `app.py`) |

## Tài liệu tham khảo chính

- T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami. *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* DocEng 2011.
- V. Sanh et al. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* 2019.
- S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural Computation, 1997.
