# CLAUDE.md: bối cảnh dự án "Phát hiện tin nhắn rác"

Đọc file này là đủ để tiếp tục làm việc. Cập nhật mục **Tiến độ** và **Kết quả** mỗi khi có thay đổi.

## 1. Bối cảnh

- Bài tập lớn môn **Trí tuệ nhân tạo**, ĐH Công nghiệp Hà Nội. Nhóm 3 sinh viên, **cả 3 mới học ML/NLP**.
- Repo: https://github.com/HaNguyen051/phat-hien-tin-nhan-rac (private, nhánh `main`).
- **Hạn nộp: khoảng 21/11/2026** (ngày 31/10/2026 user báo còn 3 tuần). Nộp **GitHub + báo cáo .docx**.
- Mẫu báo cáo: [docs/NhomXX - Phat hien tin nhan rac.docx](docs/NhomXX%20-%20Phat%20hien%20tin%20nhan%20rac.docx).
  Mẫu đã chốt toàn bộ hướng làm, mọi quyết định bên dưới đều bám theo mẫu.
- Máy: user dùng i5-13400 (10 nhân), RAM 32GB, Windows. Hai bạn còn lại dùng laptop Windows RAM 16GB. **Chỉ dùng CPU.**
- Đường dẫn dự án có tiếng Việt và dấu cách, nên khi dùng shell luôn đặt đường dẫn trong ngoặc kép.

## 2. Cách làm việc với user

- Trả lời **tiếng Việt**, ngắn gọn. User xưng "t", gọi Claude là "m".
- User muốn Claude **hỗ trợ từ đầu đến cuối**: code, chạy, báo cáo.
- Code viết **đầy đủ, chạy được**, **chú thích tiếng Việt** đủ để người mới đọc hiểu và trả lời vấn đáp.
  Chỉ dùng **file `.py`**, không dùng notebook. App demo dùng **Gradio**.
- Chỉ commit/push khi user yêu cầu.

## 3. Quyết định kỹ thuật (không tự ý đổi)

| Nội dung | Quyết định |
|---|---|
| Ngôn ngữ / môi trường | Python 3.11, venv tại `.venv/`, thư viện ghim phiên bản trong `requirements.txt` |
| Dữ liệu | UCI SMS Spam Collection, 5.574 tin. **Loại 403 tin trùng trước khi chia**, còn 5.171 (4.518 ham / 653 spam, 12,6% spam) |
| Chia tập | Phân tầng 70/15/15: train 3.619, val 776, test 776 (98 spam). `RANDOM_STATE = 42`. Cả 4 mô hình dùng chung 3 file CSV này |
| Nhãn | spam = 1 (lớp dương), ham = 0. Ngưỡng 0,5 |
| Độ đo chính | Precision / Recall / F1 **của lớp spam**, kèm PR-AUC. Không dùng accuracy để kết luận |
| Làm sạch | `clean_text()` cho NB/SVM/LSTM: lowercase, thay URL/email/tiền/số điện thoại/số bằng token `<url> <email> <money> <phone> <num>`, bỏ dấu câu. `light_clean()` cho DistilBERT: chỉ giải mã HTML và chuẩn hóa khoảng trắng |
| NB / SVM | Pipeline TF-IDF(1–2-gram, `preprocessor=clean_text`) + bộ phân loại, GridSearchCV 5-fold, scoring F1. SVM bọc `CalibratedClassifierCV` vì LinearSVC không cho xác suất |
| LSTM | Embedding(100) → BiLSTM(64) → nối h cuối 2 chiều → Dropout(0,5) → Linear. BCEWithLogitsLoss(pos_weight = ham/spam ≈ 6,92), Adam 1e-3, dừng sớm theo F1 val (patience 4) |
| DistilBERT | `distilbert-base-uncased`, max_length 64, batch 16, lr 3e-5, 3 epoch, Trainer, giữ epoch có F1 val tốt nhất |

## 4. Cấu trúc code và quy ước

```
data/raw/SMSSpamCollection        dữ liệu gốc (đã commit)
data/processed/{train,val,test}.csv   tập đã chia (đã commit, cả nhóm dùng chung)
src/config.py        đường dẫn, hằng số, MODEL_NAMES
src/preprocess.py    clean_text, light_clean, load_split, loại trùng, chia tập   (SV1)
src/eda.py           hình 2.1–2.3                                               (SV1)
src/classic.py       Naive Bayes + SVM                                          (SV1)
src/lstm_model.py    BiLSTM                                                     (SV2)
src/transformer_model.py  DistilBERT                                            (SV3)
src/evaluate.py      so sánh trên test, ma trận nhầm lẫn, PR curve, tin sai     (SV3)
src/predictor.py     available_models(), load_predictor(name)
src/plot_style.py    màu và kiểu biểu đồ dùng chung (ham xanh #2a78d6, spam cam #eb6834)
src/utils.py         spam_metrics, save_train_info / load_train_info, set_seed
app.py               demo Gradio                                                (SV3)
models/              naive_bayes.joblib, svm.joblib, lstm.pt (đã commit, khoảng 2MB mỗi file)
                     distilbert/ (~260MB, trong .gitignore, phải tự huấn luyện lại)
reports/figures/     ảnh cho báo cáo      reports/results/   csv/json kết quả
```

**Giao diện chung:** mỗi file mô hình có `load_predictor(name)`, trả về `predict_proba(list[str]) -> np.ndarray` (xác suất spam).
Mỗi lần huấn luyện ghi `reports/results/train_info_<name>.json` (có `train_time_sec`), và `evaluate.py` đọc lại file này.
Muốn thêm mô hình mới thì đăng ký ở 4 chỗ: `config.MODEL_NAMES`, `predictor.MODEL_FILES`, nhánh trong `predictor.load_predictor`, và `plot_style.MODEL_COLORS`.

## 5. Lệnh chạy

```bash
# Git Bash: thêm  export PYTHONIOENCODING=utf-8  để in được tiếng Việt
.venv/Scripts/python -m src.preprocess
.venv/Scripts/python -m src.eda
.venv/Scripts/python -m src.classic            # ~15s
.venv/Scripts/python -m src.lstm_model         # ~25s
.venv/Scripts/python -m src.transformer_model  # vài chục phút trên CPU
.venv/Scripts/python -m src.evaluate
.venv/Scripts/python app.py                    # http://127.0.0.1:7860
```

## 6. Kết quả hiện tại (tập test)

Chạy ngày 31/10/2026, test có 776 tin (98 spam), ngưỡng 0,5. Số liệu đầy đủ ở `reports/results/comparison.csv`.

| Mô hình | Acc | P | R | F1 | PR-AUC | TP/FN/FP/TN | Huấn luyện | Dự đoán ms/tin |
|---|---|---|---|---|---|---|---|---|
| Naive Bayes (alpha 0,03, giữ stopword) | 0,9897 | 0,9787 | 0,9388 | 0,9583 | 0,9795 | 92/6/2/676 | 0,2s | 0,04 |
| SVM (C=30, không class_weight, giữ stopword) | 0,9910 | 0,9892 | 0,9388 | 0,9634 | 0,9899 | 92/6/1/677 | 0,3s | 0,04 |
| BiLSTM (từ điển 2.964, tốt nhất epoch 7/11) | 0,9807 | 0,9192 | 0,9286 | 0,9239 | 0,9524 | 91/7/8/670 | 25s | 0,07 |
| DistilBERT (tốt nhất epoch 3/3, 67 triệu tham số) | 0,9923 | 0,9894 | 0,9490 | 0,9688 | 0,9884 | 93/5/1/677 | 572s | 15,5 |

Điểm để viết phần nhận xét:
- DistilBERT có F1 cao nhất, nhưng SVM chỉ kém **1 tin spam** mà dự đoán nhanh hơn khoảng 400 lần và huấn luyện dưới 1 giây.
  Vì vậy nên khuyến nghị **SVM khi triển khai thực tế**.
- Test chỉ có 98 spam, nên 1 tin tương đương khoảng 1% recall. Chênh lệch giữa NB, SVM và DistilBERT chỉ 1–2 tin, chưa đủ để khẳng định mô hình nào hơn hẳn.
- LSTM thấp nhất: dữ liệu ít (3.619 tin), embedding phải học từ đầu. Val loss tăng lại từ epoch 6 trong khi train loss tiếp tục giảm, tức là bị overfitting (xem `lstm_training_curve.png`).
- GridSearch chọn **giữ stopword** cho cả NB và SVM: tin nhắn ngắn, các từ như "you", "now", "call" vẫn mang thông tin.
- Có 3 tin spam mà cả 4 mô hình đều đoán sai. Các tin này không có số điện thoại, link hay số tiền, và viết giống tin nhắn cá nhân (xem `misclassified.csv`).
- Thời gian dự đoán thay đổi chút ít giữa các lần chạy. DistilBERT huấn luyện trong lúc máy chạy song song việc khác, nên thời gian thực có thể ngắn hơn.

## 7. Ánh xạ hình / bảng trong báo cáo

| Báo cáo | File |
|---|---|
| Bảng 2.1 | `reports/results/data_stats.csv` (bản gốc trước khi loại trùng: `data_stats_raw.csv`), chia tập: `split_stats.csv` |
| Hình 2.1 / 2.2 / 2.3 | `figures/eda_label_distribution.png` / `eda_length_distribution.png` / `eda_top_words_spam.png` (thêm `eda_top_words_ham.png`) |
| Hình 2.6 | `results/cleaning_examples.csv` (hoặc chụp màn hình output của `src.preprocess`) |
| Bảng 2.6 | `results/train_info_naive_bayes.json`, `train_info_svm.json`, `grid_search_*.csv` |
| Hình 2.7 / 2.8 / 2.10 / 2.11 | `figures/cm_naive_bayes.png` / `cm_svm.png` / `cm_lstm.png` / `cm_distilbert.png` |
| Bảng 2.7 + Hình 2.9 | `results/train_info_lstm.json`, `lstm_history.csv`, `figures/lstm_training_curve.png` |
| Bảng 2.8 | `results/train_info_distilbert.json`, `distilbert_log.csv` |
| Bảng 2.9 | `results/comparison.csv` |
| Hình 2.13 / 2.14 | `figures/compare_metrics.png` / `compare_pr_curve.png` |
| Bảng 2.10 | `results/misclassified.csv` (cột `so_mo_hinh_sai`) |
| Hình 1.1, 2.4, 2.5 | **chưa làm**: sơ đồ quy trình và use case, cần vẽ |
| Hình 2.12 | **chưa làm**: chụp giao diện app với 1 tin ham và 1 tin spam |

Bảng 2.2 (môi trường): Python 3.11.9, pandas 3.1.0, NumPy 2.4.6, matplotlib 3.11.2, scikit-learn 1.9.1,
PyTorch 2.15.0 (CPU), Transformers 5.22.1, Datasets 5.1.0, Gradio 6.31.0. Không dùng seaborn, nên xóa khỏi bảng mẫu.

## 8. Lưu ý kỹ thuật (đã gặp)

- `pd.read_csv` file gốc phải dùng `quoting=csv.QUOTE_NONE`, vì tin nhắn có dấu `"`.
- Dữ liệu gốc đã che sẵn số bằng `&lt;#&gt;` và `&lt;DECIMAL&gt;`. Hàm `clean_text` đổi chúng thành `<num>`.
- transformers 5.x: dùng `eval_strategy`, `processing_class=` (không còn `tokenizer=`), `use_cpu=True`.
  **Không còn `warmup_ratio`**: truyền số thực vào `warmup_steps`.
- `load_split()` đọc CSV với `keep_default_na=False`.
- Mô hình sklearn được pickle kèm tham chiếu tới `src.preprocess.clean_text`, nên phải chạy từ thư mục gốc dự án.
  **Sửa `clean_text` thì phải huấn luyện lại NB/SVM/LSTM.**

## 9. Tiến độ

- [x] Dựng cấu trúc, tải dữ liệu, cài môi trường
- [x] Code + chạy đủ 4 mô hình, evaluate, app demo
- [x] README.md, requirements.txt, .gitignore
- [x] Push GitHub (31/10/2026): https://github.com/HaNguyen051/phat-hien-tin-nhan-rac (private, nhánh `main`)
- [x] Đủ hình 1.1–2.14 trong báo cáo
- [x] Viết xong báo cáo (11/12/2026, 45 trang): [docs/NhomXX - Phat hien tin nhan rac.docx](docs/NhomXX%20-%20Phat%20hien%20tin%20nhan%20rac.docx).
  Đã qua 1 vòng kiểm tra số liệu/lý thuyết và đạo văn (tìm web, không phải Turnitin). Chưa commit.
  File này giờ là báo cáo thật của nhóm, không còn là mẫu trống. Bản trước khi Claude sửa: `docs/backup-bao-cao-truoc-khi-sua.docx` (không commit)
- [ ] Điền MSV, mã lớp, số nhóm, GVHD ở 2 trang bìa. Đã có tên: Nguyễn Văn Hà, Nguyễn Thu Huyền, Lâm Thị Yến Nhi
- [x] Tài liệu học cho cả nhóm kèm câu hỏi vấn đáp: [docs/giai-thich-du-an.html](docs/giai-thich-du-an.html) (30/11/2026, chưa commit)

Phân công đề xuất cho nhóm:
- **Hà** (user, nhóm trưởng): code, LSTM, DistilBERT, demo.
- **Huyền**: dữ liệu, tiền xử lý, Naive Bayes.
- **Nhi**: TF-IDF, SVM, độ đo, so sánh.
