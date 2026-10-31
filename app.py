"""Ứng dụng demo phát hiện tin nhắn rác - Sinh viên 3.

Chạy:  python app.py     rồi mở trình duyệt tại http://127.0.0.1:7860

Chức năng (theo use case "Kiểm tra tin nhắn" - Bảng 2.3):
  1. Người dùng nhập nội dung tin nhắn và chọn mô hình.
  2. Nhấn "Kiểm tra" -> hệ thống làm sạch, dự đoán, hiển thị nhãn và xác suất spam.
  3. Nhấn "So sánh tất cả mô hình" -> xem kết quả của mọi mô hình cùng lúc.
  Nếu nội dung rỗng -> thông báo yêu cầu nhập lại.
"""
import sys

import gradio as gr
import pandas as pd

from src.config import MODEL_NAMES, THRESHOLD
from src.predictor import available_models, load_predictor

AVAILABLE = available_models()
DISPLAY_TO_KEY = {MODEL_NAMES[k]: k for k in AVAILABLE}
PREDICTORS = {}  # mô hình được tải một lần rồi dùng lại

EXAMPLES = [
    "Hey, are we still meeting for lunch tomorrow at 12?",
    "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461. Valid 12 hours only.",
    "Sorry, I'll call you later. I'm in a meeting right now.",
    "URGENT! Your mobile number has won a £2000 bonus. Txt CLAIM to 81010 to collect. T&C www.dbuk.net",
    "Free entry in 2 a weekly competition to win FA Cup final tickets. Text FA to 87121 to receive entry.",
]


def predict(model_key, text):
    if model_key not in PREDICTORS:
        PREDICTORS[model_key] = load_predictor(model_key)
    return float(PREDICTORS[model_key]([text])[0])


def check_message(text, model_display):
    if not text or not text.strip():
        gr.Warning("Nội dung tin nhắn đang trống, vui lòng nhập lại!")
        return "", None
    p_spam = predict(DISPLAY_TO_KEY[model_display], text)
    if p_spam >= THRESHOLD:
        verdict = "## 🚫 Tin nhắn RÁC (spam)"
    else:
        verdict = "## ✅ Tin nhắn THƯỜNG (ham)"
    verdict += f"\nXác suất spam theo **{model_display}**: **{p_spam:.1%}**"
    return verdict, {"spam": p_spam, "ham": 1 - p_spam}


def compare_all(text):
    if not text or not text.strip():
        gr.Warning("Nội dung tin nhắn đang trống, vui lòng nhập lại!")
        return None
    rows = []
    for key in AVAILABLE:
        p_spam = predict(key, text)
        rows.append({
            "Mô hình": MODEL_NAMES[key],
            "Xác suất spam": f"{p_spam:.1%}",
            "Kết luận": "spam" if p_spam >= THRESHOLD else "ham",
        })
    return pd.DataFrame(rows)


with gr.Blocks(title="Phát hiện tin nhắn rác") as demo:
    gr.Markdown(
        "# 📱 Phát hiện tin nhắn rác (SMS Spam)\n"
        "Nhập một tin nhắn **tiếng Anh**, chọn mô hình rồi nhấn **Kiểm tra**."
    )
    with gr.Row():
        with gr.Column(scale=3):
            text_in = gr.Textbox(label="Nội dung tin nhắn", lines=4,
                                 placeholder="Ví dụ: Congratulations! You've won a free iPhone...")
            model_in = gr.Dropdown(choices=list(DISPLAY_TO_KEY), value=next(iter(DISPLAY_TO_KEY), None),
                                   label="Mô hình")
            with gr.Row():
                check_btn = gr.Button("Kiểm tra", variant="primary")
                compare_btn = gr.Button("So sánh tất cả mô hình")
            gr.Examples(EXAMPLES, inputs=text_in, label="Tin nhắn mẫu")
        with gr.Column(scale=2):
            verdict_out = gr.Markdown()
            label_out = gr.Label(label="Xác suất dự đoán", num_top_classes=2)
            compare_out = gr.Dataframe(label="Kết quả của từng mô hình", interactive=False)

    check_btn.click(check_message, inputs=[text_in, model_in], outputs=[verdict_out, label_out])
    text_in.submit(check_message, inputs=[text_in, model_in], outputs=[verdict_out, label_out])
    compare_btn.click(compare_all, inputs=text_in, outputs=compare_out)


if __name__ == "__main__":
    if not AVAILABLE:
        sys.exit("Chưa có mô hình nào được huấn luyện. Xem hướng dẫn trong README.md.")
    print("Đang tải mô hình:", ", ".join(MODEL_NAMES[k] for k in AVAILABLE))
    for key in AVAILABLE:
        PREDICTORS[key] = load_predictor(key)
    demo.launch()
