# Khung báo cáo kỹ thuật — VietSpell AI
## Tóm tắt
Nghiên cứu phát hiện và sửa chính tả tiếng Việt bằng hai mô hình encoder-decoder: Transformer byte-level và ByT5. Dữ liệu VSEC được chia theo câu đích; hai mô hình đánh giá trên cùng tập kiểm thử. Điền kết quả thực nghiệm sau huấn luyện.
## 1. Phát biểu bài toán
Đầu vào câu tiếng Việt có thể chứa lỗi; đầu ra câu được sửa và vị trí khác biệt. Mục tiêu giảm lỗi mà hạn chế sửa nhầm câu đúng.
## 2. Dữ liệu và tiền xử lý
Mô tả VSEC, số mẫu thực tế sau lọc, train/validation/test, NFC, câu đúng bổ sung, giới hạn byte. Ghi lại số lượng từ prepare.py.
## 3. Kiến trúc
Transformer tự xây dựng: embedding byte + vị trí, encoder/decoder, multi-head attention, FFN, causal mask, softmax. ByT5: pretrained byte-to-byte Transformer, fine-tune trên cặp câu. Vẽ sơ đồ input → encoder → decoder → output → diff.
## 4. Thiết lập thực nghiệm
Ghi GPU, seed 42, batch, epochs, learning rate, AdamW, thời gian chạy và validation loss. Chọn checkpoint theo validation. Báo cáo cấu hình thực tế thay vì mặc định nếu thay đổi.
## 5. Kết quả
| Mô hình | Accuracy câu | Detection P/R/F1 | Correction P/R/F1 | CER | WER |
|---|---|---|---|---|---|
| Transformer | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| ByT5 | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
Dùng JSON trong results để điền bảng, chèn biểu đồ train/validation loss và so sánh. Không khẳng định mô hình nào hơn trước khi đo.
## 6. Phân tích lỗi
Lấy ví dụ thật từ results/*_errors.json: thiếu dấu, thay phụ âm, tên riêng, sửa thừa, bỏ sót. Phân tích nguyên nhân, nêu hạn chế nhiều đáp án đúng và dữ liệu lệch phân bố.
## 7. Demo
Ảnh giao diện: nhập câu, tải file, chọn mô hình, vùng thay đổi, tải kết quả, lịch sử, biểu đồ. Thử cả câu đúng và câu sai. 
## 8. Kết luận
Tóm tắt kết quả đo được, hạn chế và hướng phát triển. 
## Tài liệu tham khảo (IEEE)
[1] VSEC, https://arxiv.org/abs/2111.00640.
[2] ByT5, https://arxiv.org/abs/2105.13626.
[3] Attention Is All You Need, https://arxiv.org/abs/1706.03762.
