# VietSpell AI — Đề tài 08

Phát hiện và tự động sửa lỗi chính tả văn bản tiếng Việt bằng Transformer byte-level tự xây dựng và ByT5-small fine-tuning với LoRA. Dự án sử dụng PyTorch, dữ liệu VSEC và giao diện Streamlit, không gọi API AI để dự đoán. Điểm tin cậy chưa được hiệu chuẩn; thay đổi do mô hình đề xuất không nhất thiết là lỗi thật.

## 1. Môi trường

- Windows, Visual Studio Code, PowerShell.
- Python 3.10–3.12 là lựa chọn khuyến nghị; môi trường thực nghiệm hiện tại sử dụng Python 3.15.2 và PyTorch 2.14.1+cu126 (theo log chạy thực tế).
- GPU thực nghiệm: NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM, driver 566.07.
- CUDA wheel 12.6, BF16 khi GPU hỗ trợ.

## 2. Cài đặt lần đầu trên Windows

Mở thư mục dự án trong VS Code và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường, dùng `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` rồi chạy lại lệnh kích hoạt.

Kiểm tra GPU:

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.version.cuda)"
```

Nếu PyTorch là bản CPU (`torch.version.cuda` bằng `None`), với GPU và driver thực nghiệm ở trên, cài lại bản CUDA 12.6:

```powershell
python -m pip uninstall torch -y
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Mong đợi `CUDA: True`. Với cấu hình khác, chọn wheel tương thích Python và driver tại https://pytorch.org/get-started/locally/. Không cần cài CUDA Toolkit riêng để sử dụng wheel PyTorch này.

## 3. Chuẩn bị dữ liệu

```powershell
python prepare.py
```

Kết quả ghi nhận: train 9.962, validation 1.244, test 1.246 mẫu. File JSONL được tạo trong `data/`. Nếu tải tự động thất bại, tải JSONL từ https://github.com/VSEC2021/VSEC rồi chạy `python prepare.py --input duong_dan.jsonl`. Nếu có nhiều file JSONL, ghép các dòng thành một file UTF-8. Kiểm tra điều khoản sử dụng trước khi tái phân phối. Không cần chạy lại bước này nếu dữ liệu đã có.

## 4. Huấn luyện và đánh giá Transformer

```powershell
python -u train.py --model transformer --epochs 20 --batch 8
python evaluate.py --model transformer --batch 8
```

Checkpoint: `checkpoints/transformer.pt`. Nếu đã huấn luyện xong, không cần train lại. Phiên bản đánh giá mới xử lý theo batch, tái sử dụng encoder và hiển thị thanh tiến độ.

## 5. Huấn luyện và đánh giá ByT5-small (LoRA)

Kiểm thử nhanh trên 100 mẫu trước:

```powershell
python -u train.py --model byt5 --epochs 1 --batch 8 --limit 100
```

`smoke test: True` là chạy thử; kết quả lưu riêng trong `checkpoints/smoke/` và `results/smoke/`.

Huấn luyện chính thức:

```powershell
python -u train.py --model byt5 --epochs 3 --batch 8
```

`smoke test: False` là huấn luyện toàn bộ tập train đủ điều kiện. Nếu gặp CUDA out of memory, giảm `--batch` xuống 4, 2 hoặc 1. Batch 8 đã chạy thử thành công trên RTX 3050 4 GB nhưng không bảo đảm mọi batch đều vừa bộ nhớ. Theo dõi tiến độ và loss trên Terminal; có thể mở Terminal khác và chạy `nvidia-smi -l 2`. Nhấn Ctrl+C ở Terminal theo dõi để thoát mà không dừng huấn luyện.

LoRA được cài đặt trực tiếp trong `train.py`, rank mặc định 8, alpha 16, áp dụng vào các lớp attention q/v, đóng băng trọng số gốc. ByT5 dùng AdamW, learning rate mặc định 3e-4, gradient accumulation mặc định 8 micro-batch (batch 8 tương ứng tối đa 64 mẫu mỗi lần cập nhật), gradient checkpointing và BF16 khi hỗ trợ. Chỉ 593.920/300.231.680 tham số được cập nhật ở cấu hình thực nghiệm. Khi validation loss cải thiện, adapter được hợp nhất vào trọng số ByT5 chuẩn và lưu tại `checkpoints/byt5/`, tương thích trình tải mô hình hiện tại. Chưa hỗ trợ resume optimizer hoặc tiếp tục từ batch bị gián đoạn; chạy lại lệnh train sẽ bắt đầu một lượt huấn luyện mới.

Sau khi huấn luyện chính thức hoàn tất:

```powershell
python evaluate.py --model byt5 --batch 8
```

Lưu ý: `evaluate.py` hiện chỉ dự đoán song song theo batch đối với Transformer; ByT5 vẫn sinh từng câu, dù có thanh tiến độ và tham số `--batch` để chia nhóm dữ liệu. Không dùng checkpoint smoke để báo cáo kết quả chính thức.

## 6. Chạy giao diện

```powershell
python -m streamlit run app.py
```

Mở http://localhost:8501. Cần checkpoint tương ứng với mô hình được chọn. Giao diện hỗ trợ nhập văn bản, tải TXT/DOCX, đề xuất sửa, xem vùng thay đổi, thống kê và xuất kết quả; lịch sử trong phiên và xem chỉ số thực nghiệm.

## 7. Phương pháp và đánh giá

VSEC JSONL: ghép âm tiết theo id, chọn phương án sửa đầu tiên, loại bản ghi thiếu phương án hoặc không khớp văn bản sau chuẩn hóa. Chuẩn hóa NFC và khoảng trắng; loại câu nguồn hoặc đích trên 510 byte khi train/evaluate. Chia 80/10/10 theo nhóm câu đích để hạn chế rò rỉ, bổ sung câu đúng trong từng split. Sử dụng cùng split cho hai mô hình.

Transformer encoder-decoder 2+2 tầng, d=128, 4 heads, byte UTF-8; teacher forcing, cross entropy bỏ qua PAD, AdamW. ByT5-small pretrained được fine-tune bằng LoRA như mô tả ở trên. Hai mô hình chọn checkpoint theo validation loss, đánh giá trên cùng test set; không chọn tham số theo test. Không quy toàn bộ chênh lệch cho kiến trúc vì ByT5 có pretraining.

- Sentence accuracy: tỷ lệ câu khớp hoàn toàn.
- Detection Precision/Recall/F1: khớp vùng token thay đổi; Correction Precision/Recall/F1: khớp cả vùng và nội dung thay thế (micro).
- CER/WER: tổng edit distance chia tổng số ký tự/token tham chiếu. Token là đơn vị phân tách khoảng trắng, không phải từ ngôn ngữ học.
- Confidence: trung bình nhân xác suất token sinh ra, không phải xác suất câu đúng.

Kết quả lưu trong `results/`: `<model>_history.json`, `<model>_metrics.json`, `<model>_errors.json`. Căn chỉnh SequenceMatcher có thể không duy nhất; lựa chọn đáp án sửa đầu tiên có thể làm giảm điểm cho phương án đúng khác.

### Kết quả thực nghiệm đã ghi nhận

Transformer: 20 epoch, batch 8; train loss cuối 0,7812; validation loss cuối 0,5455; đánh giá 1.246 mẫu trong 4 phút 36 giây. Sentence accuracy 0,32%, CER 44,11%, WER 77,22%, correction F1 0,49%, detection F1 2,62%. Baseline còn yếu, cần phân tích lỗi. ByT5 đã chạy thử thành công và đang huấn luyện chính thức tại thời điểm cập nhật README; chưa có kết quả test chính thức để so sánh. Không sử dụng số liệu giả.

## 8. Google Colab (tùy chọn)

Không bắt buộc dùng Colab nếu huấn luyện được trên Windows. Nếu dùng notebook `Train_Colab.ipynb`, cần cập nhật ZIP chứa `train.py` LoRA và `evaluate.py` mới, sửa các lệnh trong notebook theo mục 4–5 (bỏ tiền tố PowerShell). Bật GPU trong Runtime, chạy các ô theo thứ tự và tải checkpoints/results về sau khi hoàn thành. Notebook gốc chưa được cập nhật trong lần sửa README này.

## 9. Đưa mã nguồn lên GitHub

Đặt file tên chính xác `.gitignore` (có dấu chấm đầu), bỏ qua `.venv/`, `data/`, `checkpoints/`, cache, trọng số mô hình và thông tin bí mật. Giữ các file chỉ số/lịch sử thực nghiệm phù hợp để báo cáo; kiểm tra quyền sử dụng trước khi commit các file errors có chứa văn bản VSEC.

Có thể mở Terminal mới để push trong lúc train, không cần deactivate môi trường hoặc đóng Terminal huấn luyện. Chỉ commit các file đã ghi xong.

```powershell
git init
git add .
git status
```

Kiểm tra danh sách staged, bảo đảm không có dataset, môi trường ảo, trọng số, thông tin bí mật hoặc nội dung không được phép tái phân phối. Sau đó (với repository GitHub mới, chưa có remote):

```powershell
git commit -m "VietSpell AI Deep Learning"
git branch -M main
git remote add origin LINK_GITHUB_CUA_BAN
git push -u origin main
```

Nếu đã có remote, kiểm tra bằng `git remote -v` thay vì thêm lần nữa. Sau khi huấn luyện/đánh giá hoàn tất, commit bổ sung kết quả được phép chia sẻ. Người clone repo cần tự cài thư viện, chuẩn bị dữ liệu và huấn luyện hoặc nhận checkpoint qua kênh phân phối phù hợp.

## 10. Giới hạn

DOCX chỉ lấy đoạn văn bản thường, không bảo toàn định dạng/bảng. Giới hạn 510 byte mỗi câu và 10.000 ký tự mỗi lượt trong ứng dụng. Không bảo đảm sửa đúng tiếng lóng, tên riêng, câu không dấu hoặc lỗi ngoài phân bố VSEC. Giao diện lưu lịch sử trong phiên, không lưu DB. Kết quả phải được người dùng duyệt. Baseline byte-level có thể cần nhiều epoch để học sao chép. Số epoch và cấu hình trên không bảo đảm chất lượng. Chưa xác nhận toàn bộ chức năng giao diện và kết quả chính thức ByT5 trên máy thực nghiệm.

## 11. Nguồn tham khảo

- VSEC: https://github.com/VSEC2021/VSEC ; https://arxiv.org/abs/2111.00640
- ByT5: https://huggingface.co/google/byt5-small ; https://arxiv.org/abs/2105.13626
- Transformer: https://arxiv.org/abs/1706.03762
- LoRA: https://arxiv.org/abs/2106.09685
