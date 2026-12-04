# Phát hiện ngôn từ thù ghét & bình luận độc hại tiếng Việt

So sánh 3 mô hình phân loại bình luận mạng xã hội tiếng Việt trên bộ dữ liệu ViHSD (3 nhãn: CLEAN / OFFENSIVE / HATE), theo độ phức tạp tăng dần:

1. **TF-IDF**: word n-gram (1–2) + char n-gram (2–5), Logistic Regression và LinearSVC
2. **Word2Vec tự huấn luyện** (Skip-gram, 300 chiều): trung bình vector câu + Logistic Regression
3. **BiLSTM** (PyTorch): embedding khởi tạo từ Word2Vec, fine-tune được, chạy nhiều seed

Thí nghiệm bổ sung: NB-LR và char n-gram 1–6 cho nhánh TF-IDF, BiLSTM khởi tạo từ **FastText tự huấn luyện** (chỉ trên train, không dùng mô hình pretrained), và **kết hợp xác suất TF-IDF + BiLSTM**. Mọi trọng số đều chọn trên tập dev. Mức chênh giữa các mô hình được kiểm định bằng paired bootstrap trên Macro-F1.

Chỉ số chính: **Macro-F1** (dữ liệu lệch nhãn mạnh, CLEAN chiếm đa số).

## Điểm chính trong tiền xử lý

- Chuẩn hóa Unicode NFC, lowercase, thay URL / @mention / số bằng token đặc biệt, rút gọn ký tự lặp (`đẹppppp` → `đẹpp`).
- **Giữ nguyên teencode và từ viết biến thể** (`đ.m`, `vcll`, `k0`, `=))`), vì đây là tín hiệu quan trọng để nhận diện bình luận độc hại.
- Tách từ bằng pyvi cho nhánh word-level; nhánh character-level dùng văn bản chưa tách từ.

## Cấu trúc thư mục

```
├── data/              # hướng dẫn đặt dữ liệu (không chứa file CSV)
├── notebooks/         # notebook chạy end-to-end
├── report/            # báo cáo kết quả và đề xuất điều chỉnh
├── results/figures/   # đồ thị loss/F1, confusion matrix
├── requirements.txt
└── README.md
```

## Cách chạy

**Google Colab (khuyến nghị):**
1. Mở `notebooks/ViHSD_3_mo_hinh.ipynb` trên Colab.
2. `Runtime → Change runtime type → T4 GPU`.
3. Đăng nhập Hugging Face và bấm đồng ý điều khoản trên trang dataset `sonlam1102/vihsd` (chỉ cần làm một lần).
4. `Runtime → Run all`. Nếu `/content` chưa có dữ liệu, notebook tự tải ViHSD từ Hugging Face.

**Chạy trên máy:**
```bash
pip install -r requirements.txt
```
Sau đó sửa `DATA_DIR = "../data"` ở cell cấu hình và bỏ qua cell `!pip install`.

## Kết quả trên tập test (lần chạy 4)

| Mô hình | Accuracy | Macro-F1 | F1 OFFENSIVE | F1 HATE | Ghi chú |
|---|---|---|---|---|---|
| **Kết hợp TF-IDF + BiLSTM FastText (TB 3 seed)** | 0,8612 | **0,6652** | 0,4570 | 0,6076 | Cấu hình khuyến nghị |
| Kết hợp TF-IDF char 1–6 + BiLSTM FastText (TB 3 seed) | 0,8620 | 0,6646 | 0,4531 | 0,6093 | |
| Kết hợp TF-IDF char 1–6 + BiLSTM FastText + chỉnh độ lệch | 0,8701 | 0,6590 | 0,4587 | 0,5815 | |
| Kết hợp TF-IDF + BiLSTM W2V + chỉnh độ lệch | 0,8590 | 0,6588 | 0,4483 | 0,5981 | |
| Kết hợp TF-IDF + BiLSTM W2V | 0,8534 | 0,6557 | 0,4381 | 0,6027 | |
| Kết hợp TF-IDF + BiLSTM FastText + chỉnh độ lệch | 0,8671 | 0,6517 | 0,4647 | 0,5547 | Được chọn theo dev |
| TF-IDF char 1–6 + LogReg | 0,8581 | 0,6501 | 0,4302 | 0,5905 | |
| TF-IDF + LogReg | 0,8570 | 0,6463 | 0,4213 | 0,5887 | |
| TF-IDF + LinearSVC | 0,8717 | 0,6446 | 0,4073 | 0,5884 | |
| BiLSTM FastText, min_freq = 1 (seed tốt nhất theo dev) | 0,8322 | 0,6387 | 0,4152 | 0,5885 | |
| BiLSTM Word2Vec (seed tốt nhất theo dev) | 0,8169 | 0,6205 | 0,3874 | 0,5716 | |
| W2V-mean + LogReg | 0,7228 | 0,5379 | 0,3074 | 0,4689 | |

BiLSTM trung bình qua 3 seed (Macro-F1 test): Word2Vec 0,6125 ± 0,0075; FastText (min_freq = 1) 0,6281 ± 0,0142.

**Kết luận chính:**
- Kết hợp TF-IDF với BiLSTM FastText tốt hơn TF-IDF đơn lẻ khoảng +0,013 đến +0,019 Macro-F1. Có 3 trong 4 biến thể đạt ý nghĩa thống kê theo paired bootstrap.
- Quy trình chọn mô hình chỉ dựa trên dev cho ra 0,6517. Con số tốt nhất trên test là 0,6652. Tập dev (2.672 câu) quá nhỏ để chọn đáng tin giữa các cấu hình chênh nhau dưới 0,01.
- Với FastText, BiLSTM đơn lẻ đã ngang TF-IDF về mặt thống kê.

![Loss và Macro-F1 theo epoch, BiLSTM FastText](results/figures/loss_f1_bilstm_fasttext.png)

![Confusion matrix của mô hình được chọn theo dev](results/figures/confusion_matrix_best.png)

Chi tiết từng lần chạy nằm trong `report/` (lần 1 đến lần 4). Siêu tham số, trọng số kết hợp và độ lệch lớp đều chọn trên tập dev; tập test chỉ dùng để báo cáo.
