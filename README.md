# Phát hiện ngôn từ thù ghét & bình luận độc hại tiếng Việt

So sánh 3 mô hình phân loại bình luận mạng xã hội tiếng Việt trên bộ dữ liệu ViHSD (3 nhãn: CLEAN / OFFENSIVE / HATE), theo độ phức tạp tăng dần:

1. **TF-IDF**: word n-gram (1–2) + char n-gram (2–5), Logistic Regression và LinearSVC
2. **Word2Vec tự huấn luyện** (Skip-gram, 300 chiều): trung bình vector câu + Logistic Regression
3. **BiLSTM** (PyTorch): embedding khởi tạo từ Word2Vec, fine-tune được

Chỉ số chính: **Macro-F1** (dữ liệu lệch nhãn mạnh, CLEAN chiếm đa số).

## Điểm chính trong tiền xử lý

- Chuẩn hóa Unicode NFC, lowercase, thay URL / @mention / số bằng token đặc biệt, rút gọn ký tự lặp (`đẹppppp` → `đẹpp`).
- **Giữ nguyên teencode và từ viết biến thể** (`đ.m`, `vcll`, `k0`, `=))`), vì đây là tín hiệu quan trọng để nhận diện bình luận độc hại.
- Tách từ bằng pyvi cho nhánh word-level; nhánh character-level dùng văn bản chưa tách từ.

## Cấu trúc thư mục

```
├── data/              # hướng dẫn đặt dữ liệu (không chứa file CSV)
├── notebooks/         # notebook chạy end-to-end
├── results/figures/   # đồ thị, confusion matrix
├── requirements.txt
└── README.md
```

## Cách chạy

**Google Colab (khuyến nghị):**
1. Mở `notebooks/ViHSD_3_mo_hinh.ipynb` trên Colab.
2. `Runtime → Change runtime type → T4 GPU`.
3. Upload `train.csv`, `dev.csv`, `test.csv` vào `/content`.
4. `Runtime → Run all`.

**Chạy trên máy:**
```bash
pip install -r requirements.txt
```
Sau đó sửa `DATA_DIR = "../data"` ở cell cấu hình và bỏ qua cell `!pip install`.

## Kết quả trên tập test

<!-- Điền số liệu sau khi chạy notebook (bảng ở phần 6) -->

| Mô hình | Accuracy | Macro-F1 | F1 CLEAN | F1 OFFENSIVE | F1 HATE |
|---|---|---|---|---|---|
| TF-IDF + LogReg | | | | | |
| TF-IDF + LinearSVC | | | | | |
| W2V-mean + LogReg | | | | | |
| BiLSTM (W2V init) | | | | | |

Siêu tham số và việc chọn mô hình tốt nhất đều dựa trên tập dev; tập test chỉ dùng để báo cáo.
