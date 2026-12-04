# Phát hiện ngôn từ thù ghét & bình luận độc hại tiếng Việt

So sánh 3 mô hình phân loại bình luận mạng xã hội tiếng Việt trên bộ dữ liệu ViHSD (3 nhãn: CLEAN / OFFENSIVE / HATE), theo độ phức tạp tăng dần:

1. **TF-IDF**: word n-gram (1–2) + char n-gram (2–5), Logistic Regression và LinearSVC
2. **Word2Vec tự huấn luyện** (Skip-gram, 300 chiều): trung bình vector câu + Logistic Regression
3. **BiLSTM** (PyTorch): embedding khởi tạo từ Word2Vec, fine-tune được, chạy nhiều seed

Thêm hai biến thể dùng lại các mô hình trên: **kết hợp xác suất TF-IDF + BiLSTM** và **chỉnh độ lệch theo lớp** để tăng recall cho lớp thiểu số. Trọng số và độ lệch đều chọn trên tập dev.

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

## Kết quả trên tập test (lần chạy 2)

| Mô hình | Accuracy | Macro-F1 | F1 CLEAN | F1 OFFENSIVE | F1 HATE |
|---|---|---|---|---|---|
| Kết hợp + chỉnh độ lệch lớp | 0,8590 | **0,6588** | 0,9299 | 0,4483 | 0,5981 |
| Kết hợp TF-IDF + BiLSTM | 0,8534 | 0,6557 | 0,9263 | 0,4381 | 0,6027 |
| TF-IDF + LogReg | 0,8570 | 0,6463 | 0,9289 | 0,4213 | 0,5887 |
| TF-IDF + LinearSVC | 0,8717 | 0,6446 | 0,9380 | 0,4073 | 0,5884 |
| BiLSTM (W2V init, seed tốt nhất theo dev) | 0,8169 | 0,6205 | 0,9026 | 0,3874 | 0,5716 |
| W2V-mean + LogReg | 0,7228 | 0,5379 | 0,8373 | 0,3074 | 0,4689 |

BiLSTM trung bình qua 3 seed (Macro-F1 test): 0,6125 ± 0,0075.

Mô hình kết hợp nhỉnh hơn TF-IDF khoảng 0,01 Macro-F1, nhưng mức chênh này chưa được kiểm định trên Macro-F1. So sánh lần chạy 1 và lần chạy 2, cùng các hạn chế, có trong `report/Bao_cao_lan_chay_2.pdf`.

Siêu tham số, trọng số kết hợp và độ lệch lớp đều chọn trên tập dev; tập test chỉ dùng để báo cáo.
