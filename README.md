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

## Kết quả trên tập test (lần chạy 1)

| Mô hình | Accuracy | Macro-F1 | F1 CLEAN | F1 OFFENSIVE | F1 HATE |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 0,8566 | **0,6458** | 0,9289 | 0,4189 | 0,5896 |
| TF-IDF + LinearSVC | 0,8717 | 0,6446 | 0,9380 | 0,4073 | 0,5884 |
| BiLSTM (W2V init) | 0,8141 | 0,6112 | 0,9035 | 0,3843 | 0,5458 |
| W2V-mean + LogReg | 0,7207 | 0,5353 | 0,8359 | 0,3140 | 0,4559 |

BiLSTM bị overfit ngay từ epoch đầu (xem `results/figures/loss_f1_bilstm.png`). Phân tích chi tiết và đề xuất điều chỉnh: `report/Bao_cao_lan_chay_1.pdf`.

Siêu tham số và việc chọn mô hình tốt nhất đều dựa trên tập dev; tập test chỉ dùng để báo cáo.
