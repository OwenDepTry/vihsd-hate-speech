# Dữ liệu

Dự án dùng bộ dữ liệu **ViHSD** (Vietnamese Hate Speech Detection). File dữ liệu không được đưa lên repo. Khi chạy, notebook tự tải từ Hugging Face (`sonlam1102/vihsd`, bản do nhóm tác giả đăng). Bộ dữ liệu có khóa, nên bạn cần đăng nhập Hugging Face và đồng ý điều khoản sử dụng trên trang dataset trước.

Nếu muốn dùng file có sẵn trên máy thay vì tải tự động:

Đặt 3 file vào đây (hoặc upload vào `/content` khi chạy trên Colab):

```
data/
├── train.csv
├── dev.csv
└── test.csv
```

Mỗi file cần 2 cột:

| Cột | Ý nghĩa |
|---|---|
| `free_text` | Nội dung bình luận |
| `label_id` | 0 = CLEAN, 1 = OFFENSIVE, 2 = HATE |

Nếu tên cột khác, sửa `TEXT_COL` / `LABEL_COL` ở cell cấu hình trong notebook.
