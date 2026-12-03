# Dữ liệu

Dự án dùng bộ dữ liệu **ViHSD** (Vietnamese Hate Speech Detection). File dữ liệu không được đưa lên repo; hãy tải từ nguồn chính thức của nhóm tác giả và tuân theo giấy phép sử dụng của họ.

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
