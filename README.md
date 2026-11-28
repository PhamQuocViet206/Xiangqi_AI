# Cờ Tướng

Game cờ tướng chạy trên Tkinter, dùng Minimax hoặc MCTS để chơi với AI.

## Chạy

Từ thư mục dự án, có thể chạy một trong hai cách:

```powershell
python main.py
```

hoặc:

```powershell
python -m xiangqi
```

Giao diện có ba chế độ: Hai người, Người vs AI và AI vs AI. Trong chế độ chơi
với AI, có thể chọn bên AI và cấu hình Minimax hoặc MCTS; chế độ AI vs AI còn
hỗ trợ chạy loạt ván, xem tỉ số và thời gian suy nghĩ trung bình.

Chọn quân rồi chọn giao điểm được đánh dấu để đi. Bàn cờ làm nổi bật nước đi
trước, nước hợp lệ và trạng thái chiếu; danh sách lịch sử ghi lại các nước đã
đi. Có thể hoàn tác, lật bàn cờ hoặc bắt đầu ván mới. Ván hòa được xử lý theo
giới hạn 120 nửa nước.

Luật đi quân, đánh giá thế cờ, sinh nước hợp lệ và mô phỏng đều được triển khai
riêng cho cờ tướng.
