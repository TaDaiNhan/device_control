# Hệ thống Điều khiển & Giám sát Thiết bị IoT (PyQt5)

- **Sinh viên thực hiện:** Tạ Đại Nhân - MSSV: 24119163
- **Môn học:** Cơ sở và Ứng dụng IoT (`ITFA336064`) — Trường Đại học Công nghệ Kỹ thuật TP.HCM (HCM-UTE)

## Chức năng chính

- Điều khiển **ON / OFF** cho 4 thiết bị: Đèn, Quạt, Máy lạnh, Máy bơm (ưu tiên thao tác tay của người dùng).
- Lấy dữ liệu thời tiết thực tế tại TP.HCM (12 giờ gần nhất) từ **Open-Meteo API** chạy nền (`QThread`), kèm dữ liệu mẫu dự phòng khi mất mạng.
- Đồng bộ trạng thái 4 thiết bị (`/devices.json`) và thông số cảm biến (`/sensors.json`) lên **Firebase Realtime Database** chạy ngầm.
- Tự động điều khiển ON/OFF bằng mô hình **ML (`RandomForestClassifier`)**.
- Dự báo giá trị môi trường **3 giờ tiếp theo (`+1h → +3h`)** bằng mạng **LSTM** (cài đặt bằng `numpy`).
- Hiển thị **3 biểu đồ `matplotlib`** trực quan (Nhiệt độ, Độ ẩm, Ánh sáng) kèm đường dự báo nét đứt LSTM.

## Cấu trúc thư mục

| File / Thư mục | Mô tả |
|---|---|
| `main.py` | File chạy chính, kết nối giao diện, API, ML, LSTM, Firebase và vẽ 3 biểu đồ |
| `api_data.py` | Lấy dữ liệu từ Open-Meteo API, dữ liệu mẫu dự phòng, `QThread` và gửi dữ liệu lên Firebase |
| `ai_models.py` | Mô hình ML (`BoDieuKhienML`) và mạng LSTM (`DuBaoLSTM`) |
| `device_control.ui` | File thiết kế giao diện trên Qt Designer (bố cục 3 cột, font trong Property Editor, màu trong StyleSheet) |
| `device_control.py` | File Python sinh ra từ `pyuic5 device_control.ui -o device_control.py` |
| `image.qrc` / `image_rc.py` | Tài nguyên icon 4 thiết bị ON/OFF và logo HCM-UTE (biên dịch bằng `pyrcc5`) |
| `image/` | 8 icon trạng thái thiết bị (PNG) và `logo_ute.png` |
| `models/` | Trọng số mô hình đã huấn luyện sẵn (`ml_4devices.pkl`, `lstm_weights.npz`) |
| `requirements.txt` | Danh sách thư viện Python cần cài đặt |

## Cách chạy

```powershell
pip install -r requirements.txt
python main.py
```

## Chỉnh sửa giao diện bằng Qt Designer

1. Mở `device_control.ui` trong Qt Designer, chỉnh sửa rồi lưu (`Ctrl + S`).
2. Biên dịch lại file giao diện và chạy:
   ```powershell
   pyrcc5 image.qrc -o image_rc.py
   pyuic5 device_control.ui -o device_control.py
   python main.py
   ```
