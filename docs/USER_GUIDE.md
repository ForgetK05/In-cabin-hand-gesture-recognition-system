# Hướng dẫn Sử dụng Hệ thống (`Hand_smart`)

Tài liệu này hướng dẫn từng bước cách khởi chạy hệ thống, huấn luyện và đưa model từ Google Colab vào chạy ngay, sử dụng Web Dashboard, thêm camera ngoài (RTSP/MJPEG) và kết nối thiết bị IoT.

---

## 1. Chuẩn bị môi trường

Hệ thống sử dụng môi trường Conda **`hand_env`** (`D:\anaconda3\envs\hand_env\python.exe`) với Python 3.12, PyTorch CUDA (RTX 3050), Ultralytics, FastAPI và OpenCV.

Nếu cài đặt trên máy mới:
```powershell
pip install -r requirements.txt
```

---

## 2. Cách khởi chạy hệ thống

### Cách A: Chạy bằng Jupyter Notebook `run.ipynb` (Khuyên dùng)
1. Mở file `run.ipynb` tại thư mục gốc dự án trong **VS Code**.
2. Ở góc trên bên phải notebook, chọn Python kernel **`hand_env`**.
3. Chạy lần lượt các cell:
   - **Cell 1**: Tự cấu hình đường dẫn, kiểm tra GPU và đặt thông số:
     - `MOCK_CAMERA = False`: dùng webcam thật (tự động chuyển sang chế độ giả lập nếu máy không có webcam).
     - `MOCK_CAMERA = True`: chạy thẳng bằng camera giả lập để test giao diện.
     - `PORT = 8000`, `OPEN_BROWSER = True`.
   - **Cell 2**: Tự quét thư mục `models/inbox/` và in danh sách model đang có trong Hub.
   - **Cell 3**: Khởi động Web Dashboard chạy nền và tự mở trình duyệt tại `http://127.0.0.1:8000`.
   - **Cell 4**: Chạy khi muốn tắt server an toàn để giải phóng webcam và bộ nhớ GPU.

### Cách B: Chạy bằng dòng lệnh (CLI)
Mở PowerShell tại thư mục `E:\A\In-cabin-hand-gesture-recognition-system`:
```powershell
$env:PYTHONPATH = "src"

# Chạy với webcam mặc định
D:\anaconda3\envs\hand_env\python.exe -m hand_smart.main serve

# Hoặc chạy chế độ camera giả lập
D:\anaconda3\envs\hand_env\python.exe -m hand_smart.main serve --mock-camera
```

---

## 3. Cách đưa Dataset / Model từ Google Colab vào hệ thống

Hệ thống **không train trực tiếp trên máy cá nhân**. Toàn bộ việc huấn luyện thực hiện trên Google Colab, sau đó chỉ đưa file kết quả (`.pt` hoặc `.zip`) vào hệ thống để dùng ngay.

### Bước 1: Huấn luyện bộ 13 lớp Khoang ô tô (In-Cabin) trên Google Colab
1. Tải file `colab/train_incabin_hagridv2.ipynb` lên **Google Colab** (`File -> Upload notebook`).
2. Bật GPU trên Colab: `Runtime -> Change runtime type -> T4 GPU` (Free) hoặc `L4 / A100` (Pro).
3. Ở **Cell 1**, chọn `PROFILE = "free"` (hoặc `"pro"` nếu dùng Colab Pro) rồi chạy lần lượt **Cell 1 → Cell 7**:
   - Notebook tải tập con ~10 GB của HaGRID v2 (`testdummyvt/hagRIDv2_512px_10GB`) thay vì toàn bộ 119.4 GB.
   - Tự lọc đúng **13 lớp chuẩn khoang lái** (`configs/incabin_classes.yaml`): 12 cử chỉ 1 tay rõ ràng + `no_gesture`.
   - Tự chuyển ~25% ảnh train sang giả lập ban đêm / camera hồng ngoại (Night + Grayscale IR).
   - Lưu checkpoint mỗi 5 epoch lên Google Drive (`/content/drive/MyDrive/hand_smart_colab/runs`) và tự nối lại nếu Colab bị ngắt.
   - **(Tùy chọn – Cell 6)**: Nếu bạn có tự quay thêm ảnh khoang xe thật (đặc biệt ảnh tay cầm vô-lăng/cần số gán nhãn `no_gesture`), đặt dataset theo chuẩn YOLO vào `MyDrive/hand_smart_colab/my_cabin_dataset/data.yaml` để fine-tune tiếp 15 epoch.
4. Khi chạy xong **Cell 7**, tải file `/content/drive/MyDrive/hand_smart_colab/incabin_13_bundle.zip` (hoặc `weights/best.pt`) về máy tính.

### Bước 2: Nạp file `.pt` hoặc `.zip` vào hệ thống (chọn 1 trong 3 cách)

- **Cách 1 — Kéo thả trực tiếp trên Web Dashboard (Nhanh nhất)**:
  1. Mở `http://127.0.0.1:8000` → chọn tab **Model Hub (Colab)**.
  2. Kéo thả file `best.pt`, `last.pt` hoặc `incabin_13_bundle.zip` vào vùng tải lên.
  3. Nhập tên tùy chỉnh (ví dụ `incabin_v1`), tick **Kích hoạt ngay**, rồi bấm **Nhập Model**.
  4. Hệ thống tự kiểm tra lớp, metrics, chạy smoke test GPU và kích hoạt ngay không cần khởi động lại.

- **Cách 2 — Chép vào thư mục `models/inbox/`**:
  1. Copy file `.pt` hoặc `.zip` vào `E:\A\In-cabin-hand-gesture-recognition-system\models\inbox\`.
  2. Trong `run.ipynb` chạy lại **Cell 2**, hoặc bấm nút **Quét thư mục models/inbox** trên tab **Model Hub (Colab)**.

- **Cách 3 — Nhập qua CLI**:
  ```powershell
  $env:PYTHONPATH = "src"
  D:\anaconda3\envs\hand_env\python.exe -m hand_smart.main import-model C:\Users\kiend\Downloads\incabin_13_bundle.zip --name incabin_v1
  ```

---

## 4. Sử dụng Web Dashboard & Bảng cử chỉ Khoang ô tô

### Các thao tác chính trên 5 Tab
1. **Tab `Điều khiển & Camera`**:
   - Xem video trực tiếp, tốc độ FPS và thanh tiến trình **giữ cử chỉ 0.8 giây**.
   - Bấm **Tạm dừng**, **Lật gương**, **Khung/Khớp**, **Chụp ảnh** (lưu vào thư mục `snapshots/`).
   - Bấm **Giả lập gọi đến** để thử nghiệm nhận/từ chối cuộc gọi, hoặc thử trực tiếp các nút trên 4 thẻ thiết bị (**Điều hòa**, **Đèn phòng**, **Cuộc gọi**, **Nhạc & Media**) và 3 kịch bản nhanh.
2. **Tab `Model Hub (Colab)`**:
   - Nhập model mới, chuyển đổi giữa **Pipeline A (`YOLO11 Detect`)** và **Pipeline B (`YOLO11-Pose + HaGRID MLP` hiển thị 21 khớp xương)**.
   - Nếu model mới nhận chưa tốt như ý, bấm **Quay lại model trước (Rollback)** để khôi phục tức thì.
   - Tinh chỉnh ngưỡng tin cậy `conf` và thời gian giữ lệnh `hold_duration`.
3. **Tab `Luật & Cử chỉ`**:
   - Bấm nút **Áp dụng bộ Khoang ô tô (12 cử chỉ 1 tay)** để chuyển sang bộ luật chuẩn cho người lái (loại bỏ cử chỉ 2 tay).
   - Hoặc thêm/sửa từng dòng ánh xạ cử chỉ và bấm **Lưu cấu hình**.
4. **Tab `Camera & IoT`** & **Tab `Nhật ký`**:
   - Thêm/chuyển đổi camera ngoài và theo dõi lịch sử mọi lệnh đã thực thi cùng phản hồi từ adapter IoT.

### Bảng cử chỉ chuẩn Khoang ô tô (12 cử chỉ 1 tay + `no_gesture`)

| Cử chỉ | Mã lệnh | Chức năng trên xe |
| :--- | :--- | :--- |
| `like` | `AC_ON` | Bật điều hòa cabin |
| `dislike` | `AC_OFF` | Tắt điều hòa cabin |
| `two_up` | `AC_TEMP_UP` | Tăng nhiệt độ điều hòa (+1°C) |
| `two_up_inverted` | `AC_TEMP_DOWN` | Giảm nhiệt độ điều hòa (-1°C) |
| `palm` | `LIGHT_ON` | Bật đèn trần cabin |
| `fist` | `LIGHT_OFF` | Tắt đèn trần cabin |
| `point` | `LIGHT_BRIGHTNESS_UP` | Tăng độ sáng đèn (+15%) |
| `little_finger` | `LIGHT_BRIGHTNESS_DOWN` | Giảm độ sáng đèn (-15%) |
| `call` | `CALL_ACCEPT` | Nghe cuộc gọi rảnh tay |
| `mute` | `CALL_REJECT` | Từ chối / Kết thúc cuộc gọi |
| `rock` | `MEDIA_TOGGLE` | Phát / Tạm dừng nhạc Infotainment |
| `ok` | `SYSTEM_TOGGLE_LOCK` | Khóa / Mở khóa nhận lệnh (tránh bấm nhầm khi lái) |
| `no_gesture` | `NO_ACTION` | Tay đặt trên vô-lăng, cần số hoặc nghỉ |

> **Lưu ý chống lặp lệnh**: Giữ ổn định cử chỉ **0.8 giây** để kích hoạt 1 lệnh, sau đó thả tay hoặc chuyển sang tư thế khác ít nhất **0.35 giây** mới kích hoạt lệnh tiếp theo.

---

## 5. Kết nối Camera ngoài (Camera nhà, ESP32-CAM, Điện thoại, Video)

Mở tab **Camera & IoT** → mục **Thêm Camera mới**:

| Loại nguồn | Chọn `source_type` | Ví dụ giá trị `source` |
| :--- | :--- | :--- |
| **Camera nhà (Imou, Ezviz, Hikvision, Tapo)** | `rtsp` | `rtsp://admin:matkhau@192.168.1.20:554/cam/realmonitor?channel=1&subtype=1` *(nên dùng sub-stream `subtype=1` để mượt và nhẹ)* |
| **ESP32-CAM / App IP Webcam điện thoại** | `mjpeg` | `http://192.168.1.35:8080/video` hoặc `http://192.168.1.36:81/stream` |
| **Webcam USB gắn ngoài** | `webcam` | `1` (hoặc `0` cho webcam mặc định) |
| **Video quay sẵn (.mp4)** | `video_file` | `E:\Videos\cabin_test.mp4` |

Sau khi bấm **Thêm Camera**, bấm nút **Chọn** ở camera mới để chuyển luồng AI sang camera đó ngay lập tức.

> **Mẹo bảo mật**: Nếu muốn lưu mật khẩu RTSP hoặc token IoT vào file cấu hình mà không lộ ra ngoài, tạo file `configs/.env` từ mẫu `configs/.env.example` và dùng cú pháp `${TEN_BIEN}` trong file YAML.

---

## 6. Kích hoạt kết nối IoT thật (Khi chuyển từ Giả lập sang Thiết bị thật)

Hiện tại hệ thống bật sẵn **`SimulatedAdapter`** để chạy mô phỏng an toàn. Khi bạn có phần cứng thật:

1. Sao chép `configs/.env.example` thành `configs/.env` và điền `HA_URL`, `HA_TOKEN` hoặc `MQTT_BROKER`.
2. Mở `configs/default.yaml` và bật `enabled: true` cho adapter bạn muốn dùng:
   - **Home Assistant** (khuyên dùng cho đèn/điều hòa Tuya, Xiaomi, Zigbee, Broadlink IR): khai báo `service_map` ánh xạ từng mã lệnh (ví dụ `LIGHT_ON`) tới `domain`, `service`, `data.entity_id`.
   - **MQTT** (ESPHome / Tasmota / ESP32 tự lập trình): cài thêm `pip install paho-mqtt` vào `hand_env`, hệ thống sẽ gửi JSON tới topic `hand_smart/<action>`.
   - **HTTP Webhook**: cấu hình URL cho từng lệnh nếu thiết bị nhận REST API trực tiếp.
3. Khởi động lại server ở **Cell 3** của `run.ipynb`.

---

## 7. Xử lý sự cố thường gặp

| Tình huống | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| **Cảnh báo `No webcam detected - Demo mode`** | Máy không có webcam hoặc webcam đang bị phần mềm khác (Zoom, Teams, notebook cũ) chiếm quyền. Hãy đóng phần mềm kia hoặc chạy Cell 4 của `run.ipynb` cũ rồi chạy lại. |
| **Cảnh báo lệch phiên bản Ultralytics khi nhập `.pt`** | Model được train trên Colab bằng bản Ultralytics mới hơn/khác bản trên máy. Nếu cột trạng thái vẫn báo **Sẵn sàng** (`smoke_test_ok: true`) thì vẫn dùng bình thường; nếu lỗi nạp, chạy `pip install --upgrade ultralytics` trong `hand_env`. |
| **Model mới thiếu một số cử chỉ trong luật** | Model 19 lớp (`hagrid_gesture_mlp`) hoặc model tự train có tập lớp khác bộ 34 lớp. Vào tab **Luật & Cử chỉ**, bấm **Áp dụng bộ Khoang ô tô** hoặc chọn lại cử chỉ phù hợp trên dropdown rồi bấm **Lưu cấu hình**. |
| **Báo lỗi cổng `8000` đang được sử dụng** | Đã có một phiên server khác đang chạy ngầm. Chạy Cell 4 trong `run.ipynb` để tắt, hoặc đổi `PORT = 8001` ở Cell 1. |
