# Hand_smart — Hệ thống Nhận diện Cử chỉ Tay & Điều khiển Thông minh

Hệ thống được thiết kế theo hướng **tách biệt hoàn toàn việc huấn luyện (Google Colab)** khỏi **hệ thống vận hành cục bộ (Model Hub + Web Dashboard + Camera & IoT)**.

---

## 1. Kiến trúc nổi bật

- **Colab Model Hub (`src/hand_smart/models_hub/`)**:
  - Chỉ cần tải về `best.pt`, `last.pt` hoặc nén cả thư mục `runs/.../trainX` thành `.zip` rồi kéo thả lên Web Dashboard (hoặc chép vào `models/inbox/`).
  - Tự đọc siêu dữ liệu (`task`, `names`, `kpt_shape`, `imgsz`, `mAP`, `ultralytics_version`), phân loại vai trò (`gesture_detector`, `hand_pose`, `custom_mlp`, `hand_detector`, `gesture_classifier`) và chạy smoke test trên GPU/CPU.
  - Hỗ trợ chuyển đổi nóng giữa **Pipeline A (YOLO11/12 & RT-DETR Detect trực tiếp)** và **Pipeline B (YOLO11-Pose 21 khớp + HaGRID MLP)** kèm nút **Rollback**.
- **Đa nguồn Camera (`src/hand_smart/cameras/`)**:
  - Hỗ trợ Webcam laptop/USB, Camera nhà (RTSP/ONVIF), ESP32-CAM / điện thoại (MJPEG), file video `.mp4`, và chế độ giả lập `--mock-camera`.
- **Bộ lọc & Luật mở rộng (`src/hand_smart/gestures/` & `rules/`)**:
  - Lọc đa số 5 khung hình, giữ cử chỉ `0.8s`, khóa chống lặp `0.35s`.
  - Hỗ trợ cử chỉ hệ thống (`timeout` khóa/mở khóa, `ok` xác nhận lệnh nhạy cảm `xsign`, `stop` hủy), chọn nhanh thiết bị theo Slot (`one`–`four`), và kịch bản (`hand_heart` Thư giãn, `holy` Đi ngủ).
- **Device Adapters (`src/hand_smart/devices/`)**:
  - Mặc định chạy `SimulatedAdapter` (Điều hòa, Đèn, Cuộc gọi, Media) và sẵn cổng mở rộng bất đồng bộ cho **Home Assistant**, **MQTT**, **HTTP Webhook**.

### Luồng hoạt động tổng quan

```mermaid
flowchart LR
    classDef colab fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764;
    classDef hub fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef ai fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef control fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#831843;
    classDef device fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    C1["1. Google Colab<br/>Train RT-DETR / YOLO<br/>Xuất best.pt / .zip"]:::colab
    C2["2. Model Hub<br/>Kiểm chứng & Smoke Test<br/>Hot-Swap + Rollback"]:::hub
    C3["3. Vision AI<br/>Pipeline A (Detect)<br/>Pipeline B (Pose+MLP)"]:::ai
    C4["4. Stabilizer & Rules<br/>Vote 5f + Hold 0.8s<br/>Lock / Slot / Confirm"]:::control
    C5["5. Devices & Web UI<br/>AC / Đèn / Gọi / Media<br/>IoT Async + Dashboard"]:::device

    C1 --> C2 --> C3 --> C4 --> C5
```

- **1. Google Colab**: Huấn luyện mô hình 13 lớp In-Cabin (`RT-DETR` hoặc `YOLO11/12`) với tăng cường ngày/đêm IR rồi xuất `.zip` lên Google Drive.
- **2. Model Hub**: Nạp file `.pt`/`.zip`, chặn Zip Slip, tự phân loại kiến trúc (`YOLO`/`RT-DETR`/`MLP`), chạy smoke test GPU và hỗ trợ chuyển đổi nóng kèm Rollback.
- **3. Vision AI**: Nhận diện bàn tay từ Webcam/RTSP/MJPEG/Video theo 1 trong 2 pipeline (`Detect` trực tiếp hoặc `Pose 21 khớp + MLP 89 đặc trưng`).
- **4. Stabilizer & Rules**: Bỏ phiếu 5 khung hình, giữ ổn định `0.8s`, khóa chống lặp `0.35s` và kiểm tra Khóa an toàn / Slot / Xác nhận 2 bước.
- **5. Devices & Web UI**: Thực thi lệnh tức thì trên giả lập hoặc qua Home Assistant / MQTT / Webhook bất đồng bộ, đồng thời phát video MJPEG & WebSocket `15 Hz` lên Web Dashboard.

---

## 2. Cài đặt & Khởi chạy

### Cách 1 (Khuyên dùng): Chạy trực tiếp bằng Notebook `run.ipynb`
1. Mở [run.ipynb](run.ipynb) trong VS Code / Jupyter và chọn kernel **`hand_env`**.
2. Chạy lần lượt các cell:
   - **Cell 1**: Kiểm tra GPU & thiết lập cấu hình (`MOCK_CAMERA = False` hoặc `True`).
   - **Cell 2**: Quét `models/inbox` và xem danh sách model đã nhập.
   - **Cell 3**: Bật Web Dashboard chạy nền và tự mở trình duyệt tại `http://127.0.0.1:8000`.
   - **Cell 4**: Tắt server và giải phóng camera/VRAM khi dùng xong.

### Cách 2: Chạy bằng CLI

```powershell
$env:PYTHONPATH = "src"
D:\anaconda3\envs\hand_env\python.exe -m hand_smart.main serve --mock-camera
```

Các lệnh CLI quản lý Model Hub:

```powershell
# Nhập trực tiếp 1 file .pt hoặc .zip từ Colab
$env:PYTHONPATH = "src"
D:\anaconda3\envs\hand_env\python.exe -m hand_smart.main import-model path\to\best.pt --name gesture_v2

# Quét thư mục models/inbox và tự nhập toàn bộ model mới
D:\anaconda3\envs\hand_env\python.exe -m hand_smart.main scan-models
```

---

## 3. Huấn luyện trên Google Colab cho khoang ô tô (In-Cabin 13 lớp)

Hệ thống đã có sẵn 2 notebook Colab và bộ chuẩn 13 lớp tại [configs/incabin_classes.yaml](configs/incabin_classes.yaml):
- **[colab/train_incabin_pro_background.ipynb](colab/train_incabin_pro_background.ipynb) (Khuyên dùng cho Colab Pro A100/L4)**:
  - Hỗ trợ **Background Execution** (bấm chạy Cell 1 & Cell 2 xong có thể **tắt tab Colab trên máy**, tự đồng bộ checkpoint lên Drive sau mỗi epoch, tự đánh giá **Ban ngày RGB vs Ban đêm IR/Low-light**, tự đóng gói `.zip` về Drive và tự giải phóng GPU khi xong).
  - Hỗ trợ chọn **`rtdetr-l` / `rtdetr-x` (RT-DETR)** hoặc **`yolo12m` / `yolo11m`**, tải trực tiếp 13 lớp bản HaGRIDv2 512px gốc (`hukenovs/hagrid`) và tự gộp thêm dữ liệu cabin/IR trên Drive nếu có.
- **[colab/train_incabin_hagridv2.ipynb](colab/train_incabin_hagridv2.ipynb) (Bản gọn cho Colab Free T4 & Pro)**:
  - Tải tập con ~10 GB của HaGRID v2 (`testdummyvt/hagRIDv2_512px_10GB`) thay vì 119.4 GB.
  - Lọc đúng **12 cử chỉ 1 tay an toàn cho người lái + `no_gesture`** (bỏ cử chỉ 2 tay & lớp dễ trùng).
  - Mô phỏng 25% ảnh ban đêm / hồng ngoại (Night + Grayscale IR) và tự động lưu/resume checkpoint trên Google Drive.
- Sau khi train xong, kéo thả `incabin_13_bundle.zip` (hoặc `incabin_13_<model>_bundle.zip` / `best.pt`) vào tab **Model Hub (Colab)**, rồi bấm **Áp dụng bộ Khoang ô tô (12 cử chỉ 1 tay)** ở tab **Luật & Cử chỉ**.

Nếu dùng notebook Colab tự tạo khác, dán cell dưới đây vào cuối notebook để nén kết quả (`best.pt`, `args.yaml`, `results.csv`, biểu đồ) lên Google Drive rồi kéo thả vào **Model Hub**:

```python
import shutil
from pathlib import Path

RUN_DIR = Path("runs/detect/train")  # Đổi thành thư mục run của bạn trên Colab
OUT_ZIP = Path("/content/drive/MyDrive/hand_smart_model_bundle")

bundle_dir = Path("/content/_bundle_tmp")
if bundle_dir.exists():
    shutil.rmtree(bundle_dir)
(bundle_dir / "weights").mkdir(parents=True)

for fname in ["best.pt", "last.pt"]:
    src = RUN_DIR / "weights" / fname
    if src.exists():
        shutil.copy2(src, bundle_dir / "weights" / fname)

for art in ["args.yaml", "results.csv", "results.png", "confusion_matrix.png"]:
    src = RUN_DIR / art
    if src.exists():
        shutil.copy2(src, bundle_dir / art)

zip_path = shutil.make_archive(str(OUT_ZIP), "zip", bundle_dir)
print("Đã xuất gói model sẵn sàng kéo thả vào Hand_smart:", zip_path)
```

---

## 4. Kiểm thử tự động

```powershell
D:\anaconda3\envs\hand_env\python.exe -m pytest tests/ -v
```

---

## 5. Tài liệu chi tiết

- [Kiến trúc & Cơ chế hoạt động hệ thống](docs/SYSTEM_ARCHITECTURE.md) — giải thích chuyên sâu luồng xử lý, Model Hub, 2 Pipeline AI, bộ lọc cử chỉ, API/WebSocket và hướng dẫn mở rộng mã nguồn.
- [Hướng dẫn sử dụng từ A đến Z](docs/USER_GUIDE.md) — hướng dẫn chạy `run.ipynb`, đưa model từ Google Colab vào hệ thống, dùng Web Dashboard, kết nối camera RTSP/MJPEG và tích hợp IoT thật.
