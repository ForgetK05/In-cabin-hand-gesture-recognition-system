# Tài liệu Chuyên sâu: Kiến trúc & Cơ chế Hoạt động Hệ thống (`Hand_smart`)

Tài liệu này mô tả chi tiết kiến trúc phần mềm, luồng xử lý dữ liệu thời gian thực, các thuật toán AI/lọc nhiễu, cơ chế tiếp nhận model từ Google Colab, và giao thức mở rộng Camera & IoT trong `E:\A\In-cabin-hand-gesture-recognition-system`.

---

## 1. Triết lý thiết kế & Kiến trúc tổng thể

Hệ thống được tách biệt thành **2 vòng đời độc lập**:

1. **Huấn luyện ngoài hệ thống (Google Colab)**: Chỉ tạo ra trọng số `.pt` hoặc gói `.zip` (`colab/train_incabin_hagridv2.ipynb` cho bản gọn 10GB hoặc `colab/train_incabin_pro_background.ipynb` cho Colab Pro chạy ngầm khi tắt tab, hỗ trợ RT-DETR & YOLO11/12).
2. **Vận hành cục bộ (`src/hand_smart/`)**: Tiếp nhận file kết quả sau huấn luyện qua **Model Hub**, kiểm tra tính tương thích trên GPU/CPU và chạy điều khiển thời gian thực qua Web Dashboard.

```mermaid
flowchart LR
    COLAB["Google Colab<br/>(best.pt / last.pt / bundle.zip)"] --> HUB["Model Hub<br/>(inspector / importer / registry)"]
    subgraph CAM["Nguồn Camera (cameras/)"]
        WC["WebcamSource"]
        RTSP["RtspCameraSource"]
        MJ["MjpegCameraSource"]
        VF["VideoFileSource"]
        MC["MockCameraSource"]
    end
    CAM --> ORCH["SystemOrchestrator<br/>(Vision Thread + Hot-Swap)"]
    HUB --> ORCH
    subgraph VIS["AI Plugin Layer (vision/)"]
        ORCH --> PA["Pipeline A: YoloDetectRecognizer<br/>(YOLO11/12 & RT-DETR Detect FP16)"]
        ORCH --> PB["Pipeline B: PoseMlpRecognizer<br/>(21 Keypoints + 89-feat MLP)"]
    end
    PA --> STAB["GestureStabilizer<br/>(Vote + Hold 0.8s + Release 0.35s)"]
    PB --> STAB
    STAB --> RULE["RuleEngine<br/>(Lock / Confirm / Slot / Preset)"]
    RULE --> DEV["DeviceRegistry<br/>(AC / Light / Call / Media / Scenes)"]
    DEV --> DISP["AdapterDispatcher<br/>(ThreadPoolExecutor Async)"]
    DISP --> SIM["SimulatedAdapter"]
    DISP --> HA["HomeAssistantAdapter"]
    DISP --> MQTT["MqttAdapter"]
    DISP --> HTTP["HttpWebhookAdapter"]
    ORCH -- "MJPEG Stream" --> WEB["FastAPI + WebSocket<br/>(web/routes.py)"]
    DEV -- "WS 15Hz State" --> WEB
```

---

## 2. Luồng xử lý 1 khung hình (End-to-End Frame Lifecycle)

Mỗi chu kỳ trong luồng nền `vision-loop` (`SystemOrchestrator._vision_loop` tại `src/hand_smart/runtime/orchestrator.py`) thực hiện tuần tự các bước sau:

```mermaid
sequenceDiagram
    participant Cam as CameraManager
    participant Loop as VisionLoop Thread
    participant AI as Active Recognizer
    participant Rule as RuleEngine
    participant Stab as GestureStabilizer
    participant Dev as DeviceRegistry
    participant Pool as AdapterDispatcher
    participant UI as Web Browser (WS / MJPEG)

    Cam->>Loop: read_frame() -> frame BGR
    Loop->>Loop: cv2.flip(frame, 1) nếu mirror=True
    Loop->>AI: predict(frame) [dưới _vision_lock]
    AI-->>Loop: list[HandDetection]
    Loop->>Rule: select_primary_detection() & resolve_action()
    Rule-->>Loop: candidate_action
    Loop->>Stab: update(candidate_action, now)
    alt Giữ đủ hold_duration (0.8s)
        Stab-->>Loop: triggered_action != None
        Loop->>Rule: evaluate_trigger(triggered_action, now)
        Rule-->>Loop: execute_actions[] (sau khi qua Lock/Slot/Confirm)
        Loop->>Dev: execute_action() -> ExecutionOutcome
        Dev-->>Pool: dispatch_async(ActionEvent)
        Pool-->>Dev: attach_adapter_results()
    end
    Loop->>Loop: draw_detections_overlay() + encode JPEG (nếu có client xem)
    UI<<-->>Loop: WS /ws/state (15 Hz) & GET /api/video/feed (MJPEG)
```

---

## 3. Chi tiết từng phân lớp (`src/hand_smart/`)

### 3.1. Lớp Cấu hình (`src/hand_smart/config/`)

- **`schema.py`**: Định nghĩa toàn bộ cấu trúc dữ liệu bằng **Pydantic v2**: `AppConfig` (`VisionConfig`, `ControlConfig`, `WebConfig`, `AdaptersConfig`), `CamerasConfig`, `DevicesConfig`, `RulesConfig` (hỗ trợ cả `pipelines` và `presets`).
- **`loader.py`**:
  - Đọc biến môi trường từ `.env` và `configs/.env` bằng bộ phân tích nội bộ (`parse_env_file`), sau đó mở rộng các placeholder `${VAR}` trong YAML (`expand_env_placeholders`).
  - Gộp sâu `configs/default.yaml` với `configs/user_overrides.yaml` (`deep_merge`). Mọi thay đổi từ Web UI (đổi pipeline, ngưỡng `conf`, thời gian giữ `hold_duration`, bảng ánh xạ cử chỉ) chỉ ghi vào `configs/user_overrides.yaml`, giữ nguyên file gốc để chức năng khôi phục mặc định luôn an toàn.

### 3.2. Model Hub (`src/hand_smart/models_hub/`)

Chịu trách nhiệm tiếp nhận và kiểm chứng model mà không cần chạy bất kỳ mã huấn luyện nào.

- **`inspector.py` (`inspect_checkpoint` & `smoke_test_model`)**:

  - Nạp file `.pt` trên CPU (`torch.load(..., map_location="cpu", weights_only=False)`).
  - Tự phân biệt 2 định dạng checkpoint:
    1. **Ultralytics YOLO / RT-DETR**: trích xuất `task` (`detect`, `pose`, `classify`), kiến trúc `architecture` (`yolo` hoặc `rtdetr`), danh sách tên lớp (`names` từ `model` hoặc `ema`), `kpt_shape`, `imgsz` từ `train_args`, `train_metrics` (`mAP50`, `mAP50-95`, `precision`, `recall`), ngày train (`date`) và phiên bản `ultralytics`. Tự gắn cảnh báo nếu phiên bản khi train lệch với máy cục bộ hoặc file gốc tên `last.pt`.
    2. **HaGRID GestureMLP**: nhận diện qua cặp khóa `model_state_dict` + `idx_to_class`, trích xuất `in_features`, `num_classes` và `best_test_acc`.
  - Phân loại thành 5 vai trò (`ModelRole`):
    - `gesture_detector`: `detect` và `num_classes > 1`
    - `hand_detector`: `detect` và `num_classes <= 1`
    - `hand_pose`: `pose` hoặc có `kpt_shape` (`[21, 3]`)
    - `gesture_classifier`: `classify`
    - `custom_mlp`: checkpoint `GestureMLP`
  - Chạy `smoke_test_model`: đưa 1 ảnh giả `480x640x3` (hoặc vector `1 x in_features` cho MLP) qua model trên GPU/CPU để bảo đảm weight hoạt động thực tế.
- **`importer.py` (`import_model_file` & `scan_inbox`)**:

  - Hỗ trợ file `.pt` đơn lẻ hoặc file `.zip` đóng gói thư mục run từ Colab.
  - Khi giải nén `.zip`, `_safe_extract_zip` kiểm tra đường dẫn đích từng entry so với thư mục tạm giải nén để chặn lỗ hổng **Zip Slip** (`../../`).
  - Tự ưu tiên chọn trọng số theo thứ tự: `weights/best.pt` → `best.pt` → `weights/last.pt` → `last.pt` → file `.pt` đầu tiên; đồng thời thu thập `args.yaml`, `results.csv`, `results.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png` nếu có.
  - Tạo thư mục `models/<model_id>/` chứa `model.pt`, `manifest.yaml` và các artifact kèm theo.
- **`registry.py` (`ModelRegistry`)**:

  - Liệt kê, truy vấn, xóa model (chặn xóa model đang chạy), kiểm tra danh sách cử chỉ bị thiếu so với bảng luật hiện hành (`missing_gestures`), và lưu điểm **Rollback** (`save_rollback_point` / `pop_rollback_point`) khi chuyển đổi nóng.

### 3.3. Lớp Camera Đa Nguồn (`src/hand_smart/cameras/`)

- **`BaseCameraSource`**: chuẩn hóa `open()`, `read() -> (bool, frame)`, `close()`, `get_status()`.
- **`WebcamSource`**: dùng `cv2.CAP_DSHOW` trên Windows kết hợp codec `MJPG` và `CAP_PROP_BUFFERSIZE = 1` để giảm độ trễ.
- **`RtspCameraSource` & `MjpegCameraSource`** (`rtsp.py`, `mjpeg.py`): chạy luồng đọc nền riêng (`_reader_loop`) luôn ghi đè khung hình mới nhất vào `_latest_frame` để loại bỏ hiện tượng trễ dồn buffer của RTSP/HTTP; khi mất kết nối tự thử lại theo backoff từ `0.5s` đến `8.0s`.
- **`VideoFileSource`**: phát lặp lại file video `.mp4` đúng theo FPS mục tiêu để test offline.
- **`MockCameraSource`**: sinh ảnh `640x480` có thanh quét chuyển động và timestamp; `CameraManager` tự fallback sang nguồn này nếu `fallback_to_mock: true` và không mở được webcam thật.

### 3.4. Lớp Nhận diện AI (`src/hand_smart/vision/`)

Tất cả engine đều cài đặt `BaseGestureRecognizer` (`load()`, `predict(frame_bgr) -> list[HandDetection]`, `unload()`, `supported_gestures`, `model_ids`).

- **Pipeline A — `YoloDetectRecognizer` (`yolo_detect.py`)**:
  - Nạp model `gesture_detector` (YOLO11/YOLO12 hoặc RT-DETR qua `load_ultralytics_model`), hỗ trợ bộ 34 lớp hoặc bộ In-Cabin 13 lớp, chạy `half=True` (FP16) khi phát hiện CUDA GPU.
- **Pipeline B — `PoseMlpRecognizer` (`pose_mlp.py` + `features.py`)**:
  - Bước 1: Dùng model `hand_pose` (ví dụ `yolo11_hand_pose`) bắt bounding box và 21 điểm khớp bàn tay.
  - Bước 2 (`resolve_keypoints`): kiểm tra chi phí giải phẫu (`skeleton_anatomical_cost`) so với hoán vị ngược `BUGGY_FLIP_PERM` để tự sửa lỗi tráo nhãn đốt ngón tay khi lật gương của Ultralytics, đồng thời giới hạn các đốt ngón tay bị khuất/nhảy vọt.
  - Bước 3 (`extract_features_single`): trích xuất **vector 89 đặc trưng** bất biến vị trí & tỷ lệ (42 tọa độ chuẩn hóa theo cổ tay & kích thước lòng bàn tay + 15 góc khớp + 15 khoảng cách xuyên tâm + 10 khoảng cách từng cặp đầu ngón + 5 tỉ lệ độ thẳng ngón + 2 vector hướng trục `0 -> 9`).
  - Bước 4: Chuẩn hóa Z-score bằng `feat_mean`, `feat_std` lưu trong checkpoint và đưa qua mạng `GestureMLP` (`Linear -> BatchNorm1d -> SiLU -> Dropout` 3 tầng) để lấy xác suất softmax.
- **`overlay.py`**: Vẽ bounding box phân màu (xanh lá = cử chỉ đã gán lệnh, xanh lơ = cử chỉ chưa gán, xám = `no_gesture`), nhãn lệnh và khung xương 21 điểm nếu `keypoints` khác `None`.

### 3.5. Bộ ổn định & Máy luật (`src/hand_smart/gestures/` & `src/hand_smart/rules/`)

- **`GestureStabilizer` (`stabilizer.py`)**:
  1. **Lọc nhiễu khung hình**: `deque(maxlen=vote_window)` (mặc định 5) yêu cầu đa số tối thiểu `(N + 1) // 2` phiếu mới chuyển trạng thái ứng viên.
  2. **Giữ xác nhận (`hold_duration = 0.80s`)**: tiến trình tăng từ `0.0 -> 1.0`; chỉ phát `triggered_action` **đúng 1 lần** khi vượt `0.80s`.
  3. **Khóa chống lặp (`locked_action`)**: giữ nguyên tay không kích hoạt lại lệnh; chỉ mở khóa sau khi tay thả hoặc về `NO_ACTION` liên tục `release_duration = 0.35s`.
- **`RuleEngine` (`rules/engine.py`)**:
  - Chọn bàn tay chính theo thứ tự ưu tiên: cử chỉ đã gán lệnh (`priority=2`) > cử chỉ khác (`priority=1`) > `no_gesture` (`priority=0`).
  - Hỗ trợ **Khóa an toàn** (`SYSTEM_TOGGLE_LOCK`, cho phép đi xuyên khóa `bypasses_lock=True`), **Xác nhận 2 bước** cho lệnh nhạy cảm (`SCENE_ALL_OFF` chờ `SYSTEM_CONFIRM` trong `6.0s` hoặc hủy bằng `SYSTEM_CANCEL`), và **Chọn thiết bị theo Slot 1–4** (`SELECT_SLOT_1..4` hiệu lực `10.0s`, tự điều hướng `like`/`dislike`/`two_up`/`two_up_inverted` vào thiết bị đang chọn).
  - Hỗ trợ nạp nhanh các bộ **Preset** (`incabin_13`, `smarthome_full`).

### 3.6. Thiết bị & Adapter IoT Bất đồng bộ (`src/hand_smart/devices/`)

- **`DeviceRegistry` (`devices/registry.py`)**: quản lý trạng thái luồng-an toàn cho Điều hòa (`16–30°C`), Đèn (`10–100%`, bước `15%`), Cuộc gọi (`IDLE / INCOMING / IN_CALL / ENDED` tự về `IDLE` sau `3.0s`, kèm `strict_call_context`), Media (Phát/Tạm dừng, Âm lượng `0–100%`), 3 Kịch bản (`SCENE_RELAX`, `SCENE_SLEEP`, `SCENE_ALL_OFF`) và lưu `event_log` tối đa 100 sự kiện gần nhất.
- **`AdapterDispatcher` (`devices/adapters/dispatcher.py`)**:
  - Đẩy `ActionEvent` tới toàn bộ adapter đang bật (`SimulatedAdapter`, `HomeAssistantAdapter`, `MqttAdapter`, `HttpWebhookAdapter`) trên `ThreadPoolExecutor(max_workers=4)`.
  - Độ trễ hoặc lỗi mạng từ thiết bị ngoài **không bao giờ làm khựng luồng camera**; kết quả từng adapter được gắn ngược lại vào `event_log` qua callback `attach_adapter_results`.

### 3.7. Runtime & Web API (`src/hand_smart/runtime/` & `src/hand_smart/web/`)

- **Hot-swap Engine (`SystemOrchestrator.switch_pipeline`)**: khóa `_vision_lock`, nạp engine mới trước, gọi `unload()` + `torch.cuda.empty_cache()` với engine cũ, lưu điểm rollback, ghi `configs/user_overrides.yaml` và reset `GestureStabilizer`.
- **Nén JPEG theo nhu cầu**: `_vision_loop` chỉ chạy `cv2.imencode(".jpg", ...)` khi `_stream_clients > 0`.

#### Bảng API & WebSocket

| Giao thức / Đường dẫn                                          | Chức năng                                                                           |
| :------------------------------------------------------------------ | :------------------------------------------------------------------------------------ |
| `GET /`                                                           | Trang Web Dashboard (`static/index.html`)                                           |
| `GET /api/health`                                                 | Kiểm tra GPU, phiên bản Ultralytics, pipeline, trạng thái camera, số model      |
| `GET /api/state`                                                  | Lấy toàn bộ snapshot trạng thái hệ thống                                       |
| `GET /api/video/feed`                                             | Luồng video MJPEG (`multipart/x-mixed-replace`)                                    |
| `WS /ws/state`                                                    | Đẩy JSON trạng thái real-time (~15 Hz mặc định)                                |
| `GET /api/models`                                                 | Danh sách model trong Hub + `missing_gestures` + `has_rollback`                  |
| `POST /api/models/import`                                         | Upload multipart `.pt` hoặc `.zip` từ Colab (có tùy chọn kích hoạt ngay)   |
| `POST /api/models/scan`                                           | Quét thư mục `models/inbox/`                                                     |
| `POST /api/models/activate`                                       | Chuyển đổi nóng `pipeline` / `detector_id` / `pose_id` / `mlp_id`         |
| `POST /api/models/rollback`                                       | Quay lại cấu hình model trước đó                                               |
| `DELETE /api/models/{model_id}`                                   | Xóa model không đang kích hoạt                                                   |
| `GET /api/cameras`, `POST /api/cameras`                         | Liệt kê / thêm camera mới (Webcam, RTSP, MJPEG, Video, Mock)                      |
| `POST /api/cameras/{id}/select`, `DELETE /api/cameras/{id}`     | Chọn camera hoạt động / xóa camera                                               |
| `POST /api/camera/toggle`, `POST /api/camera/snapshot`          | Tạm dừng camera / chụp ảnh lưu vào `snapshots/`                               |
| `POST /api/devices/action`                                        | Kích hoạt thủ công 1 `SmartAction` từ Web UI                                   |
| `POST /api/devices/call/incoming`, `.../context`, `.../reset` | Giả lập cuộc gọi đến / đổi ngữ cảnh cuộc gọi / reset toàn bộ thiết bị |
| `PUT /api/rules/mappings`, `POST /api/rules/reset`              | Cập nhật ánh xạ cử chỉ / khôi phục mặc định                                |
| `POST /api/rules/preset/{preset_name}`                            | Áp dụng nhanh preset (`incabin_13`, `smarthome_full`)                           |
| `PUT /api/settings`                                               | Cập nhật `conf`, `hold_duration`, `mirror`, `draw_overlay`                  |

---

## 4. Hướng dẫn mở rộng cho lập trình viên

1. **Thêm mã lệnh thiết bị mới**:
   - Khai báo enum trong `SmartAction` và metadata tại `ACTION_META` trong `src/hand_smart/rules/actions.py`.
   - Xử lý logic thực thi trong `DeviceRegistry.execute_action` (`src/hand_smart/devices/registry.py`).
2. **Thêm Adapter IoT mới (ví dụ Tuya / Serial / Broadlink)**:
   - Tạo lớp kế thừa `BaseDeviceAdapter` (`src/hand_smart/devices/adapters/base.py`), triển khai `dispatch(event: ActionEvent) -> AdapterResult`.
   - Đăng ký vào danh sách `_adapters` trong `AdapterDispatcher.__init__`.
3. **Thêm Pipeline AI mới (ví dụ Detect 1 lớp `hand` + Classify 34 lớp)**:
   - Tạo lớp kế thừa `BaseGestureRecognizer` trong `src/hand_smart/vision/` và bổ sung nhánh khởi tạo trong `SystemOrchestrator._build_recognizer`.
