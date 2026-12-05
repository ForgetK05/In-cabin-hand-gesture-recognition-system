# Tài liệu Chuyên sâu: Kiến trúc & Cơ chế Hoạt động Hệ thống (`Hand_smart`)

Tài liệu này mô tả chi tiết kiến trúc phần mềm, luồng xử lý dữ liệu thời gian thực, các thuật toán AI/lọc nhiễu, cơ chế tiếp nhận model từ Google Colab, và giao thức mở rộng Camera & IoT trong `E:\A\In-cabin-hand-gesture-recognition-system`.

---

## 1. Triết lý thiết kế & Kiến trúc tổng thể

Hệ thống được tách biệt thành **2 vòng đời độc lập**:

1. **Huấn luyện ngoài hệ thống (Google Colab)**: Chỉ tạo ra trọng số `.pt` hoặc gói `.zip` (`colab/train_incabin_hagridv2.ipynb` cho bản gọn 10GB hoặc `colab/train_incabin_pro_background.ipynb` cho Colab Pro chạy ngầm khi tắt tab, hỗ trợ RT-DETR & YOLO11/12).
2. **Vận hành cục bộ (`src/hand_smart/`)**: Tiếp nhận file kết quả sau huấn luyện qua **Model Hub**, kiểm tra tính tương thích trên GPU/CPU và chạy điều khiển thời gian thực qua Web Dashboard.

```mermaid
flowchart TB
    classDef colab fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764;
    classDef hub fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef cam fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef ai fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef control fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#831843;
    classDef device fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;
    classDef ui fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#0f172a;

    subgraph OFFLINE["Vòng đời 1 — Huấn luyện Offline (Google Colab)"]
        direction LR
        COLAB["Google Colab Pro / Free<br/>train_incabin_pro_background.ipynb<br/>train_incabin_hagridv2.ipynb"]:::colab
        DRIVE["Google Drive Exports<br/>best.pt / last.pt / bundle.zip"]:::colab
        COLAB --> DRIVE
    end

    subgraph HUB_SG["Model Hub (src/hand_smart/models_hub/)"]
        direction LR
        IMPORTER["importer.py<br/>Zip Slip Guard & Chọn best.pt"]:::hub
        INSPECTOR["inspector.py<br/>YOLO / RT-DETR / MLP + Smoke Test"]:::hub
        REGISTRY["registry.py<br/>manifest.yaml & Rollback"]:::hub
        IMPORTER --> INSPECTOR --> REGISTRY
    end

    subgraph CAM_SG["Lớp Camera Đa Nguồn (cameras/)"]
        direction TB
        WC["WebcamSource"]:::cam
        RTSP["RtspCameraSource"]:::cam
        MJ["MjpegCameraSource"]:::cam
        VF["VideoFileSource"]:::cam
        MC["MockCameraSource"]:::cam
        CAM_MGR["CameraManager<br/>Fallback & Đọc khung hình"]:::cam
        WC --> CAM_MGR
        RTSP --> CAM_MGR
        MJ --> CAM_MGR
        VF --> CAM_MGR
        MC --> CAM_MGR
    end

    subgraph RUNTIME_SG["Vòng đời 2 — Vận hành Thời gian thực (src/hand_smart/)"]
        direction TB
        ORCH["SystemOrchestrator<br/>vision-loop + Hot-Swap Lock"]:::ai
        subgraph VIS["AI Plugin Layer (vision/)"]
            direction LR
            PA["Pipeline A: YoloDetectRecognizer<br/>YOLO11/12 & RT-DETR (FP16)"]:::ai
            PB["Pipeline B: PoseMlpRecognizer<br/>YOLO11-Pose (21 khớp) + 89-feat MLP"]:::ai
        end
        STAB["GestureStabilizer<br/>Vote 5 frame → Hold 0.80s → Release 0.35s"]:::control
        RULE["RuleEngine<br/>Lock / Slot 10s / Confirm 6s / Preset"]:::control
        DEV["DeviceRegistry<br/>AC / Light / Call / Media / Scenes"]:::device
        ORCH --> PA
        ORCH --> PB
        PA --> STAB
        PB --> STAB
        STAB --> RULE --> DEV
    end

    subgraph OUT_SG["Đầu ra IoT Bất đồng bộ & Giao diện Web"]
        direction LR
        DISP["AdapterDispatcher<br/>ThreadPoolExecutor (4 workers)"]:::device
        SIM["SimulatedAdapter"]:::device
        HA["HomeAssistantAdapter"]:::device
        MQTT["MqttAdapter"]:::device
        HTTP["HttpWebhookAdapter"]:::device
        WEB["FastAPI + WebSocket<br/>MJPEG Feed & WS 15 Hz"]:::ui
        DISP --> SIM
        DISP --> HA
        DISP --> MQTT
        DISP --> HTTP
    end

    DRIVE --> IMPORTER
    REGISTRY -- "Hot-Swap Engine" --> ORCH
    CAM_MGR -- "BGR Frame" --> ORCH
    DEV -- "ActionEvent Async" --> DISP
    ORCH -- "MJPEG Stream" --> WEB
    DEV -- "WS 15 Hz State" --> WEB
```

#### Giải thích chi tiết luồng hoạt động qua Biểu đồ 1

Kiến trúc tách đôi giúp phần nặng tài nguyên (huấn luyện) không bao giờ chạm vào máy chạy thực tế trên xe, chỉ giao tiếp qua **Model Hub**:

1. **Luồng Offline → Model Hub (Vòng đời 1 → 2)**:
   - Trên Google Colab (`train_incabin_pro_background.ipynb` hoặc `train_incabin_hagridv2.ipynb`), quá trình huấn luyện tạo ra `best.pt`, `last.pt` và đóng gói thành `bundle.zip` trên Google Drive.
   - Khi bạn kéo thả `.zip`/`.pt` vào Web Dashboard (hoặc đặt vào `models/inbox/`), `importer.py` giải nén an toàn (chặn Zip Slip), ưu tiên chọn `weights/best.pt`, rồi chuyển cho `inspector.py` phân tích định dạng (`YOLO`, `RT-DETR`, hay `GestureMLP`) và chạy `smoke_test_model` trên GPU/CPU.
   - Cuối cùng `registry.py` ghi `manifest.yaml`, đánh dấu model sẵn sàng và lưu điểm **Rollback** để `SystemOrchestrator` nạp nóng (**Hot-Swap**) ngay khi đang chạy mà không cần tắt camera hay khởi động lại server.
2. **Luồng Runtime thời gian thực (Vòng đời 2)**:
   - **Thu nhận hình ảnh**: 5 loại nguồn (`Webcam`, `RTSP`, `MJPEG`, `VideoFile`, `Mock`) đều đi qua một cổng thống nhất `CameraManager` (tự fallback sang `MockCameraSource` nếu camera thật mất kết nối) để cấp từng khung hình BGR cho `SystemOrchestrator`.
   - **Suy luận AI**: `SystemOrchestrator` chọn **Pipeline A** (`YoloDetectRecognizer` hỗ trợ cả `YOLO11/12` và `RT-DETR` ở FP16) hoặc **Pipeline B** (`PoseMlpRecognizer`: 21 điểm khớp + `GestureMLP` 89 đặc trưng) tùy cấu hình đang kích hoạt.
   - **Lọc nhiễu & Kiểm soát an toàn**: Mọi dự đoán thô phải đi qua `GestureStabilizer` (lọc đa số 5 khung hình + giữ đủ `0.80s` + khóa chống lặp mở lại sau `0.35s`) rồi qua `RuleEngine` (kiểm tra Khóa an toàn, Slot thiết bị `10s`, Xác nhận 2 bước `6s`, hoặc Preset 13 lớp In-Cabin).
   - **Thực thi không chặn luồng camera**: `DeviceRegistry` cập nhật trạng thái thiết bị tức thì, đẩy sự kiện bất đồng bộ sang `AdapterDispatcher` (`ThreadPoolExecutor` 4 luồng cho `Simulated` / `Home Assistant` / `MQTT` / `HTTP Webhook`) để độ trễ mạng IoT không làm tụt FPS camera; đồng thời `SystemOrchestrator` và `DeviceRegistry` cấp luồng MJPEG + JSON WebSocket `15 Hz` cho giao diện Web.

---

## 2. Luồng xử lý 1 khung hình (End-to-End Frame Lifecycle)

Mỗi chu kỳ trong luồng nền `vision-loop` (`SystemOrchestrator._vision_loop` tại `src/hand_smart/runtime/orchestrator.py`) thực hiện tuần tự các bước sau:

```mermaid
sequenceDiagram
    autonumber
    participant Cam as CameraManager
    participant VLoop as VisionLoop Thread
    participant AI as Active Recognizer
    participant Rule as RuleEngine
    participant Stab as GestureStabilizer
    participant Dev as DeviceRegistry
    participant Pool as AdapterDispatcher
    participant UI as Web Browser

    rect rgba(224, 242, 254, 0.35)
        Cam->>VLoop: read_frame() → frame BGR
        VLoop->>VLoop: cv2.flip(frame, 1) nếu mirror=True
    end

    rect rgba(219, 234, 254, 0.35)
        VLoop->>AI: predict(frame) dưới _vision_lock
        AI-->>VLoop: list HandDetection
        VLoop->>Rule: select_primary_detection() & resolve_action()
        Rule-->>VLoop: candidate_action
    end

    rect rgba(252, 231, 243, 0.35)
        VLoop->>Stab: update(candidate_action, now)
        alt Giữ đủ hold_duration (0.80s)
            Stab-->>VLoop: triggered_action ≠ None
            VLoop->>Rule: evaluate_trigger(triggered_action, now)
            Rule-->>VLoop: execute_actions (sau Lock / Slot / Confirm)
            VLoop->>Dev: execute_action() → ExecutionOutcome
            Dev-)Pool: dispatch_async(ActionEvent)
            Pool-->>Dev: attach_adapter_results(event_id, results)
        end
    end

    rect rgba(220, 252, 231, 0.35)
        VLoop->>VLoop: draw_detections_overlay() + encode JPEG khi _stream_clients > 0
        VLoop-->>UI: GET /api/video/feed (MJPEG Stream)
        VLoop-->>UI: WS /ws/state (JSON trạng thái 15 Hz)
        UI->>VLoop: REST API (đổi model / luật / camera)
    end
```

#### Giải thích chi tiết từng bước (khớp số thứ tự 1 → 16 trên biểu đồ)

1. **Pha 1 — Thu nhận & Tiền xử lý (Bước 1–2)**:
   - **(1)** Luồng nền `vision-loop` gọi `CameraManager.read_frame()` để lấy khung hình BGR mới nhất. Với camera RTSP/MJPEG, buffer cũ được ghi đè liên tục ở luồng đọc riêng để không bị trễ hình.
   - **(2)** Nếu `mirror=True`, ảnh được lật ngang (`cv2.flip`) để cử chỉ tay hiển thị thuận mắt người dùng trên màn hình.
2. **Pha 2 — Suy luận AI & Chọn bàn tay ưu tiên (Bước 3–6)**:
   - **(3–4)** `vision-loop` giữ khóa `_vision_lock` trong lúc gọi `predict(frame)` nhằm bảo đảm an toàn tuyệt đối khi người dùng bấm chuyển model nóng (**Hot-Swap**) ở Web UI.
   - **(5–6)** Nếu khung hình có nhiều bàn tay, `RuleEngine.select_primary_detection()` chấm điểm ưu tiên: **cử chỉ đã gán lệnh (`priority=2`) > cử chỉ khác (`priority=1`) > `no_gesture` (`priority=0`)**, rồi ánh xạ thành `candidate_action`.
3. **Pha 3 — Lọc nhiễu thời gian & Thực thi bất đồng bộ (Bước 7–12)**:
   - **(7)** `GestureStabilizer.update()` bỏ phiếu đa số trên 5 khung hình gần nhất và tích lũy thời gian giữ.
   - **(8–12)** Chỉ khi người lái giữ ổn định đủ `0.80s`, `triggered_action` mới được phát ra **1 lần duy nhất**, đi qua `RuleEngine.evaluate_trigger()` kiểm tra khóa/slot/xác nhận 2 bước, cập nhật `DeviceRegistry`, rồi bắn `ActionEvent` sang `AdapterDispatcher` chạy bất đồng bộ (mũi tên async `-)` ở bước 11) để kết quả IoT gắn ngược lại sau mà không làm khựng camera.
4. **Pha 4 — Vẽ Overlay & Giao tiếp Web Dashboard (Bước 13–16)**:
   - **(13–14)** Hệ thống chỉ nén JPEG khi `_stream_clients > 0` (tiết kiệm CPU khi không ai mở trình duyệt) và phát liên tục qua `GET /api/video/feed`.
   - **(15–16)** Trạng thái thiết bị, thanh tiến trình giữ cử chỉ `0.8s`, FPS và nhật ký được đẩy xuống trình duyệt qua WebSocket `15 Hz`; chiều ngược lại trình duyệt gửi yêu cầu REST API lên orchestrator khi đổi model, camera hoặc cấu hình luật.

---

## 3. Chi tiết từng phân lớp (`src/hand_smart/`)

### 3.1. Lớp Cấu hình (`src/hand_smart/config/`)

- **`schema.py`**: Định nghĩa toàn bộ cấu trúc dữ liệu bằng **Pydantic v2**: `AppConfig` (`VisionConfig`, `ControlConfig`, `WebConfig`, `AdaptersConfig`), `CamerasConfig`, `DevicesConfig`, `RulesConfig` (hỗ trợ cả `pipelines` và `presets`).
- **`loader.py`**:
  - Đọc biến môi trường từ `.env` và `configs/.env` bằng bộ phân tích nội bộ (`parse_env_file`), sau đó mở rộng các placeholder `${VAR}` trong YAML (`expand_env_placeholders`).
  - Gộp sâu `configs/default.yaml` với `configs/user_overrides.yaml` (`deep_merge`). Mọi thay đổi từ Web UI (đổi pipeline, ngưỡng `conf`, thời gian giữ `hold_duration`, bảng ánh xạ cử chỉ) chỉ ghi vào `configs/user_overrides.yaml`, giữ nguyên file gốc để chức năng khôi phục mặc định luôn an toàn.

### 3.2. Model Hub (`src/hand_smart/models_hub/`)

Chịu trách nhiệm tiếp nhận và kiểm chứng model mà không cần chạy bất kỳ mã huấn luyện nào.

```mermaid
flowchart LR
    classDef ui fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#0f172a;
    classDef hub fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;
    classDef ai fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef device fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    subgraph SRC["3 Cửa ngõ Nhập Model"]
        direction TB
        WEB_UP["Web Upload<br/>POST /api/models/import"]:::ui
        INBOX["Thư mục models/inbox/<br/>scan_inbox()"]:::ui
        CLI["CLI<br/>import-model"]:::ui
    end

    EXT["_safe_extract_zip()<br/>Chặn Zip Slip & Chọn ưu tiên<br/>weights/best.pt → best.pt → last.pt"]:::hub
    INSP["inspect_checkpoint()<br/>Phân tích cấu trúc .pt"]:::hub

    ARCH_RT["architecture: rtdetr<br/>load via RTDETR()"]:::ai
    ARCH_YL["architecture: yolo<br/>load via YOLO()"]:::ai
    ARCH_ML["architecture: mlp<br/>GestureMLP (89-feat)"]:::ai

    SMOKE["smoke_test_model()<br/>Chạy thử ảnh giả 480x640 / vector 89-d<br/>trên CUDA GPU hoặc CPU"]:::hub
    SAVE["Lưu models/&lt;model_id&gt;/<br/>model.pt + manifest.yaml + artifacts"]:::device
    HOT["Hot-Swap & Rollback<br/>save_rollback_point()"]:::device

    WEB_UP --> EXT
    INBOX --> EXT
    CLI --> EXT
    EXT --> INSP

    INSP -- "RTDETRDetectionModel" --> ARCH_RT
    INSP -- "YOLO model / ema" --> ARCH_YL
    INSP -- "model_state_dict + idx_to_class" --> ARCH_ML

    ARCH_RT --> SMOKE
    ARCH_YL --> SMOKE
    ARCH_ML --> SMOKE
    SMOKE --> SAVE --> HOT
```

#### Giải thích chi tiết luồng hoạt động qua Biểu đồ 3

1. **Tiếp nhận & Giải nén an toàn (`importer.py`)**: Dù nạp qua Web UI, quét thư mục `models/inbox/`, hay CLI, mọi gói `.zip` từ Colab đều đi qua `_safe_extract_zip()` để chuẩn hóa đường dẫn đích và từ chối mọi đường dẫn thoát thư mục (`../../`, chống lỗ hổng **Zip Slip**). Nếu gói có nhiều checkpoint, hệ thống tự ưu tiên `weights/best.pt` → `best.pt` → `weights/last.pt` → `last.pt` và gom thêm `args.yaml`, `results.csv`, biểu đồ huấn luyện.
2. **Tự nhận diện kiến trúc (`inspector.py`)**: `inspect_checkpoint()` nạp file trên CPU (`map_location="cpu"`) và tự phân nhánh chính xác giữa **RT-DETR** (`RTDETRDetectionModel` → gọi `ultralytics.RTDETR()`), **YOLO** (`ultralytics.YOLO()`), và **HaGRID GestureMLP** (`model_state_dict` + `idx_to_class`). Nếu thiếu bước phân biệt này, nạp trọng số RT-DETR bằng `YOLO()` sẽ bị sai metadata và lỗi resize đầu vào.
3. **Smoke Test & Lưu Manifest (`registry.py`)**: Trước khi đưa vào danh sách dùng được, `smoke_test_model()` đẩy thử 1 khung hình giả `480×640×3` (hoặc vector `1×89` cho MLP) trên GPU/CPU để chắc chắn trọng số không bị hỏng hay thiếu thư viện, rồi lưu `manifest.yaml`. Khi chuyển model mới, `ModelRegistry` lưu điểm **Rollback** để khôi phục ngay chỉ bằng 1 bấm nút nếu model mới nhận diện chưa đạt kỳ vọng.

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

```mermaid
flowchart TB
    classDef cam fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e;
    classDef ai fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef control fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#831843;
    classDef device fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    IN_FRAME["Khung hình BGR đầu vào (mirror applied)"]:::cam

    subgraph PIPE_A["Pipeline A — YoloDetectRecognizer (1 giai đoạn)"]
        direction TB
        A1["load_ultralytics_model()<br/>YOLO11 / YOLO12 / RT-DETR"]:::ai
        A2["predict(imgsz, conf, half=FP16)<br/>Xuất trực tiếp BBox + Class + Conf"]:::ai
        A1 --> A2
    end

    subgraph PIPE_B["Pipeline B — PoseMlpRecognizer (2 giai đoạn)"]
        direction TB
        B1["YOLO11-Pose<br/>Bắt BBox + 21 Keypoints"]:::ai
        B2["resolve_keypoints()<br/>Sửa lỗi BUGGY_FLIP_PERM & lọc xương nhảy"]:::control
        B3["extract_features_single()<br/>Trích 89 đặc trưng hình học bất biến"]:::control
        B4["Chuẩn hóa Z-score & GestureMLP<br/>3 tầng Linear-BN-SiLU-Dropout + Softmax"]:::ai
        B1 --> B2 --> B3 --> B4
    end

    OUT_DET["list HandDetection<br/>(gesture_name, conf, bbox, keypoints)"]:::device
    OVL["overlay.py<br/>Vẽ BBox phân màu & khung xương 21 khớp"]:::device

    IN_FRAME --> A1
    IN_FRAME --> B1
    A2 --> OUT_DET
    B4 --> OUT_DET
    OUT_DET --> OVL
```

#### Giải thích chi tiết luồng hoạt động qua Biểu đồ 4

Cả hai pipeline đều nhận chung đầu vào `frame_bgr` và trả ra cùng một kiểu dữ liệu chuẩn `list[HandDetection]`, giúp toàn bộ tầng lọc/luật/IoT phía sau hoạt động giống hệt nhau:

1. **Nhánh Pipeline A (`YoloDetectRecognizer`) — Nhanh & mạnh về bối cảnh**:
   - Phù hợp khi muốn **1 bước suy luận duy nhất** bằng **YOLO11/12** (FPS rất cao trên GPU yếu/laptop) hoặc **RT-DETR** (dùng cơ chế Attention toàn cục, xử lý tốt **ngược sáng cửa kính, bóng đổ vô-lăng và không cần NMS** khi hai tay vắt chéo).
2. **Nhánh Pipeline B (`PoseMlpRecognizer`) — Bất biến màu da & hình học**:
   - **Bước 1 (`YOLO11-Pose`)**: Chỉ tìm vùng bàn tay (`hand`) và 21 điểm khớp tọa độ `(x, y, conf)`.
   - **Bước 2 (`resolve_keypoints`)**: Tính chỉ số giải phẫu `skeleton_anatomical_cost` để phát hiện và đảo ngược lỗi tráo nhãn đốt ngón tay khi lật ảnh của Ultralytics (`BUGGY_FLIP_PERM`), đồng thời kìm các đốt bị che khuất để xương không nhảy vọt.
   - **Bước 3 (`extract_features_single`)**: Biến 21 khớp `(21×2)` thành **vector 89 đặc trưng bất biến vị trí & tỷ lệ** (`42` tọa độ chuẩn hóa theo cổ tay & kích thước lòng bàn tay + `15` góc khớp + `15` khoảng cách xuyên tâm + `10` khoảng cách từng cặp đầu ngón + `5` tỉ lệ độ thẳng ngón + `2` hướng trục `0 → 9`).
   - **Bước 4 (`GestureMLP`)**: Chuẩn hóa Z-score theo `feat_mean`/`feat_std` lưu trong checkpoint rồi đưa qua mạng MLP 3 tầng để lấy xác suất cử chỉ. Nếu xác suất `< mlp_conf`, tự động hạ về `no_gesture` để tránh bấm nhầm.

- **Pipeline A — `YoloDetectRecognizer` (`yolo_detect.py`)**:
  - Nạp model `gesture_detector` (YOLO11/YOLO12 hoặc RT-DETR qua `load_ultralytics_model`), hỗ trợ bộ 34 lớp hoặc bộ In-Cabin 13 lớp, chạy `half=True` (FP16) khi phát hiện CUDA GPU.
- **Pipeline B — `PoseMlpRecognizer` (`pose_mlp.py` + `features.py`)**:
  - Bước 1: Dùng model `hand_pose` (ví dụ `yolo11_hand_pose`) bắt bounding box và 21 điểm khớp bàn tay.
  - Bước 2 (`resolve_keypoints`): kiểm tra chi phí giải phẫu (`skeleton_anatomical_cost`) so với hoán vị ngược `BUGGY_FLIP_PERM` để tự sửa lỗi tráo nhãn đốt ngón tay khi lật gương của Ultralytics, đồng thời giới hạn các đốt ngón tay bị khuất/nhảy vọt.
  - Bước 3 (`extract_features_single`): trích xuất **vector 89 đặc trưng** bất biến vị trí & tỷ lệ (42 tọa độ chuẩn hóa theo cổ tay & kích thước lòng bàn tay + 15 góc khớp + 15 khoảng cách xuyên tâm + 10 khoảng cách từng cặp đầu ngón + 5 tỉ lệ độ thẳng ngón + 2 vector hướng trục `0 -> 9`).
  - Bước 4: Chuẩn hóa Z-score bằng `feat_mean`, `feat_std` lưu trong checkpoint và đưa qua mạng `GestureMLP` (`Linear -> BatchNorm1d -> SiLU -> Dropout` 3 tầng) để lấy xác suất softmax.
- **`overlay.py`**: Vẽ bounding box phân màu (xanh lá = cử chỉ đã gán lệnh, xanh lơ = cử chỉ chưa gán, xám = `no_gesture`), nhãn lệnh và khung xương 21 điểm nếu `keypoints` khác `None`.

### 3.5. Bộ ổn định & Máy luật (`src/hand_smart/gestures/` & `src/hand_smart/rules/`)

```mermaid
stateDiagram-v2
    classDef ui fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#0f172a
    classDef ai fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef control fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#831843
    classDef device fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef warn fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    [*] --> IDLE
    IDLE --> VOTING : Phát hiện cử chỉ khác NO_ACTION
    VOTING --> IDLE : Dưới 3/5 phiếu trong vote_window
    VOTING --> HOLDING : Đạt đa số >= 3/5 phiếu
    HOLDING --> VOTING : Đổi cử chỉ trước khi đủ 0.80s
    HOLDING --> TRIGGERED : Giữ ổn định >= hold_duration (0.80s)
    TRIGGERED --> RULE_GUARD : Phát triggered_action đúng 1 lần
    RULE_GUARD --> LOCKED : Kiểm tra Lock / Slot (10s) / Confirm (6s)
    LOCKED --> LOCKED : Vẫn giữ nguyên tay (chặn lặp lệnh)
    LOCKED --> RELEASING : Hạ tay hoặc về NO_ACTION
    RELEASING --> LOCKED : Giơ lại trước 0.35s
    RELEASING --> IDLE : NO_ACTION liên tục >= 0.35s

    class IDLE,RELEASING ui
    class VOTING,HOLDING ai
    class TRIGGERED,RULE_GUARD control
    class LOCKED warn
```

#### Giải thích chi tiết luồng hoạt động qua Biểu đồ 5 (3 tình huống lái xe thực tế)

1. **Tình huống 1 — Giơ tay thoáng qua / đánh lái vô-lăng (Chống nhiễu ở `VOTING` & `HOLDING`)**:
   - Nếu mô hình AI chỉ nhận nhầm 1–2 khung hình do bóng nắng lướt qua, bộ đếm cửa sổ trượt `vote_window = 5` (yêu cầu đa số `≥ 3/5` phiếu) sẽ gạt bỏ ngay và quay về `IDLE`.
   - Nếu bạn lỡ giơ tay định bật điều hòa nhưng đổi ý rút tay lại trước `0.80s`, `HOLDING` bị hủy sạch mà không có lệnh nào được gửi đi.
2. **Tình huống 2 — Giữ tay đủ `0.80s` và giữ tiếp (Chống spam lệnh ở `LOCKED` & `RELEASING`)**:
   - Ngay khi `hold_progress` chạm `1.0` (`0.80s`), hệ thống đi qua `TRIGGERED` → `RULE_GUARD` để phát **đúng 1 lệnh duy nhất**, rồi lập tức khóa sang trạng thái `LOCKED`.
   - Dù bạn có giữ nguyên tay thêm 3–5 giây sau đó, máy trạng thái vẫn xoay vòng tại `LOCKED → LOCKED`, tuyệt đối không tăng nhiệt độ điều hòa hay bật/tắt đèn liên tục. Chỉ khi bạn hạ tay hoặc đưa về `no_gesture` liên tục tối thiểu `release_duration = 0.35s` (tránh nhấp nháy 1–2 frame mất dấu), hệ thống mới chuyển qua `RELEASING → IDLE` để sẵn sàng cho lệnh kế tiếp.
3. **Tình huống 3 — Các lớp bảo vệ trong `RULE_GUARD` (`RuleEngine`)**:
   - **Khóa an toàn (`SYSTEM_TOGGLE_LOCK`)**: Khi xe đang khóa cử chỉ (tránh hành khách/trẻ em nghịch tay), chỉ riêng cử chỉ mở khóa có cờ `bypasses_lock=True` mới đi xuyên qua được.
   - **Xác nhận 2 bước (`6.0s`)**: Các lệnh nhạy cảm như `SCENE_ALL_OFF` sẽ vào hàng chờ xác nhận; phải giơ `SYSTEM_CONFIRM` trong `6.0s` mới thực thi (hoặc `SYSTEM_CANCEL` để hủy).
   - **Chọn thiết bị theo Slot (`10.0s`)**: Khi kích hoạt `SELECT_SLOT_1..4`, các cử chỉ tăng/giảm chung trong `10.0s` kế tiếp sẽ tự điều hướng vào đúng thiết bị của Slot đó.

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
