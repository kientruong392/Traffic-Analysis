# Tài liệu Kỹ thuật Toàn diện — Traffic Vision (`Traffic-Analysis`)

> Tài liệu mô tả đầy đủ kiến trúc hệ thống, cấu trúc mã nguồn, ngăn xếp công nghệ, cơ sở thuật toán, nguyên lý hoạt động, đặc tả API/hàm và hướng mở rộng của dự án **Traffic Vision** — ứng dụng nhận diện, theo dõi, đếm phương tiện giao thông và so sánh hiệu năng các thế hệ mô hình YOLO.

---

## Mục lục

1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Kiến trúc hệ thống & Luồng hoạt động](#2-kiến-trúc-hệ-thống--luồng-hoạt-động)
3. [Cấu trúc thư mục dự án](#3-cấu-trúc-thư-mục-dự-án)
4. [Ngăn xếp công nghệ](#4-ngăn-xếp-công-nghệ)
5. [Thuật toán & Nguyên lý hoạt động](#5-thuật-toán--nguyên-lý-hoạt-động)
6. [Chi tiết Backend (`vision-engine`)](#6-chi-tiết-backend-vision-engine)
7. [Chi tiết Frontend (`traffic-analysis-app`)](#7-chi-tiết-frontend-traffic-analysis-app)
8. [Hệ thống giao diện & Design System](#8-hệ-thống-giao-diện--design-system)
9. [Quản lý tài nguyên, Bảo mật & Xử lý ngoại lệ](#9-quản-lý-tài-nguyên-bảo-mật--xử-lý-ngoại-lệ)
10. [Hướng dẫn cài đặt, vận hành & Quy trình so sánh mô hình](#10-hướng-dẫn-cài-đặt-vận-hành--quy-trình-so-sánh-mô-hình)
11. [Hạn chế hiện tại & Hướng phát triển](#11-hạn-chế-hiện-tại--hướng-phát-triển)

---

## 1. Tổng quan dự án

**Traffic Vision** là ứng dụng web phân tích lưu lượng giao thông theo thời gian gần thực (near real-time), ứng dụng các mô hình học sâu thuộc họ **YOLO (You Only Look Once)** kết hợp thuật toán theo dõi đa đối tượng **ByteTrack**.

### Các chức năng chính
- **Nhận diện & phân loại phương tiện giao thông (5 lớp COCO gốc hoặc 8 lớp với `YOLO11n Extra`):**
  - 3 mô hình COCO gốc (`YOLOv5nu`, `YOLOv8n`, `YOLO11n`) nhận diện 5 lớp cơ bản; khi chuyển sang **`YOLO11n Extra`** (1 mô hình duy nhất tự huấn luyện trên Open Images V7), hệ thống mở rộng thêm 3 lớp (`Cứu thương`, `Xe van`, `Taxi`) mà không làm giảm FPS:
  | Loại xe | Tên tiếng Anh | Mã COCO (5 lớp) | Mã `YOLO11n Extra` (8 lớp) | Màu khung vẽ OpenCV (BGR) |
  | :--- | :--- | :---: | :---: | :--- |
  | Xe đạp | `bicycle` | `1` | `0` | `(180, 100, 230)` |
  | Ô tô | `car` | `2` | `1` | `(235, 140, 60)` |
  | Xe máy | `motorcycle` | `3` | `2` | `(170, 190, 30)` |
  | Xe buýt | `bus` | `5` | `3` | `(40, 180, 240)` |
  | Xe tải | `truck` | `7` | `4` | `(220, 120, 160)` |
  | Cứu thương | `ambulance` | — | `5` | `(60, 60, 245)` |
  | Xe van | `van` | — | `6` | `(90, 200, 120)` |
  | Taxi | `taxi` | — | `7` | `(30, 220, 255)` |
- **Hỗ trợ 3 nguồn dữ liệu đầu vào:**
  1. **Ảnh tĩnh** (`JPG`, `PNG`, `WebP`, tối đa 50 MB).
  2. **Video tải lên** (`MP4`, `WebM`, `MOV`, `AVI`, tối đa 50 MB), có thể **đặt giới hạn thời lượng chạy (Phút : Giây)** để chuẩn hóa đoạn trích thử nghiệm.
  3. **Camera trực tiếp qua giao thức RTSP/RTSPS** (hỗ trợ xem trước frame đầu để vẽ vùng đếm trước khi chạy).
- **Chuyển đổi nóng (Hot-switch) 4 phiên bản đơn mô hình YOLO:** `YOLOv5nu`, `YOLOv8n`, `YOLO11n` (5 lớp COCO gốc) và `YOLO11n Extra` (8 lớp mở rộng tự huấn luyện trên Open Images V7) trực tiếp từ thanh công cụ mà không cần khởi động lại dịch vụ. Khi chọn 3 mô hình COCO, giao diện chỉ hiển thị 5 lớp xe cơ bản; khi chọn `YOLO11n Extra`, giao diện tự động mở rộng thêm 3 lớp `Cứu thương`, `Xe van`, `Taxi`.
- **Vẽ vùng đếm ROI (Region of Interest)** tương tác bằng chuột ngay trên khung hình xem trước hoặc khi tạm dừng.
- **Hai chế độ đếm phương tiện:**
  - **Cộng dồn theo ID duy nhất (`unique`)** khi bật ByteTrack: mỗi ID xe đi qua vùng ROI chỉ tính đúng 1 lần.
  - **Đếm tức thời theo khung hình (`snapshot`)** khi phân tích ảnh hoặc tắt ByteTrack.
- **Lưu lịch sử & So sánh hiệu năng tự động (FIFO tối đa 10 lượt):**
  - Tự động ghi nhận thông số tổng hợp khi kết thúc mỗi lượt chạy (không cần cơ sở dữ liệu, lưu trên RAM + `localStorage`).
  - Tự động tính toán phần trăm chênh lệch hiệu năng của mỗi lượt so với lượt liền trước đó (xanh `↑` tốt hơn, đỏ `↓` kém hơn).

---

## 2. Kiến trúc hệ thống & Luồng hoạt động

Dự án được tổ chức theo mô hình **2 dịch vụ tách biệt (Decoupled Two-Tier + BFF)**:
- **Frontend & BFF (`traffic-analysis-app`)**: Ứng dụng Next.js App Router đóng vai trò cả giao diện người dùng lẫn tầng **Backend-for-Frontend (BFF)** thông qua **Next.js Server Actions**. Trình duyệt **không bao giờ gọi trực tiếp** tới FastAPI; toàn bộ giao tiếp HTTP đi qua Server Actions ở phía máy chủ Next.js.
- **AI Vision Engine (`vision-engine`)**: Dịch vụ Python FastAPI độc lập chịu trách nhiệm nạp trọng số YOLO, suy luận bằng PyTorch/Ultralytics, theo dõi đối tượng bằng ByteTrack, vẽ bounding box bằng OpenCV và quản lý vòng đời phiên video/camera.

### 2.1. Sơ đồ kiến trúc tổng thể

```mermaid
flowchart LR
    subgraph Browser["Trình duyệt (React 19 Client)"]
        UI["Dashboard 1 màn hình<br/>(page.tsx + shadcn/ui)"]
        Canvas["FrameCanvas<br/>(HTML5 Canvas + Vẽ ROI)"]
        Store["Records Store<br/>(RAM + localStorage FIFO 10)"]
    end

    subgraph NextServer["Next.js 16 Server (BFF)"]
        Actions["Server Actions<br/>(src/actions/traffic.ts)<br/>Validate file, ROI, URL"]
    end

    subgraph FastAPI["Vision Engine (FastAPI :8000)"]
        API["REST Endpoints<br/>(main.py)"]
        Stream["Session Manager<br/>(core/stream_reader.py)"]
        Detector["YOLO Detector & Lock<br/>(core/detector.py)"]
        Tracker["ROI & ByteTrack<br/>(core/tracker.py)"]
    end

    UI <--> Canvas
    UI <--> Store
    UI <-->|"RPC / FormData"| Actions
    Actions <-->|"HTTP JSON / Multipart<br/>(VISION_ENGINE_URL)"| API
    API --> Detector
    API --> Stream
    Stream --> Detector
    Detector --> Tracker
```

### 2.2. Luồng xử lý Video có giới hạn thời gian & Prefetch theo nhóm

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant FE as Next.js Client (page.tsx)
    participant SA as Server Actions (traffic.ts)
    participant BE as FastAPI (stream_reader & detector)

    User->>FE: Chọn video + Đặt thời gian (vd 00:10) + Vẽ ROI
    FE->>FE: Tạo ảnh preview khung đầu bằng HTML5 video/canvas
    User->>FE: Bấm "Bắt đầu"
    FE->>SA: openSourceAction(file, roi, tracking, max_duration_sec=10)
    SA->>BE: POST /sessions/video
    BE->>BE: Ghi file tạm -> Mở cv2.VideoCapture<br/>Tính max_frames = round(10 * source_fps)<br/>effective_total = min(raw_total, max_frames)
    BE-->>FE: Trả session_id + preview frame + total_frames

    loop Trong khi đang chạy & chưa done
        par Tải trước nhóm tiếp theo
            FE->>SA: processVideoChunkAction(session_id, roi, tracking)
            SA->>BE: POST /sessions/{id}/next
            BE->>BE: Đọc tối đa 4 frame (dừng sớm nếu chạm max_frames/EOF)<br/>YOLO batch predict -> ByteTrack từng frame -> Encode JPEG Base64
            BE-->>FE: Trả VideoChunk (earlier_frames + last frame + done)
        and Phát mượt nhóm hiện tại
            FE->>FE: Hiển thị từng frame theo interval<br/>Cộng dồn SessionMetrics (ms, FPS, detections)
        end
    end

    BE->>BE: done=True -> Giải phóng VideoCapture & xóa file tạm
    FE->>FE: commitSessionRecord() -> Lưu FIFO 10 record -> So sánh lượt trước
```

### 2.3. Luồng chuyển đổi mô hình YOLO

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant FE as SourceToolbar Select (page.tsx)
    participant SA as switchModelAction
    participant BE as detector.switch_model()

    User->>FE: Chọn "YOLO11n Extra" (hoặc "YOLOv5nu" / "YOLO11n")
    FE->>SA: switchModelAction("yolo11n_extra")
    SA->>BE: POST /model {"model_id": "yolo11n_extra"}
    BE->>BE: Giữ processing_lock<br/>Giải phóng model cũ + gc.collect() + cuda.empty_cache()<br/>Nạp YOLO(weights/yolo11n_extra.pt) -> Chạy warm-up 1 frame<br/>Cập nhật active_class_map & model_info (extra=True)
    BE-->>FE: Trả ModelInfo mới (id, name, parameters, extra, vehicle_keys...)
    FE->>FE: Cập nhật Thông số mô hình, bật/tắt 3 lớp Extra trên UI & mở khóa nút
```

---

## 3. Cấu trúc thư mục dự án

```text
Traffic-Analysis/
├── README.md                                # Hướng dẫn cài đặt và chạy nhanh dự án
├── PROJECT_DOCUMENTATION.md                 # Tài liệu kỹ thuật chi tiết toàn dự án (file này)
├── Noi_dung_bao_cao_YOLOv8_Huong_1_10_slide.docx  # Tài liệu báo cáo đồ án
│
├── vision-engine/                           # [BACKEND] Vision Engine Python FastAPI
│   ├── config.py                            # Tham số mô hình, danh sách model YOLO, ngưỡng, màu COCO
│   ├── main.py                              # Khởi tạo FastAPI, lifespan dọn phiên, REST endpoints
│   ├── requirements.txt                     # Thư viện Python (fastapi, uvicorn, ultralytics, opencv, lap)
│   ├── weights/                             # Thư mục lưu trọng số YOLO (yolov5nu.pt, yolov8n.pt, yolo11n.pt, yolo11n_extra.pt)
│   ├── temp_uploads/                        # Thư mục chứa file video tạm theo phiên (tự xóa khi đóng phiên & quét file mồ côi)
│   ├── datasets/                            # Thư mục dữ liệu mẫu / thử nghiệm
│   ├── .ultralytics/                        # Cấu hình Ultralytics lưu cục bộ trong dự án
│   └── core/                                # Tầng xử lý lõi (tách biệt hoàn toàn khỏi FastAPI)
│       ├── __init__.py                      # Định nghĩa ngoại lệ nghiệp vụ ProcessingError
│       ├── detector.py                      # Nạp/đổi model YOLO, warm-up, suy luận batch, vẽ bbox, mã hóa Base64
│       ├── tracker.py                       # Schema ROI/AnalysisOptions, ByteTrack, thuật toán đếm & cắt ROI
│       └── stream_reader.py                 # Quản lý phiên Video/RTSP, đọc chunk, giới hạn thời lượng, dọn TTL
│
└── traffic-analysis-app/                    # [FRONTEND + BFF] Ứng dụng Web Next.js
    ├── .env / .env.example                  # Biến môi trường phía server (VISION_ENGINE_URL=http://127.0.0.1:8000)
    ├── components.json                      # Cấu hình shadcn/ui (style: base-luma, iconLibrary: lucide)
    ├── next.config.ts                       # Cấu hình Next.js (serverActions bodySizeLimit 64mb, reactCompiler)
    ├── package.json                         # Danh sách dependency và script dev/build/lint
    ├── tsconfig.json                        # Cấu hình TypeScript (alias @/*)
    ├── eslint.config.mjs                    # Cấu hình ESLint (Next.js + React 19 hooks rules)
    └── src/
        ├── actions/
        │   └── traffic.ts                   # 6 Next.js Server Actions giao tiếp với FastAPI
        ├── app/
        │   ├── globals.css                  # Tailwind v4 + hệ token OKLCH (primary xanh lá, radius kỹ thuật)
        │   ├── layout.tsx                   # RootLayout (font Inter/Geist, lang="vi", TooltipProvider)
        │   └── page.tsx                     # Trang chính: state điều phối, bố cục 3 cột 1 màn hình + bảng records phía dưới
        ├── lib/
        │   ├── traffic.ts                   # Kiểu dữ liệu TypeScript dùng chung & hằng số (MAX_RECORDS, DEFAULT_MODELS)
        │   ├── records-store.ts             # External store lưu lịch sử FIFO 10 record (RAM + localStorage)
        │   └── utils.ts                     # Re-export hàm gộp class cn()
        └── components/
            ├── frame-canvas.tsx             # Khung hiển thị ảnh/video HTML5 Canvas & vẽ vùng đếm ROI
            ├── source-toolbar.tsx           # Thanh công cụ phía trên: chọn nguồn, tệp/URL, chọn 4 model YOLO, hẹn giờ video, ByteTrack, nút điều khiển
            ├── vehicle-stats-panel.tsx      # Panel bên trái: tổng phương tiện & chi tiết 5 hoặc 8 loại xe (động theo model) kèm vệt màu khớp OpenCV
            ├── model-specs-panel.tsx        # Panel bên phải: bảng 11 thông số thực từ Vision Engine
            ├── records-panel.tsx            # Panel phía dưới: bảng lịch sử FIFO 10 lượt + so sánh % xanh/đỏ (ẩn/hiện cột Extra theo model)
            └── ui/                          # 22 component chuẩn của shadcn/ui (base-luma / @base-ui/react)
                ├── alert.tsx, badge.tsx, button.tsx, button-group.tsx, card.tsx,
                ├── dialog.tsx, empty.tsx, field.tsx, input.tsx, input-group.tsx,
                ├── item.tsx, kbd.tsx, label.tsx, progress.tsx, scroll-area.tsx,
                ├── select.tsx, separator.tsx, skeleton.tsx, spinner.tsx,
                ├── switch.tsx, table.tsx, tabs.tsx, textarea.tsx, tooltip.tsx
```

---

## 4. Ngăn xếp công nghệ

### 4.1. Frontend & BFF (`traffic-analysis-app`)
| Công nghệ | Phiên bản | Vai trò trong dự án |
| :--- | :---: | :--- |
| **Next.js** | `16.4.6` | Framework full-stack (App Router, Turbopack, Server Actions, Cache Components). |
| **React & React DOM** | `19.3.1` | Thư viện UI, sử dụng `useTransition`, `startTransition`, `useSyncExternalStore`. |
| **React Compiler** | `1.0.0` | Tự động memo hóa component/biểu thức (`babel-plugin-react-compiler`). |
| **TypeScript** | `5.x` | Kiểm tra kiểu tĩnh cho toàn bộ giao tiếp client ↔ Server Actions ↔ JSON từ Vision Engine. |
| **Tailwind CSS** | `4.x` | Utility-first CSS với `@theme inline` và biến màu không gian **OKLCH**. |
| **shadcn/ui + `@base-ui/react`** | `4.22.1` / `1.9.0` | Hệ thống component UI có khả năng tiếp cận (accessibility), phong cách `base-luma`. |
| **Lucide React** | `1.61.0` | Bộ icon vector đồng nhất cho các phương tiện và điều khiển. |

### 4.2. AI Backend (`vision-engine`)
| Công nghệ | Phiên bản / Ghi chú | Vai trò trong dự án |
| :--- | :---: | :--- |
| **Python** | `3.12` | Ngôn ngữ chạy Vision Engine. |
| **FastAPI + Uvicorn** | ASGI | Cung cấp REST API, validate request qua Pydantic, quản lý tác vụ nền (`lifespan`). |
| **Ultralytics** | `8.4.188` | Nạp và chạy thống nhất 4 mô hình `YOLOv5nu`, `YOLOv8n`, `YOLO11n`, `YOLO11n Extra` cùng `BYTETracker`. |
| **PyTorch** | Tự chọn GPU/CPU | Tự động phát hiện `cuda:0` nếu có GPU NVIDIA, ngược lại chạy trên `cpu`. |
| **OpenCV (`opencv-python`)** | — | Đọc video/RTSP (`VideoCapture`), resize khung hình, vẽ bounding box, `clipLine`, nén JPEG. |
| **LAP (`lap >= 0.5.12`)** | — | Giải bài toán ghép cặp tuyến tính (Linear Assignment Problem) cho thuật toán ByteTrack. |

---

## 5. Thuật toán & Nguyên lý hoạt động

### 5.1. Phát hiện đối tượng với họ mô hình YOLO (`YOLOv5nu`, `YOLOv8n`, `YOLO11n`, `YOLO11n Extra`)
- Cả 4 phiên bản trong hệ thống đều là mạng **phát hiện đối tượng một giai đoạn (One-Stage Object Detector)** kiến trúc **anchor-free** của Ultralytics (`yolov5nu` có hậu tố `u` sử dụng đầu phát hiện anchor-free nâng cấp tương tự v8/11), vận hành trên cùng một pipeline đơn mô hình:
  - **YOLOv5nu** (`2,65 triệu` tham số, COCO 2017 — 5 lớp): Bản nano nâng cấp từ YOLOv5, tốc độ cao trên CPU.
  - **YOLOv8n** (`3,16 triệu` tham số, COCO 2017 — 5 lớp): Backbone CSPDarknet cải tiến với khối `C2f`, decoupled head, cân bằng tốt giữa tốc độ và độ ổn định (mô hình mặc định).
  - **YOLO11n** (`2,62 triệu` tham số, COCO 2017 — 5 lớp): Thế hệ mới dùng khối `C3k2` và cơ chế attention không gian `C2PSA`, tối ưu tham số và đạt mAP COCO cao nhất trong 3 bản gốc.
  - **YOLO11n Extra** (`2,61 triệu` tham số, Open Images V7 — 8 lớp): Đơn mô hình 8 lớp tự huấn luyện từ nền `YOLO11n` (`weights/yolo11n_extra.pt`, được commit trong Git qua `.gitignore`), nhận diện thêm `ambulance`, `van`, `taxi` mà không cần chạy ghép 2 mô hình.
- **Tham số suy luận cố định để so sánh công bằng:**
  - `imgsz = 640` (ảnh đầu vào được letterbox về cạnh 640 px trong YOLO).
  - `conf = 0.25` (loại bỏ các dự đoán có độ tin cậy dưới 25%).
  - `agnostic_nms = True` (triệt tiêu khung chồng lấn kể cả khác nhãn, tránh 1 xe đồng thời mang 2 nhãn như `car` + `truck` hay `van` + `truck`).
  - `classes = list(active_class_map)`: `[1, 2, 3, 5, 7]` với 3 bản COCO 5 lớp, hoặc `[0, 1, 2, 3, 4, 5, 6, 7]` với `YOLO11n Extra`.
- **Cơ chế Warm-up & Chạy đơn mô hình (Single-Model Pipeline):**
  - Ngay khi khởi động hoặc sau khi chuyển model, `_load_model()` chạy trước 1 lần `predict()` trên khung hình đen `640×640` để ép PyTorch/CUDA/CPU khởi tạo kernel trước.
  - Cả 3 model COCO 5 lớp (`YOLOv5nu`, `YOLOv8n`, `YOLO11n`) và model mở rộng 8 lớp (`YOLO11n Extra` — `yolo11n_extra.pt`) đều chạy **1 mô hình duy nhất** ở `640px` với `agnostic_nms=True`, không bị tụt FPS và không cần luật ghi đè giữa 2 model.
  - Trong `tracker.py`, mỗi `track_id` dùng **bỏ phiếu lớp theo trọng số độ tin cậy (`track_class_votes`)** để chống nhảy nhãn giữa các frame nhiễu, đồng thời vẽ nhãn nền đặc tự tránh đè nhau (`_draw_label` + `_place_label_rect`).

### 5.2. Theo dõi đa đối tượng bằng ByteTrack (`BYTETracker`)
- **Vấn đề nếu không có tracker:** Nếu chỉ dùng YOLO trên từng frame độc lập, một chiếc ô tô xuất hiện trong 60 frame sẽ bị đếm thành 60 lần.
- **Nguyên lý ByteTrack:**
  1. Sử dụng **Kalman Filter** để dự đoán vị trí bounding box của mỗi đối tượng đã biết ở frame tiếp theo.
  2. **Liên kết hai giai đoạn (Two-stage Association):**
     - *Vòng 1:* Ghép các khung phát hiện có độ tin cậy cao với các track đang hoạt động dựa trên IoU (thông qua thuật toán ghép cặp tuyến tính từ thư viện `lap`).
     - *Vòng 2:* Với các track chưa ghép được ở vòng 1 (thường do xe bị xe khác che khuất một phần khiến confidence giảm), ByteTrack tận dụng tiếp các khung phát hiện có độ tin cậy thấp để duy trì liên tục `track_id` thay vì tạo ID mới.
  3. Trong dự án này, mỗi phiên (`VideoSession`) sở hữu một thể hiện `VehicleTracker` riêng biệt (chứa `BYTETracker`, `counts`, `counted_classes`, `track_class_votes`, `previous_centers`), đảm bảo các phiên khác nhau không bao giờ bị lẫn ID.
  4. **Bỏ phiếu nhãn ổn định (`track_class_votes`) & cập nhật hồi tố (`counted_classes`):** Mỗi khi `track_id` xuất hiện ở frame mới, độ tin cậy `score` được cộng dồn vào lớp tương ứng trong `track_class_votes[track_id]` và nhãn thắng cuộc là lớp có tổng điểm lớn nhất. Nếu lớp đồng thuận của một `track_id` đã đếm thay đổi ở các frame rõ hơn, bộ đếm tự trừ 1 ở lớp cũ và cộng 1 ở lớp mới mà không đếm trùng ID.

### 5.3. Thuật toán vùng đếm ROI & Chống bỏ sót xe chạy nhanh (`center_crosses_roi`)
1. **Chuẩn hóa tọa độ ROI:** Trên trình duyệt, khung vẽ ROI lưu dưới dạng tỉ lệ chuẩn hóa `[x1, y1, x2, y2] ∈ [0, 1]`. Khi về backend, `pixel_roi()` quy đổi sang tọa độ pixel thực tế theo kích thước ảnh `(width, height)` đã resize. Cách này đảm bảo vùng ROI khớp tuyệt đối bất kể màn hình lớn hay nhỏ.
2. **Kiểm tra điểm tâm & đoạn thẳng chuyển động:**
   - Tâm của mỗi phương tiện được tính là $C_t = \left(\lfloor\frac{x_1+x_2}{2}\rfloor, \lfloor\frac{y_1+y_2}{2}\rfloor\right)$.
   - Nếu $C_t$ nằm bên trong hình chữ nhật ROI → `in_roi = True`.
   - **Xử lý trường hợp xe chạy quá nhanh (Tunnelling):** Nếu giữa frame $t-1$ và frame $t$, xe phóng qua một vùng ROI hẹp sao cho cả tâm trước $C_{t-1}$ và tâm hiện tại $C_t$ đều nằm ngoài ROI, hàm gọi `cv2.clipLine(rectangle, previous_center, current_center)` (thuật toán cắt đoạn Cohen–Sutherland/Liang–Barsky trong OpenCV). Nếu đoạn thẳng nối $C_{t-1} \rightarrow C_t$ cắt qua hình chữ nhật ROI thì vẫn xác nhận `in_roi = True`.
3. **Quy tắc cộng dồn duy nhất:**
   - Khi `tracking = True`: Nếu `in_roi == True` và `track_id not in state.counted_classes`, tăng `counts[class_name] += 1` và ghi `state.counted_classes[track_id] = class_name`. Nhờ đó, kể cả xe dừng lâu trong ROI hay quay lại ROI vẫn chỉ tính đúng **1 lần**, đồng thời hỗ trợ điều chỉnh lớp hồi tố khi kết quả bỏ phiếu thay đổi.
   - Khi `tracking = False` (hoặc ảnh tĩnh): Khởi tạo `counts = empty_counts()` ở mỗi frame và cộng tất cả xe có `in_roi == True` tại thời điểm đó.
   - Khi người dùng đổi ROI hoặc bật/tắt ByteTrack giữa chừng: backend phát hiện `session.options != options`, tự động tạo `VehicleTracker()` mới (reset bộ đếm) nhưng **giữ nguyên vị trí frame hiện tại của video**.

### 5.4. Cơ chế Chunking, Double-Buffering & RTSP độ trễ thấp (`CameraGrabber`)
- **Đối với Video tải lên:**
  - Thay vì gửi 1 request HTTP cho từng frame đơn lẻ (gây overhead mạng lớn), backend gom `CHUNK_FRAMES = 4` frame mỗi lần gọi `/sessions/{id}/next` và chạy **batch inference** 1 lần qua `model.predict(frames)`.
  - Phía Frontend (`page.tsx`) dùng `Promise.all([readChunk(), displayChunk(chunk)])`: trong khi giao diện đang lần lượt hiển thị 4 frame của nhóm hiện tại (với độ trễ giữa các frame `interval = max(1000 / source_fps, min(250, elapsed / frames.length))`), Server Action chạy song song để lấy sẵn nhóm 4 frame kế tiếp. Do chỉ đọc trước đúng 1 nhóm, thứ tự liên tục của ByteTrack vẫn được bảo toàn tuyệt đối.
- **Đối với Camera RTSP (giảm thiểu độ trễ tích tụ):**
  - Nếu chỉ gọi `capture.read()` theo nhịp xử lý AI, bộ đệm FIFO của OpenCV/FFmpeg sẽ dồn ứ frame cũ (gây trễ tới hàng phút, đặc biệt khi dừng vẽ ROI).
  - Hệ thống khắc phục bằng 3 lớp:
    1. Đặt biến môi trường `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000"` trong `config.py` (trước khi import `cv2`) và `CAP_PROP_BUFFERSIZE = 1`.
    2. Khởi chạy luồng nền **`CameraGrabber`** liên tục gọi `capture.read()` để xả bộ đệm và **luôn ghi đè giữ đúng 1 khung hình mới nhất** (`_latest_frame`, kèm bộ đếm thứ tự `_frame_seq` và `threading.Condition`). Khi `next_frames()` yêu cầu khung hình, `get_latest()` trả ngay khung hình live mới nhất và bỏ qua toàn bộ khung hình cũ chưa kịp xử lý.
    3. Phía Frontend bỏ `setTimeout` nghỉ giữa các frame khi `chunk.frames.length === 1` để hiển thị kết quả camera ngay lập tức.

### 5.5. Cơ chế giới hạn thời gian chạy video chính xác theo khung hình
- Khi người dùng nhập `Phút` và `Giây` (quy đổi thành `max_duration_sec > 0`):
  $$\text{max\_frames} = \max\bigl(1,\ \text{round}(\text{max\_duration\_sec} \times \text{source\_fps})\bigr)$$
  $$\text{effective\_total} = \min(\text{raw\_total},\ \text{max\_frames})$$
- **Tại sao tính theo `source_fps` thay vì đồng hồ thực (`setTimeout`)?**
  - Nếu dùng đồng hồ thực 10 giây, model nhanh sẽ xử lý được nhiều frame hơn model chậm → hai model không chạy trên cùng một đoạn video, không thể so sánh số xe hay hiệu năng công bằng.
  - Khi quy đổi sang `max_frames`, mọi model (`YOLOv5nu`, `YOLOv8n`, `YOLO11n`, `YOLO11n Extra`) đều xử lý **chính xác cùng một tập khung hình** (ví dụ đúng 1.500 frame của 1 phút đầu video 25 FPS). Nếu video thực tế ngắn hơn giới hạn đặt, vòng đọc gặp EOF trước và tự động dừng gọn gàng (`done = True`).

### 5.6. Lưu trữ FIFO 10 Record & Công thức so sánh hiệu năng
- **Cấu trúc hàng đợi FIFO (`MAX_RECORDS = 10`):**
  - Mỗi khi hoàn tất phân tích ảnh, video chạy hết/chạm giới hạn thời gian, hoặc bấm **Kết thúc** (khi đã xử lý ít nhất 1 frame), hệ thống tính giá trị **trung bình toàn phiên** từ `SessionMetrics`:
    - $\text{avgInferenceMs} = \frac{\sum \text{inference\_ms}}{N}$
    - $\text{avgProcessingFps} = \frac{\sum \text{processing\_fps}}{N}$
    - $\text{avgDetections} = \frac{\sum \text{detections}}{N}$
  - Bản ghi mới được thêm vào cuối danh sách; nếu độ dài vượt `10`, cắt bỏ phần tử đầu tiên (`next.slice(next.length - 10)`).
- **Công thức so sánh với lượt liền trước ($P$ là giá trị lượt trước, $C$ là giá trị lượt hiện tại):**
  - Với chỉ số **nhỏ hơn là tốt hơn** (`avgInferenceMs` — thời gian suy luận YOLO tính bằng ms):
    $$\Delta\% = \frac{P - C}{P} \times 100\%$$
  - Với chỉ số **lớn hơn là tốt hơn** (`avgProcessingFps`, `avgDetections`, `totalVehicles`):
    $$\Delta\% = \frac{C - P}{P} \times 100\%$$
  - **Quy tắc hiển thị:**
    - $\Delta\% > 0$ (tốt hơn): màu xanh lá (`text-primary`) + mũi tên lên (`↑`) + `+{Δ}%`.
    - $\Delta\% < 0$ (kém hơn): màu đỏ (`text-destructive`) + mũi tên xuống (`↓`) + `-{|Δ|}%`.
    - $|\Delta\%| < 0.05$: hiển thị `0%` màu trung tính.
    - Lượt đầu tiên trong bảng được gắn nhãn **Mốc** làm cơ sở cho lượt tiếp theo.

---

## 6. Chi tiết Backend (`vision-engine`)

### 6.1. Cấu hình hệ thống — [config.py](file:///d:/.Projects/Traffic-Analysis/vision-engine/config.py)
| Hằng số / Hàm | Giá trị mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `COCO_VEHICLE_CLASSES` | `{1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` | Bảng ánh xạ 5 lớp phương tiện chuẩn COCO cho `YOLOv5nu`, `YOLOv8n`, `YOLO11n`. |
| `EXTRA_VEHICLE_CLASSES` | `{0..7}` (5 lớp gốc + `ambulance`, `van`, `taxi`) | Bảng ánh xạ 8 lớp cho mô hình tự huấn luyện `YOLO11n Extra`. |
| `VEHICLE_COLORS` | Dict 8 màu BGR theo tên lớp | Bảng màu chuẩn vẽ khung OpenCV, đồng bộ mã Hex với thanh thống kê bên Frontend. |
| `AVAILABLE_MODELS` | `yolov5nu`, `yolov8n`, `yolo11n`, `yolo11n_extra` | Danh sách trắng 4 mô hình được phép chuyển đổi (kèm `filename`, `classes`, `extra`). |
| `DEFAULT_MODEL_ID` | `"yolov8n"` | Mô hình nạp mặc định khi khởi động service. |
| `WEIGHTS_DIR` | `vision-engine/weights` | Thư mục lưu các file trọng số `.pt` (trong đó `yolo11n_extra.pt` được theo dõi trong Git). |
| `MAX_UPLOAD` | `50 * 1024 * 1024` (50 MB) | Giới hạn dung lượng ảnh/video tải lên. |
| `CHUNK_FRAMES` | `4` | Số frame xử lý mỗi batch cho video. |
| `SESSION_TTL` | `900` giây (15 phút) | Thời gian hết hạn phiên không có truy cập. |
| `MAX_SESSIONS` | `4` | Số phiên video/camera tối đa mở cùng lúc. |
| `INPUT_SIZE` | `640` px | Kích thước ảnh đầu vào của mạng YOLO. |
| `CONFIDENCE` | `0.25` | Ngưỡng tin cậy tối thiểu để nhận diện. |
| `MAX_FRAME_SIZE` | `1280` px | Giới hạn cạnh dài tối đa của khung hình sau resize để giảm kích thước Base64. |
| `JPEG_QUALITY` / `VIDEO_JPEG_QUALITY` | `82` / `70` | Chất lượng nén JPEG cho ảnh tĩnh và khung hình video. |
| `OPENCV_FFMPEG_CAPTURE_OPTIONS` | `rtsp_transport;tcp\|fflags;nobuffer\|flags;low_delay\|max_delay;500000` | Biến môi trường FFmpeg giảm bộ đệm nội bộ khi đọc luồng RTSP (đặt trước khi nạp `cv2`). |
| `resolve_model_path(model_id)` | Trả về `Path` | Trả đường dẫn thống nhất trong thư mục `vision-engine/weights/` cho toàn bộ các file trọng số `.pt`. |

### 6.2. Quản lý lỗi lõi — [core/__init__.py](file:///d:/.Projects/Traffic-Analysis/vision-engine/core/__init__.py)
- `ProcessingError(message: str, status_code: int = 400)`: Ngoại lệ dùng chung cho tầng `core/`, giúp tách biệt logic AI khỏi FastAPI; `main.py` bắt ngoại lệ này và chuyển thành HTTP `JSONResponse({"detail": message})`.

### 6.3. Bộ nhận diện & chuyển đổi mô hình — [core/detector.py](file:///d:/.Projects/Traffic-Analysis/vision-engine/core/detector.py)
| Thành phần / Hàm | Chức năng chi tiết |
| :--- | :--- |
| `processing_lock` | Khóa `threading.Lock()` bảo vệ toàn bộ thao tác nạp/đổi model và chạy suy luận để không xảy ra xung đột đồng thời trên GPU/CPU. |
| `active_class_map` | Bảng ánh xạ lớp đang kích hoạt (`COCO_VEHICLE_CLASSES` hoặc `EXTRA_VEHICLE_CLASSES`) cập nhật đồng bộ mỗi khi đổi model. |
| `get_model_info()` | Trả bản sao dictionary thông tin model hiện tại (`id`, `name`, `parameters`, `device`, `input_size`, `confidence`, `classes`, `vehicle_keys`, `extra`, `available_models`). |
| `_load_model(model_id)` | Kiểm tra `model_id` (trả `404` rõ ràng nếu chọn `yolo11n_extra` mà thiếu file trọng số), nạp `YOLO(weight_path)` lên `device`, chạy warm-up 1 frame `640×640`, cập nhật `model`, `active_class_map` và `model_info`. |
| `switch_model(model_id)` | Giữ `processing_lock`, bỏ qua nếu đang dùng đúng model; ngược lại giải phóng model cũ (`del` + `gc.collect()` + `torch.cuda.empty_cache()`), gọi `_load_model(model_id)`. Nếu lỗi sẽ tự **rollback** nạp lại model cũ. |
| `resize_frame(frame)` | Giữ nguyên tỉ lệ khung hình, thu nhỏ nếu cạnh lớn hơn `MAX_FRAME_SIZE = 1280`. |
| `encode_frame(frame, quality)` | Mã hóa ma trận OpenCV BGR sang JPEG rồi chuyển thành chuỗi `data:image/jpeg;base64,...`. |
| `_place_label_rect()` / `_draw_label()` | Vẽ nhãn nền đặc đồng màu khung (tự chọn chữ đen/trắng theo độ sáng luminance) và tự dời vị trí hộp nhãn để không đè chữ khi các phương tiện đứng sát nhau. |
| `annotate_frame(frame, prediction, options, tracker)` | Gọi `track_and_count(..., class_map=active_class_map)`, vẽ hình chữ nhật bbox, tâm phương tiện (xanh ngọc nếu nằm trong ROI) và nhãn `#ID class score%`, sau đó đóng gói JSON trả về. |
| `analyze_frames(frames, options, tracker)` | Đo thời gian tổng `perf_counter()`, resize tất cả frame, chạy `model.predict(frames, classes=list(active_class_map), agnostic_nms=True)` theo batch, gọi `annotate_frame()` tuần tự cho từng frame, tính `processing_fps = len(frames) / elapsed`. |
| `analyze_image(data, roi)` | Kiểm tra dung lượng, giải mã ảnh từ bytes (`cv2.imdecode`), chạy `analyze_frames()` trong `processing_lock` với `tracking=False`. |

### 6.4. Theo dõi & Đếm phương tiện — [core/tracker.py](file:///d:/.Projects/Traffic-Analysis/vision-engine/core/tracker.py)
| Thành phần / Hàm | Chức năng chi tiết |
| :--- | :--- |
| `ROI` (Pydantic `BaseModel`) | Validate 4 tọa độ `x1, y1, x2, y2 ∈ [0, 1]` và đảm bảo `x1 < x2`, `y1 < y2`. |
| `AnalysisOptions` (Pydantic `BaseModel`) | Chứa `roi: ROI | None` và `tracking: bool`. |
| `VehicleTracker` (dataclass) | Trạng thái riêng của mỗi phiên: `byte_tracker`, `counts` (đủ 8 khóa phương tiện), `counted_classes` (`track_id -> class_name`), `track_class_votes` (`track_id -> {class_name: sum_score}`), `previous_centers`. |
| `new_tracker()` | Nạp cấu hình chuẩn `bytetrack.yaml` của Ultralytics và khởi tạo `BYTETracker`. |
| `pixel_roi(roi, width, height)` | Đổi ROI chuẩn hóa `[0, 1]` sang tọa độ pixel `(left, top, right, bottom)` (hoặc toàn khung nếu `roi is None`). |
| `center_crosses_roi(center, previous, rectangle)` | Kiểm tra tâm nằm trong ROI hoặc đoạn `previous → center` cắt ROI qua `cv2.clipLine`. |
| `track_and_count(boxes, frame, options, state, class_map)` | Cập nhật ByteTrack (nếu bật) hoặc dùng trực tiếp detection thô; ánh xạ lớp theo `class_map`, bỏ phiếu lớp ổn định theo trọng số tin cậy, kiểm tra ROI, cập nhật hồi tố `counted_classes` và trả `(vehicles, counts.copy())`. |

### 6.5. Quản lý phiên Video & RTSP — [core/stream_reader.py](file:///d:/.Projects/Traffic-Analysis/vision-engine/core/stream_reader.py)
| Thành phần / Hàm | Chức năng chi tiết |
| :--- | :--- |
| `CameraGrabber` (class) | Luồng nền daemon (`rtsp-grabber`) độc quyền mở, đọc và giải phóng `cv2.VideoCapture` cho luồng RTSP với `CAP_PROP_BUFFERSIZE = 1` và timeout 5 giây. Cung cấp `wait_first_frame(timeout=7.0)` để lấy ảnh xem trước, `get_latest(last_seq, timeout=5.0)` để luôn trả frame mới nhất (không xử lý trùng frame), và `stop()` để dừng an toàn. |
| `VideoSession` (dataclass) | Lưu `options`, `capture` (cho video), `camera_grabber` & `last_camera_seq` (cho RTSP), `camera`, `temp_path`, `tracker`, `frame_index`, `total_frames`, `max_frames`, `source_fps`, `pending_frame`, `last_access`. |
| `_unlink_temp()` / `uploading_paths` | Xóa file tạm an toàn trên Windows (thử lại 3 lần kèm `gc.collect()` khi OpenCV vừa nhả handle) và bảo vệ các file đang upload khỏi tác vụ quét nền. |
| `open_session(...)` | Tạo phiên video: kiểm tra `MAX_SESSIONS`, đọc frame đầu tiên, tính `max_frames` & `effective_total` từ `max_duration_sec`, sinh `session_id = uuid4().hex`, giữ `pending_frame` và trả ảnh preview. Tự giải phóng tài nguyên nếu xảy ra lỗi. |
| `open_video(source, filename, options, max_duration_sec)` | Kiểm tra đuôi file hợp lệ, ghi stream từng 1 MB ra `NamedTemporaryFile` trong `temp_uploads/` (tránh tốn RAM), kiểm tra quá 50 MB, mở `cv2.VideoCapture`. |
| `open_camera(url, options)` | Kiểm tra scheme `rtsp://` hoặc `rtsps://`, khởi chạy `CameraGrabber(url)` **bên ngoài `processing_lock`** (không làm treo các phiên khác khi đang kết nối mạng), chờ frame đầu qua `wait_first_frame()` rồi đăng ký phiên `VideoSession`. |
| `next_frames(session_id, options)` | Cập nhật `last_access`; reset `VehicleTracker` nếu `options` thay đổi. Với **camera**: lấy thẳng 1 frame live mới nhất qua `camera_grabber.get_latest(last_camera_seq)`. Với **video**: tính số frame còn được phép đọc theo `max_frames`, đọc tối đa `CHUNK_FRAMES`, peek trước 1 frame để nhận diện chính xác EOF. Cuối cùng gọi `analyze_frames()` và trả frame cuối kèm `earlier_frames`. Tự đóng phiên khi `done=True` hoặc có lỗi. |
| `close_session` / `stop_session` / `close_all_sessions` | Gọi `camera_grabber.stop()` (nếu là camera), giải phóng `VideoCapture` (nếu là video), xóa file video tạm qua `_unlink_temp()` và quét sạch file mồ côi. |
| `cleanup_orphaned_uploads` / `cleanup_expired_sessions` / `cleanup_loop` | Quét dọn file mồ côi trong `temp_uploads/` ngay khi khởi động, định kỳ mỗi 30 giây cùng các phiên quá `SESSION_TTL` (15 phút), và khi tắt ứng dụng. |

### 6.6. REST API Endpoints — [main.py](file:///d:/.Projects/Traffic-Analysis/vision-engine/main.py)
| Method | Endpoint | Đầu vào | Đầu ra / Mục đích |
| :---: | :--- | :--- | :--- |
| `GET` | `/` | — | Kiểm tra nhanh service đang chạy và tên model hiện tại. |
| `GET` | `/health` | — | Trả `ModelInfo` đầy đủ (kèm `extra`, `vehicle_keys`, `available_models`) cho Frontend. |
| `POST` | `/model` | JSON `{ "model_id": "yolov5nu" \| "yolov8n" \| "yolo11n" \| "yolo11n_extra" }` | Đổi mô hình YOLO đang active và trả `ModelInfo` mới. |
| `POST` | `/process-image` | Multipart `file`, `roi` (JSON string) | Phân tích 1 ảnh tĩnh, trả `AnalysisResult` (`done: true`). |
| `POST` | `/sessions/video` | Multipart `file`, `roi`, `tracking`, `max_duration_sec` (tùy chọn) | Tạo phiên video, trả `session_id` + frame preview đầu tiên. |
| `POST` | `/sessions/camera` | JSON `{ url, roi, tracking }` | Kết nối camera RTSP, trả `session_id` + frame preview đầu tiên. |
| `POST` | `/sessions/{session_id}/next` | JSON `{ roi, tracking }` | Xử lý nhóm frame tiếp theo, trả `VideoChunk` (`earlier_frames` + frame cuối). |
| `DELETE` | `/sessions/{session_id}` | Path `session_id` | Kết thúc phiên, giải phóng capture và xóa file tạm. |

---

## 7. Chi tiết Frontend (`traffic-analysis-app`)

### 7.1. Kiểu dữ liệu dùng chung — [src/lib/traffic.ts](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/lib/traffic.ts)
- Định nghĩa các kiểu: `SourceType`, `ROI`, `AnalysisOptions`, `VehicleCounts`, `ModelOption`, `ModelInfo`, `AnalysisResult`, `VideoChunk`, `ActionResult<T>`, `RunRecord`.
- Hằng số: `EMPTY_COUNTS`, `DEFAULT_MODELS`, `MAX_UPLOAD_BYTES` (50 MB), `MAX_RECORDS` (10).

### 7.2. Bộ nhớ tạm lịch sử FIFO — [src/lib/records-store.ts](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/lib/records-store.ts)
Thiết kế theo chuẩn **React 19 `useSyncExternalStore`** (tránh lỗi hydration SSR và tuân thủ luật ESLint `react-hooks/set-state-in-effect`):
- `subscribeRecords(listener)`: Đăng ký listener cho cập nhật nội bộ và sự kiện `window.addEventListener("storage")` để đồng bộ đa tab.
- `getRecordsSnapshot()` / `getServerRecordsSnapshot()`: Đọc có cache từ `localStorage` (`traffic-vision-run-records-v1`), trả mảng rỗng ổn định khi SSR.
- `appendRunRecord(record)`: Tự tăng `runNumber`, thêm vào cuối mảng, cắt theo quy tắc **FIFO tối đa 10 phần tử**, ghi `localStorage` (có fallback RAM nếu trình duyệt chặn storage) và phát thông báo cập nhật UI.
- `clearRunRecords()`: Xóa sạch lịch sử trên RAM và `localStorage`.

### 7.3. Tầng Server Actions — [src/actions/traffic.ts](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/actions/traffic.ts)
Chạy hoàn toàn trên máy chủ Next.js (`"use server"`), đọc `process.env.VISION_ENGINE_URL` và thực hiện kiểm tra hợp lệ trước khi gọi FastAPI (`timeout = 90s`, `cache: "no-store"`):
- **Hàm kiểm tra đầu vào:** `checkOptions()`, `readOptions()`, `readFile()` (kiểm tra MIME type & giới hạn 50 MB), `checkSessionId()` (regex `^[a-f0-9]{32}$`), `callVisionEngine<T>()`.
- **6 Server Actions:**
  1. `getServiceStatusAction()` → `GET /health`
  2. `switchModelAction(modelId)` → `POST /model`
  3. `processImageAction(form)` → `POST /process-image`
  4. `openSourceAction(form)` → `POST /sessions/video` (kèm `max_duration_sec`) hoặc `POST /sessions/camera`
  5. `processVideoChunkAction(id, options)` → `POST /sessions/{id}/next`
  6. `stopSessionAction(id)` → `DELETE /sessions/{id}`

### 7.4. Điều phối trạng thái & Giao diện chính — [src/app/page.tsx](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/app/page.tsx)
- **Các hàm xử lý chính:**
  - `handleSwitchModel(modelId)`: Gọi `switchModelAction`, khóa tạm các nút điều khiển trong lúc nạp model mới.
  - `chooseFile(selected)`: Kiểm tra kích thước/định dạng ngay phía client; với ảnh tạo `ObjectURL` xem trước; với video tạo phần tử `<video>` cục bộ ẩn để trích khung hình đầu tiên vẽ ra `<canvas>` làm thumbnail xem trước (không tốn băng thông upload cho đến khi bấm Bắt đầu).
  - `changeROI(box)`: Cập nhật ROI, reset bộ đếm hiển thị và reset `sessionMetrics` nếu đang trong phiên để không trộn số liệu của 2 ROI khác nhau.
  - `startAnalysis()`: Đóng gói `FormData` (kèm `max_duration_sec` cho video), gọi Server Action tương ứng. Với ảnh sẽ lưu ngay 1 `RunRecord`; với video tự động chạy vòng lặp prefetch; với camera dừng ở frame xem trước để người dùng vẽ ROI rồi bấm **Tiếp tục**.
  - `stopAnalysis()`: Dừng vòng lặp, gọi `commitSessionRecord()` (nếu đã có ít nhất 1 frame được suy luận) và gửi `stopSessionAction` để backend dọn tài nguyên.
  - `startSessionMetrics()` / `recordFrameSample()` / `commitSessionRecord()`: Cộng dồn các chỉ số toàn phiên trong `useRef` (không gây re-render dư thừa ở từng frame) rồi tính trung bình lưu vào `records-store.ts`.

### 7.5. Các component chức năng
| File component | Vai trò & Đặc điểm kỹ thuật |
| :--- | :--- |
| [frame-canvas.tsx](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/components/frame-canvas.tsx) | Vẽ khung hình ở độ phân giải gốc lên `<canvas>` và co giãn bằng CSS (`max-h-full max-w-full`). Dùng Pointer Events (`setPointerCapture`) cho thao tác kéo vẽ ROI mượt trên cả chuột và cảm ứng, lọc thao tác nhấp nhầm (`width > 1% && height > 1%`). Khi chưa có nguồn hiển thị shadcn `Empty` có nút chọn tệp trực tiếp. |
| [source-toolbar.tsx](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/components/source-toolbar.tsx) | Thanh nguồn & điều khiển đặt trên cùng: `Tabs` chọn nguồn (`Ảnh / Video / Camera RTSP`), `InputGroup` chọn tệp hoặc nhập URL RTSP, dropdown `Select` chọn 4 mô hình YOLO (`YOLOv5nu / YOLOv8n / YOLO11n / YOLO11n Extra`), 2 ô nhập giới hạn thời gian video (`Phút : Giây`, tự làm sạch ký tự số và giới hạn giây `0–59`), `Switch` bật/tắt ByteTrack, và `ButtonGroup` điều khiển (`Kết thúc / Tạm dừng / Bắt đầu`). |
| [vehicle-stats-panel.tsx](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/components/vehicle-stats-panel.tsx) | Cột bên trái: hiển thị tổng số phương tiện, badge chế độ đếm (`Cộng dồn` / `Theo frame`) và danh sách loại xe động theo `showExtra` (5 lớp COCO gốc hoặc 8 lớp khi chọn `YOLO11n Extra`), dùng `ItemGroup` + `Progress` và vệt màu cạnh trái khớp chính xác màu khung OpenCV. |
| [model-specs-panel.tsx](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/components/model-specs-panel.tsx) | Cột bên phải: hiển thị bảng 11 thông số thực từ Vision Engine (`Mô hình`, `Số tham số`, `Thiết bị`, `Đầu vào YOLO`, `Ngưỡng tin cậy`, `Tracker`, `Độ phân giải`, `Thời gian YOLO`, `Tốc độ xử lý AI`, `FPS nguồn`, `Xe / khung hình`) bằng shadcn `Table` + `Skeleton` lúc đang kiểm tra kết nối. |
| [records-panel.tsx](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/components/records-panel.tsx) | Dải phía dưới toàn chiều rộng: hiển thị bảng lịch sử FIFO (`records.length/10`) kèm component `DeltaIndicator` so sánh từng chỉ số với lượt trước (`↑ +%` màu xanh, `↓ -%` màu đỏ), tự động ẩn/hiện 3 cột Extra theo mô hình đang chọn hoặc dữ liệu đã ghi, kèm nút **Xóa tất cả**. |

---

## 8. Hệ thống giao diện & Design System

- **Bố cục Workbench 1 màn hình + Khu vực lịch sử cuộn phía dưới:**
  - **Không dùng thanh header cố định** để tối đa hóa không gian quan sát cho khu vực phân tích.
  - **Màn hình đầu tiên (`lg:h-dvh`)**:
    - **SourceToolbar (trên cùng)**: Chọn nguồn (`Ảnh / Video / Camera RTSP`), chọn tệp hoặc nhập URL RTSP, dropdown `Select` chọn 4 mô hình YOLO (`YOLOv5nu / YOLOv8n / YOLO11n / YOLO11n Extra`) đặt ngay cạnh ô nhập media, đặt thời lượng video (`Phút : Giây`), công tắc `ByteTrack` và nhóm nút điều khiển (`Kết thúc / Tạm dừng / Bắt đầu`).
    - **Không gian chính 3 cột (`grid-cols-[276px_minmax(0,1fr)_268px]` → `xl:grid-cols-[296px_minmax(0,1fr)_288px]`):**
      - Trái: Thống kê phương tiện.
      - Giữa: Khung hình giám sát + thanh trạng thái ROI & tiến độ video.
      - Phải: Thông số mô hình.
  - **Khu vực phía dưới (cuộn chuột xuống để xem):** Bảng **Lịch sử so sánh hiệu năng** (`RecordsPanel`) hiển thị trọn vẹn tối đa 10 lượt FIFO mà không chèn ép chiều cao của khung hình giám sát phía trên.
  - Trên màn hình nhỏ (`< lg`), tự động chuyển sang cuộn dọc và đẩy khung hình giám sát lên đầu (`order-1`).
- **Hệ màu & Token ([globals.css](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/src/app/globals.css)):**
  - Sử dụng không gian màu **OKLCH** chuẩn của Tailwind v4 & shadcn/ui, màu `--primary` tông **xanh lá đậm** (`oklch(0.495 0.148 152)` ở light mode, `oklch(0.648 0.165 150)` ở dark mode) đồng bộ với `--ring`, `--accent`, `--accent-foreground` và vùng vẽ ROI trên canvas.
  - `--radius: 0.375rem` tạo hình khối sắc nét, tối ưu cho công cụ kỹ thuật giám sát.
  - 100% thành phần UI sử dụng trực tiếp hệ component chuẩn của shadcn/ui (`base-luma` trên `@base-ui/react`), không pha màu cứng Tailwind trong JSX.

---

## 9. Quản lý tài nguyên, Bảo mật & Xử lý ngoại lệ

1. **Ẩn địa chỉ Vision Engine:** Biến `VISION_ENGINE_URL` không có tiền tố `NEXT_PUBLIC_`, chỉ tồn tại trên server Next.js.
2. **Kiểm tra dữ liệu đa lớp (Defense in Depth):**
   - Dung lượng file (≤ 50 MB) và định dạng file được kiểm tra ở cả **trình duyệt**, **Next.js Server Action**, cấu hình `serverActions.bodySizeLimit: "64mb"` trong [next.config.ts](file:///d:/.Projects/Traffic-Analysis/traffic-analysis-app/next.config.ts) và **FastAPI** (đọc stream từng 1 MB).
   - `session_id` được kiểm tra chặt theo regex `^[a-f0-9]{32}$`.
   - `model_id` chỉ chấp nhận các mã khai báo trong `AVAILABLE_MODELS` (không cho phép truyền đường dẫn file tùy ý).
   - URL camera chỉ cho phép giao thức `rtsp://` hoặc `rtsps://` có `hostname` hợp lệ.
3. **Chống rò rỉ tài nguyên (Memory / File / GPU Leak):**
   - `URL.revokeObjectURL()` được gọi mỗi khi đổi file, đổi nguồn hoặc unmount component.
   - Phần tử `<video>` xem trước được hủy sự kiện và reset `src` ngay sau khi trích thumbnail.
   - Video upload tạm trong `temp_uploads/` luôn bị xóa an toàn qua `_unlink_temp()` (thử lại ngắn khi Windows/OpenCV vừa nhả file handle) trong `close_session()`, khối `except`, tác vụ quét file mồ côi lúc khởi động / định kỳ mỗi 30 giây (bảo vệ file đang ghi qua `uploading_paths`) và khi `lifespan` của FastAPI tắt.
   - Với phiên RTSP, `CameraGrabber` tự mở, đọc và gọi `capture.release()` trong khối `finally` trên **cùng một luồng daemon**, dừng sạch qua `_stop_event` để tránh lỗi truy cập đa luồng vào đối tượng OpenCV/FFmpeg C++.
   - Chuyển đổi model chủ động gọi `gc.collect()` và `torch.cuda.empty_cache()`.
4. **Tránh Race Condition:**
   - Phía Frontend dùng `selection.current` (bộ đếm thế hệ chọn file) và `activeSession.current` để loại bỏ phản hồi cũ đến trễ sau khi người dùng đã dừng hoặc đổi tệp.
   - Phía Backend dùng `processing_lock` đảm bảo không chạy suy luận đồng thời khi đang đổi mô hình hoặc đóng phiên.

---

## 10. Hướng dẫn cài đặt, vận hành & Quy trình so sánh mô hình

### 10.1. Yêu cầu môi trường
- **Node.js** `>= 20.9` kèm `npm`
- **Python** `3.12`
- Kết nối Internet ở lần chạy đầu (hoặc lần đầu chuyển sang `YOLOv5nu` / `YOLO11n`) để Ultralytics tải 3 file trọng số COCO `.pt` vào `vision-engine/weights/`; riêng `yolo11n_extra.pt` đã được lưu sẵn trong repository (qua ngoại lệ `!vision-engine/weights/yolo11n_extra.pt` trong `.gitignore`).

### 10.2. Cài đặt & Cấu hình (PowerShell trên Windows)
```powershell
# 1. Cài đặt Backend AI
cd vision-engine
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Cài đặt Frontend Web
cd ..\traffic-analysis-app
npm install
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
```

### 10.3. Khởi chạy hệ thống (mở 2 cửa sổ PowerShell)
- **Cửa sổ 1 — Vision Engine (`http://127.0.0.1:8000`):**
  ```powershell
  cd vision-engine
  .\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
  ```
- **Cửa sổ 2 — Giao diện Web (`http://localhost:3000`):**
  ```powershell
  cd traffic-analysis-app
  npm run dev
  ```

### 10.4. Quy trình chuẩn để so sánh hiệu năng 4 phiên bản (`YOLOv5nu` · `YOLOv8n` · `YOLO11n` · `YOLO11n Extra`)
1. Chuyển sang tab **Video**, chọn 1 video giao thông mẫu (tối đa 50 MB).
2. Nhập giới hạn thời gian chạy (ví dụ `01 ph : 00 giây`), vẽ cố định 1 vùng **ROI** (hoặc để toàn khung) và giữ nguyên trạng thái **ByteTrack**.
3. Chọn mô hình **`YOLOv5nu`** trên thanh công cụ → bấm **Bắt đầu** → chờ tự dừng khi đủ thời lượng (hệ thống tự ghi **Lượt #1 — Mốc**).
4. Lần lượt chuyển sang **`YOLOv8n`**, **`YOLO11n`** và **`YOLO11n Extra`** (giữ nguyên video, ROI và thời lượng) → bấm **Phân tích lại** → hệ thống tự ghi các lượt kế tiếp và tính chênh lệch `%` so với lượt liền trước.
5. Cuộn xuống bảng **Lịch sử so sánh hiệu năng** phía dưới để đối chiếu FPS, thời gian suy luận (ms), tổng lượt xe và chi tiết 5 lớp cơ bản / 3 lớp mở rộng (Cứu thương, Xe van, Taxi).

### 10.5. Kiểm thử nhanh luồng Camera RTSP cục bộ (bằng Docker)
```powershell
# Cửa sổ 1 — Chạy RTSP Server (MediaMTX)
docker run --rm --name rtsp-server -p 8554:8554 bluenviron/mediamtx:latest

# Cửa sổ 2 — Phát lặp video mẫu lên luồng RTSP
docker run --rm -v "D:\videos:/videos" jrottenberg/ffmpeg:6-alpine `
  -re -stream_loop -1 -i /videos/traffic.mp4 `
  -c copy -f rtsp -rtsp_transport tcp rtsp://host.docker.internal:8554/traffic
```
Sau đó dán `rtsp://127.0.0.1:8554/traffic` vào tab **Camera RTSP**, bấm **Kết nối camera**, vẽ ROI (nếu cần) rồi bấm **Tiếp tục**.

---

## 11. Hạn chế hiện tại & Hướng phát triển

### Hạn chế hiện tại
- **Đánh đổi giữa 3 mô hình COCO 5 lớp và `YOLO11n Extra` 8 lớp:** 3 bản COCO gốc có độ phủ (recall) rất cao trên 5 lớp cơ bản (kể cả xe nhỏ ở xa, góc camera cao) nhưng không có nhãn xe cứu thương, xe van, taxi. Ngược lại, `YOLO11n Extra` mở rộng thêm được 3 lớp mới với tốc độ đơn mô hình tương đương, nhưng do tập huấn luyện Open Images V7 (~5.000–6.000 ảnh, chủ yếu góc ngang tầm mắt) nhỏ hơn COCO 2017 (~118.287 ảnh) nên độ nhạy trên 5 lớp cơ bản và xe ở xa thấp hơn đáng kể.
- **Đặc thù giao thông Việt Nam:** Chưa tinh chỉnh riêng trên dữ liệu đường phố Việt Nam (mật độ xe máy dày đặc, xe ba gác, xe đạp điện, điều kiện ban đêm/mưa lớn).
- **Truyền khung hình bằng HTTP + JPEG Base64:** Phù hợp cho bài toán đồ án và chạy cục bộ, nhưng tốn băng thông hơn so với WebRTC / MJPEG stream khi mở rộng nhiều camera cùng lúc.
- **Chỉ hỗ trợ ROI hình chữ nhật:** Chưa vẽ được đa giác (polygon) hoặc vạch đếm định hướng 2 chiều (Đi vào / Đi ra).
- **Lưu trữ tạm phía trình duyệt:** Lịch sử 10 record lưu trong `localStorage`, chưa có cơ sở dữ liệu lâu dài hay tính năng xuất file CSV/Excel.

### Hướng phát triển mở rộng
1. **Gộp dữ liệu 5 lớp COCO 2017 + ảnh giao thông Việt Nam vào tập huấn luyện 8 lớp** (và thử nghiệm cỡ lớn hơn như `YOLO11s`) để kéo độ chính xác 5 lớp cơ bản của bản 8 lớp lên ngang bằng COCO trong khi vẫn giữ vững 3 lớp mở rộng.
2. **Đếm lưu lượng hai chiều & ước lượng vận tốc** bằng vạch đếm (Line Crossing) hoặc vùng đa giác ROI kết hợp hiệu chuẩn phối cảnh (Homography).
3. **Xuất dữ liệu báo cáo (CSV / JSON / Biểu đồ)** trực tiếp từ bảng lịch sử so sánh để phục vụ phân tích thống kê.
4. **Nâng cấp truyền phát luồng trực tiếp (WebSocket / WebRTC)** và tích hợp cơ sở dữ liệu (SQLite / PostgreSQL) để lưu lịch sử lưu lượng theo khung giờ.
5. **Tối ưu tăng tốc suy luận** bằng xuất mô hình sang định dạng **ONNX Runtime** hoặc **TensorRT** khi triển khai trên thiết bị biên (Jetson / GPU chuyên dụng).
