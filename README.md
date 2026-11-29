# Traffic Vision

![Phiên bản ứng dụng 0.1.0](https://img.shields.io/badge/version-0.1.0-blue)

Traffic Vision là ứng dụng nhận diện và đếm phương tiện giao thông từ ảnh, video hoặc camera. Dự án dành cho sinh viên và người muốn thử nghiệm cách YOLO hỗ trợ thống kê lưu lượng xe trong một vùng quan sát.

## Tính năng nổi bật

- Chuyển đổi trực tiếp 4 phiên bản đơn mô hình YOLO: `YOLOv5nu`, `YOLOv8n`, `YOLO11n` (5 lớp COCO: xe đạp, ô tô, xe máy, xe buýt, xe tải) và `YOLO11n Extra` (8 lớp mở rộng thêm cứu thương, xe van, taxi).
- Giao diện động: chỉ mở rộng hiển thị 3 lớp xe mới khi chọn `YOLO11n Extra`; các mô hình COCO giữ gọn 5 lớp cơ bản kèm vệt màu đồng bộ với khung quét.
- Phân tích ảnh, video tải lên (có giới hạn thời lượng `Phút : Giây`) hoặc nguồn camera RTSP độ trễ thấp.
- Vẽ vùng đếm ROI trực tiếp trên khung xem trước, bật ByteTrack + bỏ phiếu nhãn ổn định để đếm cộng dồn mỗi ID một lần, và tự lưu lịch sử so sánh 10 lượt (FIFO).

## Công nghệ sử dụng

- **Giao diện web:** TypeScript, React 19, Next.js 16, Tailwind CSS v4 và shadcn/ui (`base-luma`).
- **Xử lý AI (Vision Engine):** Python 3.12, FastAPI, OpenCV, Ultralytics YOLO (`YOLOv5nu` / `YOLOv8n` / `YOLO11n` / `YOLO11n Extra`) và ByteTrack.
- **Dữ liệu:** Không cần cài cơ sở dữ liệu (lưu lịch sử FIFO trên trình duyệt).

## Hướng dẫn bắt đầu

Các lệnh dưới đây dùng PowerShell trên Windows.

### 1. Điều kiện tiên quyết

- Git, Node.js **20.9 trở lên** (kèm npm) và Python **3.12**.
- Kết nối Internet để cài thư viện và tải mô hình ở lần chạy đầu nếu máy chưa có `yolov8n.pt`.

### 2. Cài đặt

```powershell
git clone https://github.com/kientruong392/Traffic-Analysis.git
cd Traffic-Analysis

cd vision-engine
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

cd ../traffic-analysis-app
npm install
cd ..
```

### 3. Cấu hình

Từ thư mục gốc `Traffic-Analysis`, tạo file cấu hình cho giao diện web nếu bạn chưa có:

```powershell
if (-not (Test-Path traffic-analysis-app/.env.local)) {
    Copy-Item traffic-analysis-app/.env.example traffic-analysis-app/.env.local
}
```

Giá trị `VISION_ENGINE_URL=http://127.0.0.1:8000` trong `.env.local` trỏ đến Vision Engine chạy trên máy của bạn. Nếu đổi cổng Vision Engine, cập nhật giá trị này rồi khởi động lại giao diện web.

### 4. Chạy dự án

Mở hai cửa sổ PowerShell tại thư mục gốc `Traffic-Analysis` và giữ cả hai cửa sổ trong lúc sử dụng.

**Cửa sổ 1 – Vision Engine**

```powershell
cd vision-engine
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**Cửa sổ 2 – Giao diện web**

```powershell
cd traffic-analysis-app
npm run dev
```

Mở [http://localhost:3000](http://localhost:3000), chọn một ảnh hoặc video tối đa **50 MB**, vẽ vùng đếm nếu cần rồi bấm **Bắt đầu**. Nếu giao diện báo chưa kết nối được Vision Engine, kiểm tra cửa sổ 1 hoặc mở [trang kiểm tra Vision Engine](http://127.0.0.1:8000/health).
