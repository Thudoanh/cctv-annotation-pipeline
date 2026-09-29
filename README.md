# CCTV Annotation Pipeline

Khung nền tảng theo cấu hình để xây dựng bộ dữ liệu phát hiện đối tượng CCTV được con người xác thực. Repository này chỉ phụ trách quy trình tạo bộ dữ liệu annotation; không thu thập video và không huấn luyện detector.

## Trách nhiệm của các repository

| Repository | Trách nhiệm |
| --- | --- |
| `data-acquisition` | Thu thập, tải xuống và cắt video CCTV. |
| `cctv-annotation-pipeline` | Lấy mẫu frame, tạo nhãn sơ bộ, điều phối annotation/review và xuất bộ dữ liệu. |
| `area-violation-detection` | Detector, tracking, ROI/violation logic, huấn luyện, đánh giá và suy luận. |

## Pipeline mục tiêu

Khoảng 960 CCTV clip đi qua quy trình:

`Hugging Face → clip manifest → lấy mẫu → trích xuất frame → YOLO pre-annotation → hiệu chỉnh trên Roboflow → review → export → validation → Hugging Face → fine-tune detector`

Kết quả YOLO chỉ là gợi ý, không bao giờ là ground truth. Mọi record phải được con người hiệu chỉnh và review trước khi được phê duyệt.

## Phạm vi hiện tại: pipeline orchestration

Repository cung cấp stage độc lập P1–P5, checkpoint P6 do con người xác nhận, và stage finalize P7–P9. Pipeline không tự động đánh dấu human review hoàn tất và không dùng pre-annotation local thay cho annotation đã review.

## Cài đặt

Yêu cầu Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Chỉ copy `.env.example` thành `.env` khi phase sau cần kết nối dịch vụ bên ngoài. Secret chỉ được đọc qua `HF_TOKEN` và `ROBOFLOW_API_KEY`; không commit các giá trị này.

## Cấu hình

Mọi giá trị vận hành mặc định nằm trong `configs/`. Cụ thể: nhãn lớp ở `configs/classes.yaml`, lấy mẫu ở `configs/sampling.yaml`, và định danh dịch vụ ngoài ở `configs/huggingface.yaml` cùng `configs/roboflow.yaml`. Library code không được hard-code các giá trị này.

`configs/pipeline.yaml` là cấu hình runtime duy nhất cho CLI; nó chứa storage, Hugging Face, sampling, class list, YOLO, Roboflow và policy pipeline. Các file config nhỏ còn lại được giữ lại làm baseline/reference tương thích.

## Chạy pipeline

```bash
# Chỉ lập kế hoạch, không đọc/ghi artifact hay gọi network.
python -m cctv_annotation.pipeline run --dry-run --limit 5

# Chạy thử cô lập trên tối đa 5 clip. Artifact nằm ở outputs/runs/limit-5/.
python -m cctv_annotation.pipeline run --limit 5

# Chạy toàn bộ P1 → P5; kết thúc tại WAITING_FOR_HUMAN_REVIEW.
python -m cctv_annotation.pipeline run

# Resume các stage chưa hoàn thành; stage DONE có artifact hợp lệ sẽ được skip.
python -m cctv_annotation.pipeline resume

# Chạy một khoảng hoặc một stage. --force chỉ áp dụng cho stage được chọn.
python -m cctv_annotation.pipeline run --from P2 --to P4
python -m cctv_annotation.pipeline run --stage P2 --force

# Xem tiến độ và xác nhận checkpoint P6 sau khi annotation/review thật hoàn thành.
python -m cctv_annotation.pipeline status
python -m cctv_annotation.pipeline mark-review-complete --confirmed

# Đặt roboflow.approved_version và huggingface.dataset_version trong config trước khi finalize.
python -m cctv_annotation.pipeline finalize
```

## Trạng thái

Các trạng thái vòng đời chuẩn là `PENDING`, `PREANNOTATED`, `HUMAN_CORRECTED`, `REVIEWED`, `APPROVED` và `FAILED`. Xem [quy trình annotation](docs/annotation_workflow.md) để biết ý nghĩa chuyển trạng thái.

## Lưu ý vận hành

Để chạy thực tế, cài thêm dependency runtime: `pip install -e '.[dev,runtime]'`, cấu hình định danh repository/project thật và cung cấp `HF_TOKEN`, `ROBOFLOW_API_KEY`. Không chạy full 960 clip trước khi xác minh limited run. Xem [roadmap](docs/roadmap.md).
