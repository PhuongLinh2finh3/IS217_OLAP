# Data Mining – phiên bản mở rộng

Môn IS217.R11 – Kho dữ liệu và OLAP. Bản mở rộng giữ nguyên mã nguồn thực nghiệm ban đầu trong `project/` và bổ sung quy trình trích xuất trực tiếp từ kho dữ liệu, hai baseline tuyến tính, ứng dụng ước lượng cước và phân tích sai số đa chiều.

## Dữ liệu và phương pháp

- Nguồn: SQL Server, `Yellow_Trip_DW`, bảng `Fact_Trip` kết hợp `Dim_DateTime`; tháng 8/2026.
- Target `fare_without_tip = FareAmount + SurchargeAmount` (USD), không bao gồm tip.
- 3.151.453 dòng trích xuất; 2.307.405 dòng sau làm sạch. Giữ cước 0,01–500 USD, quãng đường 0,01–100 mile, 1–6 hành khách. Loại 59 dòng theo cước, 61 theo quãng đường và 843.928 theo số hành khách (theo thứ tự lọc trong lần chạy).
- `Weekday` nguồn lệch một ngày trên toàn bộ dữ liệu xuất; tính lại từ `PickupDate` (Monday=0, Sunday=6) ở file CSV riêng; không thay đổi SQL Server.
- Tám đặc trưng: trip_distance, PULocationID, DOLocationID, Hour, Weekday, PeakHour, RatecodeID, passenger_count. TripKey và PickupDate chỉ để đối chiếu, không đưa vào mô hình.
- Chia ngẫu nhiên seed 42: Train 1.661.331; Validation 184.593; Test 461.481. Chỉ dùng Train để xác định danh mục Native Category; mã mới ở Validation/Test được biểu diễn dưới dạng missing.
- So sánh năm cấu hình trên cùng tập Test; LightGBM sử dụng objective L2 và early stopping theo MAE trên Validation. Kết quả không phải đánh giá dự báo trên tháng tương lai.

## Kết quả lần chạy `august_v2`

| Cấu hình | MAE (USD) | RMSE (USD) | R² |
| --- | ---: | ---: | ---: |
| Linear Distance | 3.7204 | 6.9132 | 0.8863 |
| Linear Full | 2.8854 | 5.3291 | 0.9325 |
| LightGBM | 2.0555 | 4.3137 | 0.9557 |
| LightGBM Native | 1.9807 | 4.2336 | 0.9574 |
| Random Forest | 2.1603 | 3.9089 | 0.9637 |

LightGBM Native thấp nhất về MAE; Random Forest thấp nhất về RMSE và cao nhất về R². Không quy toàn bộ chênh lệch với phiên bản ban đầu cho một thay đổi duy nhất. Bảng CSV gốc: `runs/august_v2/results_comparison.csv` (nếu được lưu cùng repository).

## Cài đặt và chạy lại từ kho dữ liệu

Tất cả lệnh PowerShell chạy tại thư mục gốc repository. Môi trường thực nghiệm sử dụng Python 3.12. Cần SQL Server có kho dữ liệu của nhóm và Microsoft ODBC Driver 18 (hoặc 17).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r upgrade\requirements.txt
.\.venv\Scripts\python.exe upgrade\export_sql.py --server localhost --database Yellow_Trip_DW --trust-local-cert
.\.venv\Scripts\python.exe upgrade\fix_weekday.py
.\.venv\Scripts\python.exe upgrade\train_upgrade.py --run-id august_repro --input upgrade/input/dataset_weekday_fixed.csv --models distance linear_full lightgbm native rf --threads 4 --save-rf
.\.venv\Scripts\python.exe upgrade\export_looker.py --run-id august_repro
```

`--trust-local-cert` chỉ dùng cho SQL Server phát triển cục bộ của nhóm. Điều chỉnh server/database/driver nếu cần. Run ID phải mới; không ghi đè lần chạy có sẵn. `--save-rf` có thể tạo file model lớn; nếu không cần suy luận Random Forest có thể bỏ tham số này. Nếu có `requirements-lock.txt`, ưu tiên môi trường phiên bản khớp với lần chạy gốc khi sử dụng model đã lưu. Chỉ nạp joblib từ nguồn tin cậy.

## Website Streamlit

Dùng thư mục kết quả đã hoàn thành (`COMPLETE.txt`, `results_comparison.csv`, `models/`, `sample_*.csv`, `dim_location.csv`); nếu tái lập, chọn run ID tương ứng.

```powershell
$env:TAXI_RUN = "august_v2"
.\.venv\Scripts\python.exe -m streamlit run upgrade\app.py --theme.primaryColor "#D3A517" --theme.backgroundColor "#F5F5F2" --theme.secondaryBackgroundColor "#FFFFFF" --theme.textColor "#20252C"
```

Truy cập http://localhost:8501. Ứng dụng sử dụng mô hình thật và kiểm chứng trên các chuyến đi Test đã lưu. Chỉ các mô hình có file `.joblib` mới xuất hiện trong danh sách dự đoán. Quãng đường và biểu giá do người dùng cung cấp; kết quả không phải báo giá chính thức trước chuyến đi.

## Looker Studio

`export_looker.py` tạo `runs/<run-id>/looker/looker_errors.csv` từ năm file dự đoán chi tiết. Script kiểm tra cùng tập Test và đối chiếu MAE/RMSE với Python. Kết nối file tổng hợp qua Google Sheets vào Looker Studio; xem `LOOKER_GUIDE.txt` về công thức. Hai trang dự kiến: Model Comparison và Error Analytics. Số chuyến được tính bằng SUM(N) khi lọc đúng một mô hình; không sử dụng Record Count. MAE = SUM(SumAbsError)/SUM(N); RMSE = SQRT(SUM(SumSqError)/SUM(N)).

Báo biểu: https://datastudio.google.com/reporting/185a7f19-d337-4d9b-bb64-a6781a8b221b (quyền truy cập tùy thiết lập của nhóm; chỉ chia sẻ nếu được phép).

## Quản lý dữ liệu và kết quả

Không đưa `.venv`, CSV đầu vào dung lượng lớn, tất cả dự đoán chi tiết hoặc lần chạy thử lên Git thông thường. Lưu riêng trên máy/Drive của nhóm. Có thể đưa bảng điểm, manifest đã loại đường dẫn riêng tư, bảng tổng hợp Looker, model nhỏ và các mẫu kiểm chứng được phép chia sẻ lên repository để demo. File model Random Forest lớn có thể lưu riêng và đặt vào `runs/august_v2/models/rf.joblib` khi cần. Nếu có dữ liệu/artefact không được phép công khai thì chỉ cung cấp qua kênh chia sẻ được kiểm soát.

## Random Forest model artifact

The rf.joblib file (282.19 MiB) is stored separately
on Google Drive due to GitHub file size limits.

Download the model and place it at:

upgrade/runs/august_v2/models/rf.joblib

The Streamlit application will detect the model automatically.

Google Drive - Random Forest model:

https://drive.google.com/drive/folders/1MrEjxCnD7jwjUsYO0jlDF2op29MA7RE8?usp=drive_link
