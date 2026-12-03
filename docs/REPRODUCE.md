# Kiểm tra kết quả và chạy notebook

## Kiểm tra từ kết quả đã lưu

Tải [`HIGGS_Results_Release_v1.zip`](https://github.com/12-HUNG-0148/higgs-ml-vs-dl-nhom-6/releases/download/v1.0.0-submission/HIGGS_Results_Release_v1.zip). Giải nén một lớp vào `bundle/` ở gốc repository. Trước khi chạy, kiểm tra `bundle/HIGGS_SPLIT.zip`, `bundle/HIGGS_Duplicate_Evidence.zip`, tám tệp `bundle/SUBMISSION_*.zip` và `bundle/SHA256SUMS.txt` đã có. Có thể đối chiếu SHA-256 của các tệp với manifest này.

```bash
python -m pip install -r requirements_verify.txt
python scripts/verify_artifacts.py --root bundle --out audit_recheck
python scripts/verify_filtered_test.py --root bundle --out audit_recheck
```

`audit_recheck/checks.csv` ghi 51 điều kiện kiểm tra split, ZIP, các lượt chạy và chỉ số; `test_metrics.csv` và `q2.csv` là bảng tính lại. `filtered_test_metrics.csv` tính trên Test sau khi bỏ ID trùng, dựa vào `HIGGS_Duplicate_Evidence.zip`. Hai script không đọc lại CSV gốc hoặc huấn luyện mô hình. Các bản bảng hậu kiểm đã lưu cũng có trong [`HIGGS_Audit_Recheck_20261203.zip`](https://github.com/12-HUNG-0148/higgs-ml-vs-dl-nhom-6/releases/download/v1.0.0-submission/HIGGS_Audit_Recheck_20261203.zip); giữ kết quả chạy mới ở thư mục riêng khi so sánh.

## Kiểm tra trùng trên HIGGS gốc

Tải `HIGGS.csv.gz` từ [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs). File có 11 triệu dòng, 29 cột không header và phải giữ đúng thứ tự dòng. Lệnh dưới đây cần nhiều RAM và dung lượng tạm; `duplicate_recheck/` phải chưa tồn tại hoặc còn rỗng.

```bash
python scripts/verify_duplicates.py --root bundle --higgs /duong/dan/HIGGS.csv.gz --out duplicate_recheck
```

Script dùng cùng split và đối sánh đủ 29 giá trị `float32` sau khi lọc ứng viên bằng hash. Số liệu mới được ghi riêng; nếu khác dữ liệu đã lưu, script báo không khớp để kiểm tra nguyên nhân.

## Mở notebook trên Kaggle

Bốn notebook mô hình mặc định đọc kết quả đã lưu. Gắn ZIP cơ bản và nâng cao của mô hình tương ứng từ gói Release vào Kaggle, rồi kiểm tra cấu hình đường dẫn ở đầu notebook. Notebook tổng hợp cần các kết quả của cả bốn mô hình; phần khảo sát dữ liệu và notebook kiểm tra trùng còn cần HIGGS gốc và bộ split. Các đường dẫn `/kaggle/input` và `/kaggle/working` phụ thuộc tên Dataset được gắn vào phiên của bạn.

Chỉ bật chế độ huấn luyện nếu muốn chạy thực nghiệm mới và đã chuẩn bị dữ liệu, split, thư viện và tài nguyên phù hợp. `requirements_verify.txt` chỉ dùng cho ba script kiểm tra; cấu hình môi trường huấn luyện nằm trong các notebook. Khi chạy mới, ghi riêng seed, thư viện, phần cứng, thời gian và kết quả để không trộn với 120 lượt đã lưu. `Run All` ở chế độ đọc artifact không huấn luyện lại và có thể xóa output lịch sử trong phiên đang mở.
