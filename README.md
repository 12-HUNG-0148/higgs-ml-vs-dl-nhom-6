# So sánh Machine Learning và Deep Learning trên dữ liệu HIGGS

Bài tập lớn học phần Học sâu của Nhóm 6. Nhóm dùng bốn mô hình để tìm hiểu ảnh hưởng của quy mô dữ liệu và đặc trưng đầu vào đến kết quả phân loại. Repository chứa notebook, mã kiểm tra và hướng dẫn; dữ liệu HIGGS gốc được tải riêng.

## Mục tiêu và câu hỏi nghiên cứu

- **Q1:** Khi tăng số mẫu Train qua 10 nghìn, 100 nghìn, 500 nghìn, 2 triệu, 5 triệu và 10 triệu, hiệu năng của các mô hình thay đổi thế nào?
- **Q2:** Với 5 triệu mẫu Train, LOW21, HIGH7 và ALL28 ảnh hưởng thế nào đến hiệu năng? Nhóm còn thử bỏ lần lượt từng đặc trưng trong HIGH7.

Chỉ số so sánh chính là ROC-AUC trên Validation. Các chỉ số Accuracy, Precision, Recall, F1-score, Average Precision, Brier Score và ECE giúp xem thêm chất lượng dự đoán. Kết quả Test dành cho đánh giá cuối; notebook tổng hợp còn có Bootstrap và kiểm định DeLong ghép cặp.

## Dữ liệu và mô hình

[HIGGS của UCI](https://archive.ics.uci.edu/dataset/280/higgs) gồm 11.000.000 dòng, không có header. Cột đầu là nhãn (0: Background, 1: Signal), tiếp theo là 21 đặc trưng mức thấp (LOW21) và 7 đặc trưng mức cao (HIGH7). ALL28 gồm cả hai nhóm. Các notebook dùng cùng bộ chỉ số: Train 10.000.000, Validation 500.000, Test là 500.000 dòng cuối. Bộ chỉ số đã lưu nằm trong `HIGGS_SPLIT.zip` của gói kết quả.

Bốn mô hình là Logistic Regression, LightGBM, XGBoost và Deep MLP. Logistic Regression và Deep MLP dùng StandardScaler fit trên Train của từng lượt; hai mô hình cây không dùng bước này. Early Stopping và các siêu tham số cụ thể được ghi trong notebook và artifact, trong đó XGBoost nâng cao dùng bộ kết quả V2 đúng giao thức cơ bản.

## Cấu trúc repository

| Đường dẫn | Nội dung |
|---|---|
| [`notebooks/LogisticRegression.ipynb`](notebooks/LogisticRegression.ipynb) | Logistic Regression, Q1 và Q2 |
| [`notebooks/LIGHTGBM.ipynb`](notebooks/LIGHTGBM.ipynb) | LightGBM, Q1 và Q2 |
| [`notebooks/XGBoost.ipynb`](notebooks/XGBoost.ipynb) | XGBoost, Q1 và Q2 |
| [`notebooks/deepmlp.ipynb`](notebooks/deepmlp.ipynb) | Deep MLP, Q1 và Q2 |
| [`notebooks/HIGGS_Chuong3_4_5.ipynb`](notebooks/HIGGS_Chuong3_4_5.ipynb) | Khảo sát dữ liệu và tổng hợp kết quả |
| [`notebooks/HIGGS_Verify_Duplicates_V3.ipynb`](notebooks/HIGGS_Verify_Duplicates_V3.ipynb) | Kiểm tra bản ghi trùng từ CSV gốc |
| [`scripts/`](scripts/README.md) | Ba script hậu kiểm kết quả, lọc Test và dữ liệu trùng |
| [`docs/`](docs/README.md) | Hướng dẫn chạy và thông tin bản nộp |
| [`requirements_train.txt`](requirements_train.txt) | Thư viện dùng để chạy notebook và huấn luyện mô hình |
| [`requirements_verify.txt`](requirements_verify.txt) | Thư viện dùng cho ba script kiểm tra |

## Tải dữ liệu và kết quả

1. Tải `HIGGS.csv.gz` tại [trang HIGGS của UCI](https://archive.ics.uci.edu/dataset/280/higgs) nếu cần chạy EDA, kiểm tra trùng hoặc huấn luyện. Giữ nguyên thứ tự 11 triệu dòng. Tệp này không nằm trong repository.
2. Tại [Release v1.0.0-submission](https://github.com/12-HUNG-0148/higgs-ml-vs-dl-nhom-6/releases/tag/v1.0.0-submission), tải [`HIGGS_Results_Release_v1.zip`](https://github.com/12-HUNG-0148/higgs-ml-vs-dl-nhom-6/releases/download/v1.0.0-submission/HIGGS_Results_Release_v1.zip). Giải nén **một lớp** vào thư mục `bundle/` đặt cạnh `notebooks/`. Trong đó có `HIGGS_SPLIT.zip`, `HIGGS_Duplicate_Evidence.zip`, tám ZIP kết quả mô hình và `SHA256SUMS.txt`.
3. Có thể tải thêm [`HIGGS_Audit_Recheck_20261203.zip`](https://github.com/12-HUNG-0148/higgs-ml-vs-dl-nhom-6/releases/download/v1.0.0-submission/HIGGS_Audit_Recheck_20261203.zip) để xem bảng hậu kiểm đã lưu. Release giữ nguyên tag của bản nộp; mã trên nhánh `main` có thể có các chỉnh sửa tài liệu mới hơn.

## Cài đặt và chạy

Để **kiểm tra kết quả đã lưu**, cài thư viện và chạy lệnh sau từ thư mục gốc repository:

```bash
python -m pip install -r requirements_verify.txt
python scripts/verify_artifacts.py --root bundle --out audit_recheck
python scripts/verify_filtered_test.py --root bundle --out audit_recheck
```

Để **chạy notebook hoặc huấn luyện lại**, dùng Python 3.13 và cài thư viện tham chiếu:

```bash
python -m pip install -r requirements_train.txt
```

Mở sáu notebook trong `notebooks/` bằng Kaggle/Jupyter. Bốn notebook mô hình có chế độ đọc kết quả đã lưu; cần gắn các ZIP tương ứng vào `/kaggle/input` hoặc đặt đường dẫn theo phần cấu hình ở đầu notebook. Muốn chạy lại huấn luyện hoặc notebook tổng hợp/kiểm tra trùng, cần thêm HIGGS gốc và bộ split, rồi kiểm tra các đường dẫn `/kaggle/input` và `/kaggle/working` trong từng notebook.

`requirements_train.txt` là môi trường tham chiếu, chưa phải bản khôi phục chính xác môi trường huấn luyện gốc của cả bốn mô hình; `requirements_verify.txt` chỉ dùng cho script hậu kiểm. Cách chọn chế độ chạy và cài PyTorch cho GPU nằm trong [hướng dẫn chạy](docs/REPRODUCE.md). Chạy `Run All` ở chế độ chỉ đọc không tái tạo các lượt huấn luyện lịch sử và có thể làm mất output lịch sử trong phiên notebook đang mở; hãy giữ bản notebook đã tải.

## Kết quả Test gốc đã lưu

| Mô hình | ROC-AUC | Accuracy | F1-score |
|---|---:|---:|---:|
| Logistic Regression | 0,684454 | 0,641472 | 0,686815 |
| LightGBM | 0,823021 | 0,741248 | 0,757039 |
| XGBoost | 0,823512 | 0,741716 | 0,757855 |
| Deep MLP | 0,857609 | 0,772514 | 0,789726 |

Trong sáu mốc Q1, Deep MLP lần đầu vượt hai mô hình cây ở mốc 500 nghìn mẫu Train; tại 10 triệu mẫu, ROC-AUC Validation của Deep MLP là 0,856500. Ở Q2, ALL28 cho kết quả tốt nhất ở cả bốn mô hình. Sau khi bỏ 23.911 ID Test trùng nội dung với Train/Validation, thứ hạng ROC-AUC vẫn giữ nguyên. Đây là phân tích độ nhạy trên dự đoán đã lưu, không phải một lần huấn luyện với bộ chia mới.

## Kiểm tra lại số liệu

`bundle/SHA256SUMS.txt` ghi checksum cho các ZIP và bảng kết quả trong **gói Release**. `audit_recheck/checks.csv` ghi từng điều kiện PASS/FAIL; `test_metrics.csv`, `q2.csv` và `filtered_test_metrics.csv` có thể đối chiếu với báo cáo và ZIP hậu kiểm. Với đúng bộ artifact hiện tại, script kiểm tra artifact cho 51/51 PASS. Nếu có CSV gốc, dùng thêm `verify_duplicates.py` theo hướng dẫn để quét lại 11 triệu dòng; hai lệnh trên chưa tự thực hiện bước này.

Những thay đổi về Markdown/comment của notebook làm checksum **file notebook** trên `main` khác trước; chúng không thay checksum của ZIP kết quả gốc. Kết luận chỉ áp dụng cho HIGGS, bốn cấu hình đã thử và ngân sách huấn luyện được lưu (Deep MLP tối đa 20 epoch). Thời gian chạy CPU/GPU không được đo trong điều kiện phần cứng giống nhau.
