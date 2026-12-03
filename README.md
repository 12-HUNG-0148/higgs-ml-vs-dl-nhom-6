# HIGGS — Machine Learning hay Deep Learning trên dữ liệu bảng lớn?

Mã nguồn đồ án Học sâu (Nhóm 6): Logistic Regression, LightGBM, XGBoost và Deep MLP trên HIGGS (11 triệu dòng, 28 đặc trưng, một nhãn). Repository này tập trung vào **code và minh chứng kết quả**, không kèm file báo cáo.

## Câu hỏi và thiết kế

- **Q1:** Số mẫu Train 10 nghìn, 100 nghìn, 500 nghìn, 2 triệu, 5 triệu, 10 triệu ảnh hưởng đến hiệu năng ra sao?
- **Q2:** LOW21, HIGH7, ALL28 và phép bỏ từng đặc trưng cấp cao ảnh hưởng ra sao?
- Split cố định: Train 10 triệu, Validation 500 nghìn, Test 500 nghìn. Tổng 120 lượt kết quả đã lưu (32 cơ bản, 60 đa seed, 28 lượt bỏ đặc trưng).

## Các file code

| File | Nội dung |
|---|---|
| [`notebooks/LogisticRegression.ipynb`](notebooks/LogisticRegression.ipynb) | Logistic Regression, Q1/Q2 |
| [`notebooks/LIGHTGBM.ipynb`](notebooks/LIGHTGBM.ipynb) | LightGBM, Q1/Q2 |
| [`notebooks/XGBoost.ipynb`](notebooks/XGBoost.ipynb) | XGBoost, Q1/Q2 |
| [`notebooks/deepmlp.ipynb`](notebooks/deepmlp.ipynb) | Deep MLP, Q1/Q2 |
| [`notebooks/HIGGS_Chuong3_4_5.ipynb`](notebooks/HIGGS_Chuong3_4_5.ipynb) | Tổng hợp bảng và phân tích thực nghiệm |
| [`notebooks/HIGGS_Verify_Duplicates_V3.ipynb`](notebooks/HIGGS_Verify_Duplicates_V3.ipynb) | Hậu kiểm dòng trùng trên CSV gốc |
| [`scripts/verify_artifacts.py`](scripts/verify_artifacts.py) | Kiểm tra split, bảng kết quả và dự đoán Test từ artifact |
| [`scripts/verify_filtered_test.py`](scripts/verify_filtered_test.py) | Tính lại chỉ số Test sau lọc ID trùng |
| [`scripts/verify_duplicates.py`](scripts/verify_duplicates.py) | Tái quét dòng trùng từ HIGGS.csv gốc |

Các notebook trình bày quy trình xử lý dữ liệu, thực nghiệm và phân tích kết quả; mã chạy cùng kết quả đã lưu được giữ nguyên. Notebook dùng các đường dẫn `/kaggle/input` và `/kaggle/working`; cần gắn dữ liệu và asset tương ứng khi chạy trên Kaggle.

## Tải dữ liệu HIGGS gốc

1. Mở trang [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) và tải `HIGGS.csv.gz` từ phần dữ liệu. Tệp gốc có 11 triệu dòng, không có header: cột đầu là nhãn, tiếp theo là 21 đặc trưng mức thấp và 7 đặc trưng mức cao.
2. Giữ nguyên thứ tự dòng và gắn tệp vào Kaggle dưới `/kaggle/input` khi cần chạy EDA, quét trùng hoặc huấn luyện lại. Không đưa CSV 11 triệu dòng vào GitHub.
3. Bộ chỉ số Train/Validation/Test cố định nằm trong `HIGGS_SPLIT.zip` ở asset Release bên dưới; cần dùng cùng bộ chỉ số này khi đối chiếu số liệu báo cáo.

## Kết quả trên Test đã lưu

| Mô hình | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.684454 | 0.641472 | 0.686815 |
| LightGBM | 0.823021 | 0.741248 | 0.757039 |
| XGBoost | 0.823512 | 0.741716 | 0.757855 |
| Deep MLP | **0.857609** | **0.772514** | **0.789726** |

Các số này được tính lại từ dự đoán Test đã lưu. Script hậu kiểm artifact cho kết quả **51/51 PASS**, không huấn luyện mới.

## Minh chứng và cách kiểm tra

Tại [Releases](../../releases/tag/v1.0.0-submission), tải **asset `HIGGS_Results_Release_v1.zip`** gồm 8 ZIP kết quả mô hình, `HIGGS_SPLIT.zip`, `HIGGS_Duplicate_Evidence.zip`, các CSV/JSON hậu kiểm và manifest SHA-256. Tải thêm **[HIGGS_Audit_Recheck_20261203.zip](https://github.com/12-HUNG-0148/higgs-ml-vs-dl-nhom-6/releases/download/v1.0.0-submission/HIGGS_Audit_Recheck_20261203.zip)** để xem `checks.csv` với 51/51 PASS và các bảng tính lại. Giải nén asset kết quả trực tiếp vào `bundle/` cạnh `notebooks/`, rồi chạy từ gốc repository:

```bash
python -m pip install -r requirements_verify.txt
python scripts/verify_artifacts.py --root bundle --out audit_recheck
python scripts/verify_filtered_test.py --root bundle --out audit_recheck
```

Các lệnh trên không cần dữ liệu HIGGS gốc và không fit mô hình. Muốn quét trùng từ CSV gốc, chạy `python scripts/verify_duplicates.py --root bundle --higgs /duong/dan/HIGGS.csv.gz --out duplicate_recheck` với đủ RAM và dung lượng lưu tạm. Khi chạy notebook trên Kaggle, gắn dữ liệu và các ZIP cần thiết vào `/kaggle/input`, kiểm tra đường dẫn và chủ động bật chế độ huấn luyện nếu cần; bấm Run All ở chế độ mặc định không tái tạo 120 lượt đã lưu. Hướng dẫn chi tiết ở [docs/REPRODUCE.md](docs/REPRODUCE.md); hướng dẫn nộp ở [docs/SUBMISSION.md](docs/SUBMISSION.md).

## Giới hạn

- CSV HIGGS gốc tải từ [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs), không đưa vào Git. Muốn huấn luyện lại cần đúng thứ tự 11 triệu dòng và split đã lưu.
- 23.911 ID Test trùng với Train/Validation được ghi trong minh chứng. Phân tích lọc trùng trên artifact không tự tái quét toàn bộ CSV; dùng `verify_duplicates.py` nếu có CSV gốc và đủ RAM/dung lượng.
- Deep MLP dùng giới hạn 20 epoch trong lịch sử đã lưu; không suy rộng thứ hạng sang ngân sách huấn luyện chưa thử.
- `requirements_verify.txt` chỉ phục vụ kiểm định; môi trường huấn luyện lịch sử có thể khác.
