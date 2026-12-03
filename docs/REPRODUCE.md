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

`HIGGS_Chuong3_4_5.ipynb` đọc ZIP của bốn mô hình để tổng hợp; các phần khảo sát dữ liệu cần CSV gốc. `HIGGS_Verify_Duplicates_V3.ipynb` quét lại 11 triệu dòng từ CSV và đối chiếu split. Nếu chỉ muốn kiểm tra số liệu đã lưu, dùng hai script ở đầu trang và không cần CSV gốc. `Run All` ở chế độ đọc artifact không huấn luyện lại và có thể xóa output lịch sử trong phiên đang mở.

## Huấn luyện lại từ HIGGS gốc

Gắn `HIGGS.csv.gz` và `HIGGS_SPLIT.zip` vào Kaggle Input, kiểm tra đường dẫn trong notebook, rồi cài thư viện bằng Python 3.13. Trên Kaggle, đưa file requirements từ repository vào phiên trước khi chạy lệnh tại thư mục chứa file:

```bash
python -m pip install -r requirements_train.txt
```

`requirements_train.txt` là một môi trường tham chiếu để chạy mã, chưa phải bản ghi đầy đủ của bốn môi trường huấn luyện gốc. Nguồn của từng phiên bản:

| Thư viện | Phiên bản tham chiếu | Nguồn |
|---|---|---|
| NumPy | 2.1.3 | `XGBoost/environment.json` trong ZIP kết quả; output notebook tổng hợp |
| pandas | 2.3.3 | Cùng JSON và output notebook tổng hợp |
| scikit-learn | 1.6.1 | Cùng JSON; cảnh báo khi nạp mô hình Logistic Regression đã lưu |
| LightGBM | 4.6.0 | Cùng JSON; output kiểm tra trong notebook LightGBM |
| XGBoost | 3.4.1 | Cùng JSON |
| PyTorch | 2.10.0 | Output kiểm tra Deep MLP ghi `2.10.0+cpu`; **chưa biết phiên bản lúc huấn luyện trên GPU** |
| SciPy | 1.17.0 | Môi trường kiểm tra khi lập hướng dẫn; chưa có phiên bản gốc |
| Matplotlib | 3.10.8 | Môi trường kiểm tra khi lập hướng dẫn; chưa có phiên bản gốc |
| joblib | 1.5.3 | Môi trường kiểm tra khi lập hướng dẫn; chưa có phiên bản gốc |
| IPython | 9.18.1 | Môi trường kiểm tra khi lập hướng dẫn; chưa có phiên bản gốc |

`XGBoost/environment.json` ghi Python 3.13.18 và các phiên bản của lượt XGBoost, không xác nhận rằng ba mô hình còn lại dùng cùng môi trường. Output kiểm tra ở notebook Logistic Regression và LightGBM dùng các phiên bản khác (chẳng hạn scikit-learn 1.8.0); đó không phải thông số huấn luyện gốc. Môi trường GPU lịch sử của Deep MLP cũng chưa được ghi đầy đủ. `pip --dry-run` giải được các phụ thuộc trên Linux/Python 3.13, cả với bản PyTorch CPU; chưa cài đầy đủ hoặc chạy thử trên GPU Kaggle.

Deep MLP đã chạy trên Tesla T4 trong output lịch sử. Nếu huấn luyện bằng GPU, chọn bản PyTorch 2.10.0 phù hợp CUDA và driver theo [hướng dẫn cài phiên bản cũ của PyTorch](https://pytorch.org/get-started/previous-versions/), rồi kiểm tra `torch.cuda.is_available()` trước khi chạy. Bản CPU cài được nhưng sẽ rất chậm với 10 triệu mẫu. Kaggle/Jupyter cung cấp giao diện notebook; `seaborn` và `tqdm` không được import nên không có trong file requirements.

Chỉ bật chế độ huấn luyện khi đã chuẩn bị đủ dữ liệu và tài nguyên:

| Notebook | Chế độ cần chọn trong cell cấu hình |
|---|---|
| Logistic Regression | `LR_MODE="historical_training"`, `ALLOW_HISTORICAL_TRAINING=True` |
| LightGBM | `LIGHTGBM_MODE="basic"` hoặc `"advanced_stage"`/`"advanced_resume"`, `ALLOW_HISTORICAL_TRAINING=True` |
| XGBoost | `NOTEBOOK_MODE="train"`, bật đúng một cờ `XGB_TRAIN_BASIC` hoặc `XGB_TRAIN_ADVANCED_V2` |
| Deep MLP | `NOTEBOOK_MODE="historical"`, `ALLOW_HISTORICAL_TRAINING=True` |

Notebook XGBoost kiểm tra checksum của hai ZIP kết quả ngay ở đầu, kể cả khi chọn chế độ huấn luyện; cần gắn `SUBMISSION_XGBoost.zip` và `SUBMISSION_XGBoost_ADVANCED_V2.zip`. Với các lượt nâng cao, chuẩn bị cả kết quả cơ bản theo phần kiểm tra đầu vào của notebook. Ghi kết quả chạy mới riêng với 120 lượt đã lưu, kèm seed, phiên bản thư viện, phần cứng và thời gian. `requirements_verify.txt` chỉ phục vụ các script hậu kiểm.
