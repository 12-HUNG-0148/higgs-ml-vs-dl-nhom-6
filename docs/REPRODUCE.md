# Kiểm tra và tái lập

## Hậu kiểm từ kết quả đã lưu

Tải asset **`HIGGS_Results_Release_v1.zip`** trong Release `v1.0.0-submission`. Giải nén sao cho có `bundle/HIGGS_SPLIT.zip`, `bundle/HIGGS_Duplicate_Evidence.zip` và 8 tệp `bundle/SUBMISSION_*.zip`. Chạy từ gốc repository:

```bash
python -m pip install -r requirements_verify.txt
python scripts/verify_artifacts.py --root bundle --out audit_recheck
python scripts/verify_filtered_test.py --root bundle --out audit_recheck
```

`audit_recheck/checks.csv` ghi từng phép kiểm tra; `test_metrics.csv`, `q2.csv`, `filtered_test_metrics.csv` là bảng được tính lại. Đây là hậu kiểm từ kết quả gốc, không fit lại 120 lượt.

## Tái quét dòng trùng từ dữ liệu thô

Dùng CSV gốc 11 triệu dòng, 29 cột không header và đúng thứ tự của [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs). Lệnh này cần RAM và dung lượng cache lớn, đầu ra phải là thư mục mới/rỗng:

```bash
python scripts/verify_duplicates.py --root bundle --higgs /duong/dan/HIGGS.csv.gz --out duplicate_recheck
```

## Huấn luyện lại trên Kaggle

Gắn dữ liệu HIGGS gốc và các ZIP trong asset Release vào Kaggle. Kiểm tra cấu hình `/kaggle/input`, `/kaggle/working` của từng notebook và chủ động bật chế độ huấn luyện phù hợp. Tải repository rồi bấm Run All không được coi là tái lập 120 lượt. Khi chạy mới, ghi riêng seed, phiên bản, phần cứng, thời gian và kết quả, tránh trộn vào số liệu lịch sử.
