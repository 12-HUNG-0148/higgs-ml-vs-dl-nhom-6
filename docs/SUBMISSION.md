# Nộp code HIGGS qua GitHub

1. Tạo repository rỗng; dùng `main` cho bản chốt. Không khởi tạo thêm README hay .gitignore trên web vì gói code đã có.
2. Giải nén **`HIGGS_CodeOnly_GitHub_v2.zip`** và đưa các mục **bên trong thư mục** lên repository: `README.md`, `.gitignore`, `notebooks/`, `scripts/`, `docs/`, `requirements_verify.txt`. Không tải nguyên ZIP lên nhánh `main`.
3. Sau commit, kiểm tra sáu notebook, ba script và README đều mở được trên GitHub.
4. Vào **Releases → Draft a new release**, tạo tag `v1.0.0-submission` từ `main`, đính kèm **`HIGGS_Results_Release_v1.zip`**, rồi Publish release. Gửi thầy hai link: repository và release.
5. Nếu còn sửa sau khi nộp, có thể tạo nhánh `dev`; khi chốt bản mới, cập nhật `main` và tạo tag/release mới. Giữ tag cũ để đối chiếu bản đã nộp.

Không đưa HIGGS.csv, ZIP kết quả, checkpoint hay dữ liệu sinh ra trong lúc hậu kiểm vào lịch sử Git. Gói này không chứa báo cáo.
