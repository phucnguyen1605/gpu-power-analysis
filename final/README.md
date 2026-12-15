# Báo cáo BTL bản chỉnh sửa (`final/`)

Thư mục này tự chứa toàn bộ báo cáo đang viết lại: dữ liệu, code, số liệu sinh tự động và
LaTeX. Quy trình và các quyết định của nhóm nằm trong `QUY_TRINH_BTL.md`.

## Cấu trúc

```
final/
├── Bao_cao_BTL.tex          file LaTeX chính (XeLaTeX)
├── sections/                nội dung từng mục
├── generated/               macro số liệu và bảng do script sinh ra (không sửa tay)
├── figures/                 hình do script sinh ra
├── data/raw/All_GPUs.csv    dữ liệu gốc (bản chép từ repo)
├── data/processed/          dữ liệu sau tiền xử lý (2148 dòng)
├── src/gpu_power_final/     code tiền xử lý (bản riêng của final/)
├── scripts/                 01_preprocess.py và các script report_*.py
├── tests/                   test của tiền xử lý
└── run_all.sh               chạy lại toàn bộ
```

## Chạy lại

Dùng môi trường `.venv` của repo:

```bash
./final/run_all.sh
```

Script đặt `PYTHONPATH=final/src`, chạy tiền xử lý, sinh lại mọi số liệu và hình, rồi chạy
test. Sau đó biên dịch `Bao_cao_BTL.tex` bằng XeLaTeX (hai lượt để số trang đúng).

## Khác với code trên `main`

- Package đổi tên thành `gpu_power_final`, để không lẫn với `gpu_power_analysis` của repo.
- Bước 5 của tiền xử lý chỉ bắt buộc các biến mà phân tích dùng (quyết định D7). `TMUs`,
  `texture_rate_per_watt` và năm phát hành được phép thiếu, nên bộ dữ liệu có 2148 dòng
  thay vì 2057.
- Các script báo cáo ghi vào `final/generated/` thay vì `report/generated/`.
