# Nguồn LaTeX báo cáo tổng kết ĐH2025-TN07-05

## Biên dịch trên Overleaf

1. Tạo dự án mới bằng **New Project → Upload Project** và tải tệp ZIP lên.
2. Chọn tệp cần biên dịch làm **Main document**:
   - `main.tex`: báo cáo tổng kết;
   - `Ban_giai_trinh_chinh_sua_Hoi_dong.tex`: bản giải trình, tiếp thu và chỉnh sửa;
   - `Bao_cao_tom_tat_DH2025-TN07-05.tex`: báo cáo tóm tắt.
3. Chọn compiler **pdfLaTeX**.
4. Chọn phiên bản TeX Live mới nhất mà dự án Overleaf cung cấp.
5. Nếu mục lục hoặc trích dẫn chưa cập nhật ở lần đầu, chọn **Recompile from scratch**.

Cả ba tài liệu đều là nguồn LaTeX độc lập và có thể chỉnh sửa, biên dịch riêng trong cùng một dự án Overleaf.

## Cấu trúc

- `main.tex`: tệp chính của báo cáo tổng kết.
- `Ban_giai_trinh_chinh_sua_Hoi_dong.tex`: bản giải trình và bảng đối chiếu chỉnh sửa theo ý kiến Hội đồng.
- `Bao_cao_tom_tat_DH2025-TN07-05.tex`: nguồn báo cáo tóm tắt.
- `chapters/`: nội dung các chương và phần đầu/cuối báo cáo.
- `assets/`: các hình được sử dụng trong báo cáo.
- `mybib_new.bib`: cơ sở dữ liệu tài liệu tham khảo.
- `bia-ngoai.tex`, `bia-trong.tex`: hai trang bìa.

Gói không chứa tệp trung gian sinh bởi LaTeX, PDF minh chứng, ghi chú rà soát hoặc đường dẫn phụ thuộc máy tính cục bộ.

Bản nguồn hiện tại đã được kiểm tra bằng pdfLaTeX và tạo báo cáo 91 trang A4.
