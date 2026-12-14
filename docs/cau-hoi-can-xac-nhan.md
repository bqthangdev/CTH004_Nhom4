# Câu cần xác nhận

Trạng thái các quyết định của bài tập. Plan nằm ở [plan-bipn.md](plan-bipn.md).

## Đã chốt

| Mục | Quyết định | Tài liệu |
|---|---|---|
| Phương pháp | BIPN | [de-xuat-topic5-multi-behavior.md](de-xuat-topic5-multi-behavior.md) |
| Sửa mô hình đã train | Trọng số cố định cho cart và buy, `--model weighted` | [cai-tien.md](cai-tien.md) |
| Sửa mô hình đang chạy | Hệ số BCE học được, `--model learned` | [chay-mo-hinh-cai-tien.md](chay-mo-hinh-cai-tien.md) |
| Tác giả | Huỳnh Chí Dũng và Bành Quốc Thắng, Trường Công nghệ Thông tin, Đại học Cần Thơ | [../paper/main.tex](../paper/main.tex) |
| Mô hình đối chứng | LightGCN trên hành vi đích, `--model lightgcn` | https://doi.org/10.1145/3397271.3401063 |
| Bộ dữ liệu thứ hai | Retailrocket | https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset |
| Phép chia Retailrocket | Theo thời gian trong `prepare_retailrocket.py` | [plan-bipn.md](plan-bipn.md) |
| Tham số train | Bộ `b_tmall.sh`: học 0.0001, beta 0.3. Không dùng `cuda:6` | [huong-dan-chay.md](huong-dan-chay.md) |
| Máy train | Cả hai máy, mỗi máy dùng GPU của máy đó | [huong-dan-chay.md](huong-dan-chay.md) |
| Chạy lại code | Repo BIPN gốc trên Tmall. Không dùng `cuda:6` | [huong-dan-chay.md](huong-dan-chay.md) |

## Còn mở

1. Mẫu báo cáo giữ LNCS 2.26, hay đổi sau khi hỏi giảng viên? Slide chỉ ghi “Springer paper template”. [../paper/main.tex](../paper/main.tex).

### Cần hỏi Huỳnh Chí Dũng (ghi ngày 14/12/2026)

Đã tái lập từ checkpoint, không cần hỏi nữa: các số Hướng 2 trong Bảng 2, phép so sánh riêng λ (0,1447), và mọi p-value trong bài. Cách tính là paired t-test hai phía theo từng người dùng.

2. **Dòng `BIPN-Aligned` trên Tmall.** Số của dòng này là lần chạy `official-bipn` với patience 10 (epoch 47), không phải chạy bằng `bipn/`. Có lần chạy nào trên Tmall bằng `bipn/ --model bipn` sau khi sửa khung hay không?
3. **Giới hạn 50 món.** `bipn/model.py`, hàm `_ensure_target_matrix`, chỉ lấy tối đa 50 món mua của mỗi người dùng khi tổng hợp sở thích. Bài báo không ghi chi tiết này. Giới hạn này có chủ đích không?
4. **Mô hình gốc để gắn dấu sao trên Tmall.** Các dấu sao trong Bảng 2 ở dòng Tmall so với `official-bipn` epoch 33, không so với `BIPN-Aligned` là dòng ngay trên. Đây là chủ ý hay nhầm lẫn?

### Đã sửa trong bài ngày 14/12/2026

Các lỗi số liệu, các hình gõ tay và cách trình bày phương pháp đã sửa theo số đo và log. Chi tiết ở `docs/memory.md`, nhật ký ngày 14/12/2026. Câu hỏi 4 vẫn cần Dũng trả lời. Chú thích Bảng 2 hiện đã ghi rõ mốc so sánh của dấu sao.

5. **Thời gian mỗi epoch.** Bài ghi khung vector hóa mất 3,8 phút mỗi epoch trên Tmall. Log `bipn/logs/` không ghi thời gian, nên chưa kiểm chứng được. Hai mốc 16,5 phút và 6,2 phút của code gốc gần với log: 16–19 phút trước khi tối ưu, khoảng 5,5 phút train cộng 0,7 phút chấm sau khi tối ưu.
