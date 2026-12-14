"""So sánh hai mô hình bằng paired t-test trên kết quả từng người dùng.

Đầu vào là hai file .npz do `per_user_bipn.py` hoặc `per_user_official.py` tạo ra.

Paired t-test làm gì
--------------------
Với mỗi người dùng, lấy hiệu (mô hình mới − mô hình gốc) của một chỉ số, ví dụ HR@10.
Kiểm định xem trung bình các hiệu này có khác 0 hay không:
  - t > 0: mô hình mới cao hơn; t < 0: thấp hơn.
  - p là xác suất thấy chênh lệch lớn như vậy nếu thực ra hai mô hình ngang nhau.
    p càng nhỏ, chênh lệch càng đáng tin. Bài báo dùng * cho p < 0,01 và ** cho p < 0,001.
Kiểm định hai phía, dùng scipy.stats.ttest_rel. Đây là cách đã tái lập đúng mọi p-value trong bài.

Cách chạy (từ thư mục gốc repo)
-------------------------------
    bipn\\.venv\\Scripts\\python.exe significance\\ttest.py significance\\results\\tmall_official_ep33.npz significance\\results\\tmall_weighted.npz

Tham số thứ nhất là mô hình gốc (mốc so sánh), tham số thứ hai là mô hình cần đánh giá.
"""

import argparse
import sys

import numpy as np
from scipy import stats

METRICS = ("HR@10", "NDCG@10", "HR@20", "NDCG@20")


def aligned(base, new, split, metric):
    """Lấy kết quả của hai mô hình, xếp theo cùng thứ tự người dùng để ghép cặp đúng người."""
    base_users, new_users = base[f"{split}_users"], new[f"{split}_users"]
    if not np.array_equal(np.sort(base_users), np.sort(new_users)):
        raise SystemExit(f"Hai file không cùng tập người dùng ở {split}. Kiểm tra lại bộ dữ liệu.")
    base_order, new_order = np.argsort(base_users), np.argsort(new_users)
    return base[f"{split}_{metric}"][base_order], new[f"{split}_{metric}"][new_order]


def stars(p):
    """Ký hiệu mức ý nghĩa theo quy ước của Bảng 2 trong bài."""
    return "**" if p < 0.001 else "*" if p < 0.01 else ""


def main():
    parser = argparse.ArgumentParser(description="Paired t-test giữa hai mô hình")
    parser.add_argument("base", help="File .npz của mô hình gốc (mốc so sánh)")
    parser.add_argument("new", help="File .npz của mô hình cần đánh giá")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # để in được chữ tiếng Việt trên Windows

    base, new = np.load(args.base), np.load(args.new)
    print(f"gốc: {args.base}\nmới: {args.new}")
    print(f"{'tập':6}{'chỉ số':9}{'gốc':>8}{'mới':>8}{'t':>8}{'p':>11}  sao   số người")
    for split in ("valid", "test"):
        for metric in METRICS:
            x, y = aligned(base, new, split, metric)
            t, p = stats.ttest_rel(y, x)  # hai phía, ghép cặp theo người dùng
            print(f"{split:6}{metric:9}{x.mean():8.4f}{y.mean():8.4f}{t:8.2f}{p:11.3g}  {stars(p):4}  {len(x)}")


if __name__ == "__main__":
    main()
