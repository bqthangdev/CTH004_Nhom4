"""Đo cấu trúc đồ thị (bậc đỉnh, thành phần liên thông) từ dữ liệu train, ghi ra JSON cho hình.

Mục đích
--------
Hình "phân tích topo đồ thị" trong bài trước đây dùng số gõ tay (GCC 25,8% → 99,4%, 74,2% đỉnh có
bậc ≤ 1, đường phân bố bậc sinh từ công thức). Script này đo lại trực tiếp từ các file trong `data/`.

Hai đồ thị được so sánh cho mỗi bộ dữ liệu
-----------------------------------------
  - Đồ thị đơn hành vi: chỉ cạnh MUA trong tập train (đồ thị mà LightGCN đối chứng dùng).
  - Đồ thị đa hành vi: gộp mọi hành vi trong tập train (đồ thị toàn cục của BIPN).
Tập đỉnh gồm TẤT CẢ người dùng và món hàng của bộ dữ liệu (đúng kích thước ma trận kề mà mô hình
dùng), nên đỉnh không có cạnh nào được tính là đỉnh cô lập. Cạnh trùng lặp chỉ tính một lần.

Đại lượng ghi ra
----------------
  - gcc_pct: phần trăm đỉnh thuộc thành phần liên thông lớn nhất (Giant Connected Component).
  - isolated_pct: phần trăm đỉnh bậc 0 (không có cạnh nào).
  - deg_le1_pct: phần trăm đỉnh bậc ≤ 1.
  - degree_hist: số đỉnh theo từng bậc k ≥ 1, dùng để vẽ phân bố bậc trên thang log-log.

Cách chạy (từ thư mục gốc repo)
------------------------------
    bipn\\.venv\\Scripts\\python.exe visualization\\compute_graph_stats.py
Kết quả: `visualization/data/graph_stats.json`.
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data" / "graph_stats.json"
DATASETS = {
    "tmall": (ROOT / "data" / "Tmall", ["click", "collect", "cart", "buy"]),
    "retailrocket": (ROOT / "data" / "retailrocket", ["view", "cart", "buy"]),
}


def read_pairs(folder, behaviors):
    """Đọc các cặp (người dùng, món) của những hành vi đã chọn, bỏ cặp trùng."""
    rows = []
    for name in behaviors:
        with open(folder / f"{name}.txt", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    rows.append((int(parts[0]), int(parts[1])))
    return np.unique(np.array(rows, dtype=np.int64), axis=0)


def graph_stats(pairs, n_users, n_items):
    """Dựng đồ thị hai phía người dùng–món và đo các đại lượng ở đầu file."""
    n = n_users + n_items
    users = pairs[:, 0] - 1  # mã trong file bắt đầu từ 1
    items = n_users + pairs[:, 1] - 1
    adj = sp.coo_matrix((np.ones(len(pairs)), (users, items)), shape=(n, n))
    adj = (adj + adj.T).tocsr()
    degree = np.diff(adj.indptr)  # số hàng xóm của mỗi đỉnh
    _, labels = connected_components(adj, directed=False)
    gcc = np.bincount(labels).max()
    hist = np.bincount(degree)
    return {
        "nodes": int(n),
        "edges": int(len(pairs)),
        "gcc_pct": round(100 * gcc / n, 2),
        "isolated_pct": round(100 * float((degree == 0).mean()), 2),
        "deg_le1_pct": round(100 * float((degree <= 1).mean()), 2),
        "degree_hist": {int(k): int(c) for k, c in enumerate(hist) if k >= 1 and c > 0},
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    result = {}
    for name, (folder, behaviors) in DATASETS.items():
        counts = json.loads((folder / "count.txt").read_text(encoding="utf-8"))
        n_users, n_items = counts["user"], counts["item"]
        result[name] = {
            "single": graph_stats(read_pairs(folder, [behaviors[-1]]), n_users, n_items),
            "multi": graph_stats(read_pairs(folder, behaviors), n_users, n_items),
        }
        for kind in ("single", "multi"):
            s = result[name][kind]
            print(f"{name:13} {kind:6} đỉnh {s['nodes']:6} cạnh {s['edges']:8} GCC {s['gcc_pct']:6.2f}%"
                  f"  bậc 0 {s['isolated_pct']:6.2f}%  bậc ≤1 {s['deg_le1_pct']:6.2f}%")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"đã lưu {OUT}")


if __name__ == "__main__":
    main()
