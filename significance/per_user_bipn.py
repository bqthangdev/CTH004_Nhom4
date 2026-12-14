"""Chấm lại một checkpoint của khung `bipn/` và lưu kết quả của TỪNG người dùng.

Mục đích
--------
Log train chỉ ghi giá trị trung bình (ví dụ HR@10 = 0,1472). Muốn biết mô hình A hơn
mô hình B có ý nghĩa thống kê hay không, cần biết từng người dùng được gợi ý đúng hay sai
ở mỗi mô hình, rồi so từng cặp bằng paired t-test (xem `ttest.py`). Script này tạo ra
dữ liệu từng người dùng đó.

Cách chấm giống hệt `bipn/train.py::evaluate` và `bipn/metrics.py`:
  - Xếp hạng toàn bộ món hàng cho mỗi người dùng.
  - Loại các món người đó đã mua trong tập train.
  - Lấy top 20, tính HR@10, NDCG@10, HR@20, NDCG@20.
Vì vậy trung bình in ra phải trùng với số trong log `bipn/logs/` (script in ra để đối chiếu).

Tùy chọn `--plain-lambda`
--------------------------
Bản cải tiến (`weighted`, `learned`) dùng λ logarit lúc đánh giá:
    λ = 1 / (1 + log2(N_u + 1)),  N_u = số món người dùng đã mua trong train.
Lúc train vẫn dùng λ = 1/N_u. Do đó có thể lấy cùng một checkpoint, chấm lại với λ = 1/N_u
để thấy riêng tác dụng của λ logarit mà không phải train lại. Đây là cách tái lập con số
0,1447 → 0,1472 (Tmall, Weighted) trong bài báo.

Cách chạy (từ thư mục gốc repo, dùng Python của bipn/.venv)
-----------------------------------------------------------
    bipn\\.venv\\Scripts\\python.exe significance\\per_user_bipn.py --dataset tmall --model weighted
    bipn\\.venv\\Scripts\\python.exe significance\\per_user_bipn.py --dataset tmall --model weighted --plain-lambda

Cần có sẵn:
  - Checkpoint `bipn/checkpoints/{dataset}_{model}.pt`.
  - Dữ liệu `data/Tmall` hoặc `data/retailrocket`.
Kết quả lưu vào `significance/results/{dataset}_{model}[_plain].npz`.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Đường dẫn tính từ vị trí file này, nên chạy được từ bất kỳ thư mục nào.
ROOT = Path(__file__).resolve().parent.parent
BIPN_DIR = ROOT / "bipn"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIRS = {"tmall": ROOT / "data" / "Tmall", "retailrocket": ROOT / "data" / "retailrocket"}

# Dùng lại đúng code của khung bipn/ để nạp mô hình, không viết lại mô hình.
sys.path.insert(0, str(BIPN_DIR))
from checkpoint import read_checkpoint  # noqa: E402
from config import DATASETS, Config  # noqa: E402
from data import load_dataset  # noqa: E402
from main import _build_model  # noqa: E402

KS = (10, 20)


@torch.no_grad()
def score_per_user(model, data, split, device, batch_size):
    """Chấm một tập (valid hoặc test), trả về mã người dùng và chỉ số của từng người.

    split: dict {mã người dùng: [các món cần đoán đúng]}.
    Trả về (users, metrics), trong đó metrics["HR@10"][i] là kết quả của users[i].
    """
    model.eval()
    users = sorted(split)
    train_target = data.train[data.target]  # các món đã mua trong train, cần loại khỏi gợi ý
    encoded = model.encode()  # tính embedding một lần cho cả tập
    out = {f"{m}@{k}": [] for m in ("HR", "NDCG") for k in KS}

    for start in range(0, len(users), batch_size):
        chunk = users[start : start + batch_size]
        index = torch.tensor(chunk, dtype=torch.long, device=device)
        scores = model.rank(index, train_target, encoded=encoded)  # điểm của mọi món hàng

        # Đặt điểm rất thấp cho các món đã mua, để chúng không lọt vào top-k.
        lowest = torch.finfo(scores.dtype).min
        rows, cols = [], []
        for row, user in enumerate(chunk):
            seen = train_target.get(user, [])
            rows.extend([row] * len(seen))
            cols.extend(seen)
        if rows:
            scores[rows, cols] = lowest

        _, top = torch.topk(scores, max(KS), dim=1, largest=True, sorted=True)
        top = top.cpu().numpy()

        for row, user in enumerate(chunk):
            truth = set(split[user])
            # hit[i] = 1 nếu món ở vị trí i trong danh sách gợi ý là món cần đoán.
            hit = np.array([int(item) in truth for item in top[row]], dtype=float)
            for k in KS:
                chosen = hit[:k]
                # HR@k: có ít nhất một món đúng trong top-k hay không (0 hoặc 1).
                out[f"HR@{k}"].append(1.0 if chosen.any() else 0.0)
                # NDCG@k: món đúng càng đứng đầu càng được điểm cao, chuẩn hóa về [0, 1].
                discount = 1.0 / np.log2(np.arange(1, k + 1) + 1)
                ideal_len = min(len(truth), k)
                idcg = float(discount[:ideal_len].sum())
                out[f"NDCG@{k}"].append(float((chosen * discount).sum()) / idcg if idcg else 0.0)

    return np.array(users), {name: np.array(values) for name, values in out.items()}


def main():
    parser = argparse.ArgumentParser(description="Chấm checkpoint bipn/ theo từng người dùng")
    parser.add_argument("--dataset", required=True, choices=sorted(DATA_DIRS))
    parser.add_argument("--model", required=True, choices=("bipn", "weighted", "learned", "lightgcn"))
    parser.add_argument("--plain-lambda", action="store_true", help="Chấm với λ = 1/N_u thay vì λ logarit")
    parser.add_argument("--device", default="", help="cuda hoặc cpu, bỏ trống để tự chọn")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # để in được chữ tiếng Việt trên Windows

    config = Config()
    config.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Nạp checkpoint giống lệnh `main.py --eval`.
    saved = read_checkpoint(args.dataset, args.model)
    config.embedding_size = saved["embedding_size"]
    config.n_layers = saved["n_layers"]
    data = load_dataset(str(DATA_DIRS[args.dataset]), DATASETS[args.dataset])
    model = _build_model(args.model, data, config).to(config.device)
    model.load_state_dict(saved["state"])

    if args.plain_lambda:
        if not getattr(model, "use_log_lambda", False):
            raise SystemExit("Mô hình này không dùng λ logarit, --plain-lambda không có tác dụng.")
        model.use_log_lambda = False  # quay về λ = 1/N_u lúc đánh giá

    result = {}
    for name, split in (("valid", data.valid), ("test", data.test)):
        users, metrics = score_per_user(model, data, split, config.device, config.batch_size)
        result[f"{name}_users"] = users
        for metric, values in metrics.items():
            result[f"{name}_{metric}"] = values
        print(f"{name}: " + ", ".join(f"{m} {v.mean():.4f}" for m, v in metrics.items()))

    # In số đã lưu trong checkpoint để đối chiếu. Khi không dùng --plain-lambda, hai dòng phải trùng.
    print(f"checkpoint epoch {saved['epoch']}: valid {saved['valid']} test {saved['test']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "_plain" if args.plain_lambda else ""
    out_path = RESULTS_DIR / f"{args.dataset}_{args.model}{suffix}.npz"
    np.savez(out_path, **result)
    print(f"đã lưu {out_path}")


if __name__ == "__main__":
    main()
