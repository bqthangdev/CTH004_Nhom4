"""Tính Alignment và Uniformity (Wang & Isola, ICML 2020) từ checkpoint thật, ghi ra JSON cho hình.

Mục đích
--------
Hình "không gian pha alignment/uniformity" trong bài trước đây dùng tọa độ gõ tay. Script này
đo hai đại lượng trực tiếp trên embedding của các mô hình đã train, để hình và văn bản dùng số thật.

Định nghĩa dùng trong script (giống công thức trong bài, Mục Thảo luận)
---------------------------------------------------------------------
  - Embedding được đo: biểu diễn nền sau đồ thị toàn cục của BIPN (đầu ra `all_gcn` trong `bipn/`,
    `global_Graph` trong `official-bipn/`); với LightGCN là embedding cuối của mô hình.
    Mỗi vector được chuẩn hóa L2 về độ dài 1 trước khi đo.
  - Alignment = trung bình ||u - i||^2 trên mọi cặp (người dùng, món) có hành vi MUA trong tập train.
    Càng nhỏ càng tốt: người dùng nằm gần các món họ đã mua.
  - Uniformity = log trung bình exp(-2 ||u - u'||^2) trên 1.000.000 cặp người dùng chọn ngẫu nhiên
    (hạt giống 2021). Càng âm càng tốt: các người dùng trải đều, không dồn về một chỗ.
    Script cũng ghi uniformity của món hàng để tham khảo.

Các nhóm mô hình và code tương ứng
---------------------------------
  - Hướng 2 (`bipn/checkpoints/`): chạy bằng code `bipn/` hiện tại.
  - Hướng 1 (`backups/20261025_suboptimal_results_pre_improvement/bipn_checkpoints/`): train bằng code
    `bipn/` cũ ở commit c0bec20. Script tự trích code đó từ git ra thư mục tạm (`git archive`),
    không đụng vào code hiện tại. Đã kiểm tra code cũ chấm lại đúng số trong log.
  - BIPN gốc (`official-bipn`): hai file .pth trong `backups/` (epoch 33 và epoch 47).
Checkpoint và file .pth không nằm trong git; phải chép từ máy đã train.

Cách chạy (từ thư mục gốc repo)
------------------------------
    bipn\\.venv\\Scripts\\python.exe visualization\\compute_alignment_uniformity.py
Kết quả: `visualization/data/alignment_uniformity.json`. Mất vài phút trên GPU.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data" / "alignment_uniformity.json"
OLD_COMMIT = "c0bec20"  # code bipn/ dùng để train các checkpoint Hướng 1
B1 = ROOT / "backups" / "20261025_suboptimal_results_pre_improvement" / "bipn_checkpoints"
B2 = ROOT / "backups" / "20261027_pre_architecture_alignment_and_lambda_improvement" / "official_bipn_rerun"
OFFICIAL_33 = ROOT / "backups" / "20261025_suboptimal_results_pre_improvement" / "official_bipn_checkpoint" / "model2026-10-17 13_56_43.pth"
OFFICIAL_47 = B2 / "model2026-10-26 01_09_33.pth"
CURRENT = ROOT / "bipn" / "checkpoints"

# (bộ dữ liệu, nhãn trong hình, loại code, file checkpoint, tên mô hình trong bipn/)
JOBS = [
    ("tmall", "BIPN tái lập (official-bipn, Ep 33)", "official", OFFICIAL_33, None),
    ("tmall", "BIPN-Aligned (official-bipn, Ep 47)", "official", OFFICIAL_47, None),
    ("tmall", "LightGCN-Base", "old", B1 / "tmall_lightgcn.pt", "lightgcn"),
    ("tmall", "BIPN-InvWeight (Hướng 1)", "old", B1 / "tmall_weighted.pt", "weighted"),
    ("tmall", "LightGCN-Aligned", "current", CURRENT / "tmall_lightgcn.pt", "lightgcn"),
    ("tmall", "BIPN-Weighted (Hướng 2)", "current", CURRENT / "tmall_weighted.pt", "weighted"),
    ("tmall", "BIPN-Learned (Hướng 2)", "current", CURRENT / "tmall_learned.pt", "learned"),
    ("retailrocket", "LightGCN-Base", "old", B1 / "retailrocket_lightgcn.pt", "lightgcn"),
    ("retailrocket", "BIPN-Base (Hướng 1)", "old", B1 / "retailrocket_bipn.pt", "bipn"),
    ("retailrocket", "BIPN-InvWeight (Hướng 1)", "old", B1 / "retailrocket_weighted.pt", "weighted"),
    ("retailrocket", "LightGCN-Aligned", "current", CURRENT / "retailrocket_lightgcn.pt", "lightgcn"),
    ("retailrocket", "BIPN-Aligned", "current", CURRENT / "retailrocket_bipn.pt", "bipn"),
    ("retailrocket", "BIPN-Weighted (Hướng 2)", "current", CURRENT / "retailrocket_weighted.pt", "weighted"),
    ("retailrocket", "BIPN-Learned (Hướng 2)", "current", CURRENT / "retailrocket_learned.pt", "learned"),
]
DATA = {"tmall": ROOT / "data" / "Tmall", "retailrocket": ROOT / "data" / "retailrocket"}


# ---------------------------------------------------------------------------
# Phần đo, chạy trong tiến trình con (mỗi mô hình một tiến trình, vì code cũ,
# code mới và code gốc có module trùng tên như model.py, data.py).
# ---------------------------------------------------------------------------
def measure(user_e, item_e, pairs_u, pairs_i, n_users):
    import torch
    import torch.nn.functional as F

    u = F.normalize(user_e, dim=-1)
    i = F.normalize(item_e, dim=-1)
    pu = torch.as_tensor(pairs_u, device=u.device)
    pi = torch.as_tensor(pairs_i, device=u.device)
    align = ((u[pu] - i[pi]) ** 2).sum(-1).mean().item()

    gen = torch.Generator(device="cpu").manual_seed(2021)

    def uniform(x, low, high):
        a = torch.randint(low, high, (1_000_000,), generator=gen).to(x.device)
        b = torch.randint(low, high, (1_000_000,), generator=gen).to(x.device)
        d2 = ((x[a] - x[b]) ** 2).sum(-1)
        return torch.log(torch.exp(-2 * d2).mean()).item()

    # Chỉ số 0 là đệm (padding), nên lấy mẫu từ 1 trở đi.
    return {"align": align, "uniform_user": uniform(u, 1, n_users + 1), "uniform_item": uniform(i, 1, i.shape[0])}


def worker(job):
    import torch

    kind, ckpt, dataset, model_name, code_dir = job["kind"], job["ckpt"], job["dataset"], job["model"], job["code_dir"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0, code_dir)
    with torch.no_grad():
        if kind == "official":
            sys.path.insert(0, str(ROOT / "visualization"))
            sys.path.insert(0, str(ROOT / "significance"))
            import per_user_official as po  # dùng lại cấu hình của script chấm code gốc

            ds = po.DataSet(po.ARGS)
            model = po.BIPN(po.ARGS, ds).to(po.ARGS.device)
            model.load_state_dict(torch.load(ckpt, map_location=po.ARGS.device))
            model.eval()
            allv = model.global_Graph(torch.cat([model.user_embedding.weight, model.item_embedding.weight], 0))
            user_e, item_e = torch.split(allv, [model.n_users + 1, model.n_items + 1])
            buy = ds.train_behavior_dict["buy"]
            pairs = [(int(u), int(i)) for u, items in buy.items() for i in items]
            n_users = model.n_users
        else:
            from config import DATASETS, Config
            from data import load_dataset
            from main import _build_model

            saved = torch.load(ckpt, map_location="cpu", weights_only=False)
            config = Config()
            config.device = device
            config.embedding_size = saved["embedding_size"]
            config.n_layers = saved["n_layers"]
            data = load_dataset(str(DATA[dataset]), DATASETS[dataset])
            model = _build_model(model_name, data, config).to(device)
            model.load_state_dict(saved["state"])
            model.eval()
            user_e, item_e = model.encode()[:2]
            pairs = [(u, i) for u, items in data.train[data.target].items() for i in items]
            n_users = data.n_users
        result = measure(user_e, item_e, [p[0] for p in pairs], [p[1] for p in pairs], n_users)
    print("RESULT " + json.dumps(result))


# ---------------------------------------------------------------------------
# Phần điều phối, chạy trong tiến trình chính.
# ---------------------------------------------------------------------------
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    missing = [str(j[3]) for j in JOBS if not Path(j[3]).is_file()]
    if missing:
        raise SystemExit("Thiếu checkpoint:\n  " + "\n  ".join(missing))

    with tempfile.TemporaryDirectory() as tmp:
        # Trích code bipn/ cũ từ git, chỉ để đọc checkpoint Hướng 1.
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", OLD_COMMIT, "bipn"], check=True, capture_output=True)
        subprocess.run(["tar", "-x", "-C", tmp], input=archive.stdout, check=True)
        code_dirs = {"old": str(Path(tmp) / "bipn"), "current": str(ROOT / "bipn"), "official": str(ROOT / "official-bipn")}

        results = []
        for dataset, label, kind, ckpt, model_name in JOBS:
            job = {"kind": kind, "ckpt": str(ckpt), "dataset": dataset, "model": model_name, "code_dir": code_dirs[kind]}
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", json.dumps(job)],
                capture_output=True, text=True, encoding="utf-8", cwd=code_dirs[kind],
            )
            line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
            if proc.returncode != 0 or not line:
                raise SystemExit(f"Lỗi khi đo {dataset} {label}:\n{proc.stderr[-2000:]}")
            value = json.loads(line[0][7:])
            results.append({"dataset": dataset, "label": label, **value})
            print(f"{dataset:13} {label:40} align {value['align']:.3f}  uniform(user) {value['uniform_user']:.3f}"
                  f"  uniform(item) {value['uniform_item']:.3f}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"đã lưu {OUT}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(json.loads(sys.argv[2]))
    else:
        main()
