"""Chấm lại một checkpoint của code gốc `official-bipn/` (Tmall) và lưu kết quả của TỪNG người dùng.

Mục đích
--------
Code gốc chỉ in giá trị trung bình, nên không so sánh từng cặp người dùng với các bản
cải tiến được. Script này chạy đúng vòng đánh giá của code gốc (`official-bipn/trainer.py`,
hàm `Trainer.evaluate`), nhưng giữ lại kết quả từng người thay vì cộng trung bình.
Kết quả dùng làm mốc so sánh trong `ttest.py`.

Hai checkpoint dùng trong bài báo
---------------------------------
  - Epoch 33, bản tái lập (Test HR@10 0,1398):
      backups/20261025_suboptimal_results_pre_improvement/official_bipn_checkpoint/model2026-10-17 13_56_43.pth
  - Epoch 47, chạy lại với patience 10, chính là dòng "BIPN-Aligned" Tmall trong Bảng 2 (Test HR@10 0,1410):
      backups/20261027_pre_architecture_alignment_and_lambda_improvement/official_bipn_rerun/model2026-10-26 01_09_33.pth
Hai file .pth không nằm trong git (bị .gitignore), phải chép từ máy đã train.

Cách chạy (từ thư mục gốc repo, dùng Python của bipn/.venv)
-----------------------------------------------------------
    bipn\\.venv\\Scripts\\python.exe significance\\per_user_official.py --checkpoint "<đường dẫn .pth>" --name official_ep33

Cần có sẵn các file phụ của code gốc trong `data/Tmall` (pos_sampling.txt, *_dict.txt, all_dict.txt).
Nếu chưa có, chạy một lần trong `data/Tmall`:  ..\\..\\bipn\\.venv\\Scripts\\python.exe data_process.py
Kết quả lưu vào `significance/results/tmall_{name}.npz`.
"""

import argparse
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = ROOT / "official-bipn"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Dùng lại đúng code gốc để dựng dữ liệu, mô hình và công thức HR/NDCG.
sys.path.insert(0, str(OFFICIAL_DIR))
from data_set import DataSet  # noqa: E402
from metrics import hit_, ndcg_  # noqa: E402
from model import BIPN  # noqa: E402

# Siêu tham số chép nguyên từ dòng "Namespace(...)" đầu file log của hai lần chạy
# (official-bipn/log/model/tmall_enb_64_2026-10-17 13_56_43.log và log ngày 2026-10-26).
# Phải trùng với lúc train thì mới nạp được checkpoint và ra đúng số.
ARGS = Namespace(
    embedding_size=64, reg_weight=0.0001, log_reg=0.3, layers=2, node_dropout=0.75, message_dropout=0.25,
    omega=1, data_name="tmall", behaviors=["click", "collect", "cart", "buy"], loss_type="bpr", neg_count=4,
    if_load_model=False, gpu_no=1, topk=[10, 20, 50, 80], metrics=["hit", "ndcg"], lr=0.0001, decay=0.0,
    batch_size=1024, test_batch_size=1024, min_epoch=5, epochs=200, model_path=str(OFFICIAL_DIR / "check_point"),
    check_point="", model_name="model", device="cuda:0", data_path=str(ROOT / "data" / "Tmall"), TIME="eval",
)

KS = (10, 20)


@torch.no_grad()
def score_per_user(model, dataset, split_dataset, gt_interacts, gt_length):
    """Chép vòng lặp của Trainer.evaluate trong code gốc, trả về kết quả từng người dùng.

    gt_interacts: dict {mã người dùng dạng chuỗi: [các món cần đoán đúng]}.
    gt_length: số món cần đoán của từng người, cùng thứ tự với split_dataset.
    """
    train_items = dataset.train_behavior_dict[ARGS.behaviors[-1]]  # món đã mua trong train
    users, masks = [], []
    for batch in DataLoader(split_dataset, batch_size=ARGS.test_batch_size):  # không xáo trộn
        batch = batch.to(ARGS.device)
        scores = model.full_predict(batch)
        for index, user in enumerate(batch):
            user_scores = scores[index]
            items = train_items.get(str(user.item()), None)
            if items is not None:
                user_scores[items] = -np.inf  # loại món đã mua, như code gốc
            _, top = torch.topk(user_scores, max(ARGS.topk), dim=-1)
            # mask[i] = True nếu món ở vị trí i là món cần đoán.
            masks.append(np.isin(top.to("cpu"), gt_interacts[str(user.item())]))
            users.append(int(user.item()))

    masks = np.array(masks)
    # hit_ và ndcg_ của code gốc trả về ma trận [người dùng, k]; cột k-1 là giá trị @k của từng người.
    hit = hit_(masks, gt_length)
    ndcg = ndcg_(masks, gt_length)
    metrics = {f"HR@{k}": hit[:, k - 1].astype(float) for k in KS}
    metrics.update({f"NDCG@{k}": ndcg[:, k - 1] for k in KS})
    return np.array(users), metrics


def main():
    parser = argparse.ArgumentParser(description="Chấm checkpoint official-bipn theo từng người dùng (Tmall)")
    parser.add_argument("--checkpoint", required=True, help="Đường dẫn file .pth của official-bipn")
    parser.add_argument("--name", required=True, help="Tên ngắn cho file kết quả, ví dụ official_ep33")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # để in được chữ tiếng Việt trên Windows

    if not torch.cuda.is_available():
        raise SystemExit("Code gốc chạy trên cuda:0. Máy này không thấy GPU.")

    dataset = DataSet(ARGS)
    model = BIPN(ARGS, dataset).to(ARGS.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=ARGS.device))
    model.eval()
    # Code gốc lưu tạm embedding người dùng; Trainer xóa bộ đệm này trước khi chấm valid,
    # rồi chấm test bằng chính bộ đệm đó. Làm giống vậy để ra cùng kết quả.
    model.storage_user_embeddings = None
    model.storage_item_embeddings = None

    result = {}
    splits = (
        ("valid", dataset.validate_dataset(), dataset.validation_interacts, dataset.validation_gt_length),
        ("test", dataset.test_dataset(), dataset.test_interacts, dataset.test_gt_length),
    )
    for name, split_dataset, gt_interacts, gt_length in splits:
        users, metrics = score_per_user(model, dataset, split_dataset, gt_interacts, gt_length)
        result[f"{name}_users"] = users
        for metric, values in metrics.items():
            result[f"{name}_{metric}"] = values
        # Code gốc làm tròn 4 chữ số khi ghi log; so với dòng "validate/test N" trong log.
        print(f"{name}: " + ", ".join(f"{m} {v.mean():.4f}" for m, v in metrics.items()))

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"tmall_{args.name}.npz"
    np.savez(out_path, **result)
    print(f"đã lưu {out_path}")


if __name__ == "__main__":
    main()
