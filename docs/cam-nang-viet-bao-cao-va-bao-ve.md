# Cẩm nang viết báo cáo và bảo vệ đề tài Topic 5
## Gợi ý đa hành vi (BIPN, SIGIR 2024)
### Môn học: Chuyên đề Hệ thống Thông tin Thông minh (CTH004). Giảng viên: PGS.TS. Nguyễn Thái Nghe

> Cập nhật 14/12/2026 theo bản bài báo hiện tại (`paper/main.tex`, 17 trang). Mọi số liệu dưới đây đã được đối chiếu với log, checkpoint hoặc dữ liệu. Danh sách các thay đổi trong bài nằm ở [memory.md](memory.md), nhật ký ngày 14/12/2026. Các điểm còn chờ xác nhận nằm ở [cau-hoi-can-xac-nhan.md](cau-hoi-can-xac-nhan.md).

---

## Mục lục
1. [Bản đồ tệp và minh chứng trong repo](#1-bản-đồ-tệp-và-minh-chứng-trong-repo)
2. [Bộ số liệu thực nghiệm](#2-bộ-số-liệu-thực-nghiệm)
3. [Thông điệp chính của bài](#3-thông-điệp-chính-của-bài)
4. [Tóm tắt nguyên nhân của các kết quả](#4-tóm-tắt-nguyên-nhân-của-các-kết-quả)
5. [Các hình trong bài và cách vẽ lại](#5-các-hình-trong-bài-và-cách-vẽ-lại)
6. [Câu hỏi thường gặp khi bảo vệ](#6-câu-hỏi-thường-gặp-khi-bảo-vệ)
7. [Biên dịch PDF](#7-biên-dịch-pdf)

---

## 1. Bản đồ tệp và minh chứng trong repo

```text
CTH004_Nhom4/
├── paper/
│   ├── main.tex, main.pdf, refs.bib   Bài báo (mẫu Springer LNCS)
│   └── fig_*_vi.pdf / fig_*_en.pdf    Hình của bài (bài dùng bản _vi)
├── bipn/                              Khung BIPN của nhóm
│   ├── checkpoints/, logs/            Checkpoint và log Hướng 2 (không có trong git, chép từ máy train)
│   ├── main.py                        Train, --eval để chấm lại, --resume để chạy tiếp
│   └── run_pipeline.py                Chạy lần lượt các mô hình
├── official-bipn/                     Code gốc của tác giả BIPN (đã sửa để chạy được, xem SUA-DOI.md)
│   └── log/model/                     Log lần chạy tái lập trên Tmall (epoch 33)
├── backups/                           Log và checkpoint các lần chạy cũ; file .pt/.pth không có trong git
│   ├── 20261025_*/                    Hướng 1 và checkpoint official-bipn epoch 33
│   ├── 20261027_*/                    official-bipn chạy lại với patience 10 (dòng BIPN-Aligned trên Tmall)
│   └── 20261214_paper_1/2/3_*/        Ba bản backup bài báo (bản gốc trên git, bản sửa số liệu, bản sửa câu chữ)
├── significance/                      Tính p-value: chấm theo từng người dùng rồi paired t-test
├── visualization/
│   ├── generate_figures.py            Vẽ 7 hình của bài (vi và en)
│   ├── compute_graph_stats.py         Đo cấu trúc đồ thị từ dữ liệu
│   ├── compute_alignment_uniformity.py Đo alignment/uniformity từ checkpoint
│   └── data/*.json                    Kết quả đo dùng cho hình
└── docs/                              Tài liệu của nhóm (hướng dẫn chạy, cải tiến, memory, câu hỏi cần xác nhận)
```

---

## 2. Bộ số liệu thực nghiệm

### 2.1. Thống kê dữ liệu (Bảng 1 của bài)

| Chỉ số | Tmall | Retailrocket |
| :--- | ---: | ---: |
| Người dùng / món hàng | 41.738 / 11.953 | 11.719 / 31.839 |
| Xem (`click`/`view`) | 1.813.498 (81,75%) | 88.304 (73,78%) |
| Lưu yêu thích (`collect`) | 221.514 (9,99%) | — |
| Giỏ hàng (`cart`) | 1.996 (0,09%) | 22.716 (18,98%) |
| Mua (`buy`) | 181.428 (8,18%) | 8.666 (7,24%) |
| Tổng tương tác huấn luyện | 2.218.436 | 119.686 |
| Xác thực / kiểm tra | 74.158 / 31.572 | 885 / 11.719 |
| Số lượt mua trung bình mỗi người | 4,35 | 0,74 |
| Độ thưa hành vi mua | 99,96% | 99,98% |

Hai đặc điểm cần nhớ của Retailrocket:
- 81,4% người dùng (9.545/11.719) không có lượt mua nào trong tập huấn luyện, vì lượt mua duy nhất của họ đã được tách vào tập kiểm tra.
- 85,6% món hàng của tập kiểm tra (10.035/11.719) đã có trong giỏ hàng của chính người dùng đó ở tập huấn luyện. Vì vậy HR@10 kiểm tra khoảng 0,86 phần lớn phản ánh tín hiệu giỏ hàng.

### 2.2. Kết quả (Bảng 2 của bài)

Valid là HR@10 trên tập xác thực; bốn cột còn lại là trên tập kiểm tra.

| Bộ dữ liệu | Mô hình | Epoch | Valid HR@10 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Tmall | BIPN, công bố gốc | — | — | 0,1414 | 0,0741 | 0,2033 | 0,0898 |
| Tmall | `official-bipn` (pat=5) | 33 | 0,2245 | 0,1398 | 0,0736 | 0,2000 | 0,0884 |
| Tmall | Hướng 1: LightGCN-Base | 20 | 0,0236 | 0,0141 | 0,0070 | 0,0197 | 0,0083 |
| Tmall | Hướng 1: BIPN-InvLearned | 1 | 0,0154 | 0,0089 | 0,0045 | 0,0132 | 0,0055 |
| Tmall | Hướng 1: BIPN-InvWeight | 4 | 0,0120 | 0,0071 | 0,0032 | 0,0127 | 0,0046 |
| Tmall | Hướng 2: LightGCN-Aligned | 56 | 0,0595 | 0,0369 | 0,0199 | 0,0492 | 0,0229 |
| Tmall | Hướng 2: BIPN-Aligned (`official-bipn`, pat=10) | 47 | 0,2268 | 0,1410 | 0,0732 | 0,2032 | 0,0884 |
| Tmall | Hướng 2: **BIPN-Learned** | 47 | 0,2391 | 0,1460 | 0,0772 | 0,2075 | 0,0923 |
| Tmall | Hướng 2: **BIPN-Weighted** | 58 | 0,2397 | 0,1472 | 0,0771 | 0,2108 | 0,0928 |
| Retailrocket | Hướng 1: LightGCN-Base | 1 | 0,0000 | 0,0003 | 0,0001 | 0,0007 | 0,0002 |
| Retailrocket | Hướng 1: BIPN-Base | 1 | 0,0814 | 0,1275 | 0,0901 | 0,1515 | 0,0962 |
| Retailrocket | Hướng 1: BIPN-InvWeight | 1 | 0,0757 | 0,1229 | 0,0865 | 0,1482 | 0,0929 |
| Retailrocket | Hướng 2: LightGCN-Aligned | 12 | 0,0226 | 0,0046 | 0,0035 | 0,0055 | 0,0037 |
| Retailrocket | Hướng 2: BIPN-Aligned | 5 | 0,4983 | 0,8571 | 0,7451 | 0,8787 | 0,7506 |
| Retailrocket | Hướng 2: **BIPN-Weighted** | 2 | 0,5198 | 0,8590 | 0,7459 | 0,8805 | 0,7513 |
| Retailrocket | Hướng 2: **BIPN-Learned** | 4 | 0,5198 | 0,8599 | 0,7462 | 0,8805 | 0,7514 |

### 2.3. Kiểm định thống kê (paired t-test hai phía trên từng người dùng)

| So sánh | Chỉ số | Kết quả |
| :--- | :--- | :--- |
| Tmall: Weighted so với `official-bipn` (Ep 33) | Test HR@10 | t = 3,39; p = 7,0×10⁻⁴ |
| Tmall: Weighted so với BIPN-Aligned (Ep 47) | Test HR@10 | t = 2,80; p = 5,2×10⁻³ |
| Tmall: Learned so với `official-bipn` / BIPN-Aligned | Test HR@10 | p = 4,7×10⁻³ / p = 0,024 |
| Tmall: cùng checkpoint Weighted, λ logarit so với λ = 1/N_u | Test HR@10: 0,1447 → 0,1472 | t = 3,74; p = 1,8×10⁻⁴ |
| Tmall: Weighted so với Learned | Test HR@10 | p = 0,45 (không khác nhau) |
| Retailrocket: Learned so với BIPN-Aligned | Valid HR@10 / Test HR@10 | p = 3,0×10⁻³ / p = 2,1×10⁻³ |
| Retailrocket: Weighted so với BIPN-Aligned | Test HR@10 | p = 0,0445 |

Dấu sao trong Bảng 2 so với `official-bipn` (Ep 33) trên Tmall và so với BIPN-Aligned trên Retailrocket. Cách tính lại: xem mục 6, câu 7.

---

## 3. Thông điệp chính của bài

Khi viết hoặc thuyết trình, nên giữ đúng mức của các kết luận sau:

1. **Tái lập được BIPN.** Code gốc chạy lại trên Tmall đạt Test HR@10 0,1398 (patience 5) và 0,1410 (patience 10), sát mức công bố 0,1414.
2. **Đa hành vi hơn hẳn đơn hành vi.** BIPN cao hơn LightGCN 4,0–9,9 lần trên Tmall và 186–425 lần trên Retailrocket. Trên Retailrocket, đồ thị chỉ có cạnh mua rất rời rạc (GCC 13,3% số đỉnh); gộp thêm hành vi phụ thì GCC lên 98,0%.
3. **Hướng 1 không hiệu quả.** Trọng số nghịch đảo tần suất trên khung chưa đồng bộ làm Test HR@10 trên Tmall giảm từ 0,1398 xuống 0,0071, đồng thời embedding người dùng co cụm (uniformity −1,12 so với −3,80). Trên Retailrocket chỉ giảm nhẹ (0,1275 xuống 0,1229).
4. **Hướng 2 cải thiện có ý nghĩa thống kê, nhưng ở mức vừa phải.** Trên Tmall: 0,1398 lên 0,1472 (khoảng +5%), cao hơn mức công bố gốc. **Phần lớn mức tăng đến từ hệ số λ logarit khi xếp hạng.** Trọng số hành vi (Weighted, Learned) chỉ nằm trong khoảng 0,98–1,01 nên gần như không tác động.
5. **Bước đồng bộ khung không phải đóng góp mới.** Chuẩn hóa L2 từng tầng và kết nối dư là sửa khung `bipn/` cho giống code gốc. Mức tăng 0,1275 lên 0,8571 trên Retailrocket đến từ việc sửa sai lệch này.
6. **Hạn chế cần nói rõ:**
   - Retailrocket "dễ" vì 85,6% món cần đoán đã nằm trong giỏ hàng.
   - Không có lần chạy BIPN-Base trên Tmall, nên chưa tách được nguyên nhân co cụm ở Hướng 1.
   - Mỗi cấu hình chỉ chạy một hạt giống ngẫu nhiên.

Không nên dùng các cách nói như "vượt trội tuyệt đối", "chứng minh hoàn toàn", "xác thực 100%".

---

## 4. Tóm tắt nguyên nhân của các kết quả

```mermaid
flowchart TD
    subgraph Data["Đặc điểm dữ liệu"]
        D1["Tmall: click/cart = 908:1"]
        D2["Retailrocket: đồ thị mua rời rạc, GCC 13,3%"]
        D3["Retailrocket: 85,6% món test đã có trong giỏ hàng"]
    end
    subgraph Result["Kết quả quan sát"]
        R1["LightGCN trên Retailrocket gần như không gợi ý đúng"]
        R2["Hướng 1 trên Tmall: trọng số giỏ hàng x370,5, HR@10 giảm còn 0,0071"]
        R3["Retailrocket: HR@10 test cao, chênh lệch giữa các biến thể nhỏ"]
        R4["Hướng 2: tăng có ý nghĩa, chủ yếu nhờ λ logarit khi xếp hạng"]
    end
    D2 ==> R1
    D1 ==> R2
    D3 ==> R3
```

---

## 5. Các hình trong bài và cách vẽ lại

### 5.1. Bảy hình trong bài

Mỗi hình có bản tiếng Việt (`_vi`, bài đang dùng) và tiếng Anh (`_en`). Mỗi bản có cả PDF (cho bài) và PNG 300 dpi (cho slide). Hai bản được sinh từ cùng một bộ số; chỉ khác nhãn chữ và dấu thập phân.

| Hình | Tệp | Nội dung | Nguồn số liệu |
| :---: | :--- | :--- | :--- |
| 1 | `fig_behavior_distribution` | Tỷ lệ các hành vi trên Tmall và Retailrocket | Bảng 1 |
| 2 | `fig_convergence_curve` | (a) Hàm mất mát, (b) Valid HR@20 của `official-bipn` và BIPN-Weighted trên Tmall | Log thật của hai lần chạy |
| 3 | `fig_performance_metrics` | Kết quả hai hướng trên Tmall (a, b) và Retailrocket (c, d) | Bảng 2 |
| 4 | `fig_adv1_graph_connectivity` | Phân bố bậc đỉnh và GCC khi chỉ dùng cạnh mua so với gộp mọi hành vi | Đo từ dữ liệu (`compute_graph_stats.py`) |
| 5 | `fig_sparsity_robustness` | Số lượt mua trung bình mỗi người | Bảng 1 |
| 6 | `fig_relative_gain_ablation` | (a) Tỷ số HR@10 BIPN/LightGCN, (b) mức thay đổi Test HR@10 của hai hướng | Bảng 2 |
| 7 | `fig_adv3_alignment_uniformity` | Alignment/uniformity của embedding nền | Đo từ checkpoint (`compute_alignment_uniformity.py`) |

Lưu ý khi trình bày:
- **Hình 4:** trên Tmall, đồ thị mua vốn đã liên thông 97,1%, nên độ liên thông không giải thích được khoảng cách BIPN–LightGCN trên Tmall.
- **Hình 7:** Hướng 2 có embedding gần như trùng với `official-bipn`, vì λ logarit chỉ tác động lúc xếp hạng. LightGCN-Aligned có alignment tốt nhất nhưng HR@10 thấp, nên hai đại lượng này không đủ để giải thích chất lượng xếp hạng.
- **Hai hình `fig_adv2_user_stratification` và `fig_adv4_radar_synergy` không dùng trong bài và không nên đưa vào slide.** Số liệu trong hai hình này là số gõ tay, không tính từ dữ liệu hay checkpoint.

### 5.2. Lệnh vẽ lại

Chạy từ thư mục gốc repo, trong PowerShell. Script vẽ cần `matplotlib` và `numpy`. Môi trường `bipn\.venv` không có `matplotlib`, nên dùng một bản Python có cài sẵn thư viện này; nếu máy chưa có, cài bằng `python -m pip install matplotlib numpy`. Hai script đo dùng `bipn\.venv` vì cần PyTorch.

```powershell
# Chỉ cần chạy lại khi dữ liệu hoặc checkpoint thay đổi
bipn\.venv\Scripts\python.exe visualization\compute_graph_stats.py
bipn\.venv\Scripts\python.exe visualization\compute_alignment_uniformity.py

# Vẽ 7 hình của bài (vi và en) vào paper\
python visualization\generate_figures.py
```

`compute_alignment_uniformity.py` cần đủ checkpoint trong `bipn\checkpoints\` và `backups\` (xem mục 1).

---

## 6. Câu hỏi thường gặp khi bảo vệ

### Câu 1: Vì sao LightGCN trên Retailrocket thấp như vậy (HR@10 0,0003 và 0,0046)?
*"Retailrocket chỉ có 8.666 lượt mua cho 11.719 người dùng, bình quân 0,74 lượt mỗi người. Nếu chỉ dùng cạnh mua, 80,6% số đỉnh của đồ thị không có cạnh nào và thành phần liên thông lớn nhất chỉ chứa 13,3% số đỉnh, nên thông tin gần như không lan truyền được qua các tầng GCN. BIPN gộp thêm hơn 110.000 lượt xem và giỏ hàng, khi đó thành phần liên thông lớn nhất chứa 98,0% số đỉnh."*

### Câu 2: Vì sao Hướng 1 làm kết quả trên Tmall giảm mạnh?
*"Trọng số nghịch đảo tần suất chia cho số mẫu của từng hành vi. Trên Tmall, giỏ hàng chỉ có 1.996 lượt so với 1.813.498 lượt xem, nên mỗi mẫu giỏ hàng bị nhân trọng số khoảng 370,5 lần. Khi đó HR@10 giảm còn 0,0071, và đo trên checkpoint thấy embedding người dùng co cụm (uniformity −1,12 so với −3,80 của bản tái lập). Trên Retailrocket, trọng số này chỉ khoảng 2,1 nên kết quả giảm nhẹ. Do nhóm không chạy BIPN-Base trên Tmall, nên chưa tách được bao nhiêu phần do trọng số và bao nhiêu phần do khung cơ sở chưa đồng bộ."*

### Câu 3: Hướng 2 cải tiến cụ thể là gì, và phần nào thực sự có tác dụng?
*"Hướng 2 có ba phần. Một là đồng bộ khung `bipn/` với code gốc; đây là sửa lỗi cài đặt, không phải đóng góp mới. Hai là hệ số λ logarit chỉ dùng khi xếp hạng: λ = 1/(1 + log₂(N_u + 1)), trong khi lúc huấn luyện vẫn dùng 1/N_u. Ba là trọng số hành vi cố định hoặc học được. Kiểm tra bằng cách chấm lại cùng checkpoint Weighted với λ = 1/N_u cho thấy HR@10 giảm từ 0,1472 về 0,1447 (p = 1,8×10⁻⁴). Trong khi đó, Weighted và Learned không khác nhau có ý nghĩa (p = 0,45), và trọng số sau huấn luyện chỉ nằm trong khoảng 0,98–1,01. Vì vậy phần có tác dụng chính là λ logarit."*

### Câu 4: Vì sao lại dùng λ khác nhau giữa huấn luyện và xếp hạng?
*"Khi huấn luyện BPR, món dương được lấy từ chính lịch sử mua dùng để tính biểu diễn sở thích của người dùng, nên món đó đã nằm sẵn trong tổng. Nếu tăng trọng số nhánh sở thích lúc huấn luyện, mô hình có nguy cơ học thuộc chính mẫu đang dự đoán. Khi xếp hạng, các món ứng viên không nằm trong lịch sử, nên có thể tăng trọng số nhánh này. Ví dụ với người dùng có một lượt mua, quy tắc gốc cho λ = 1, tức bỏ hẳn nhánh sở thích, còn λ logarit cho λ = 0,5. Bài gốc BIPN, Mục 4.4, cũng nhận định quy tắc 1/N_u chưa tối ưu với nhiều người dùng."*

### Câu 5: Vì sao HR@10 trên Retailrocket cao (khoảng 0,86) nhưng mức cải thiện lại nhỏ?
*"Có hai lý do. Thứ nhất, 85,6% món trong tập kiểm tra đã có trong giỏ hàng của chính người dùng, nên bài toán khá dễ. Thứ hai, 81,4% người dùng tập kiểm tra không có lượt mua trong tập huấn luyện. Với họ, λ logarit bằng 1, giống quy tắc gốc, nên không có gì thay đổi. Trên tập xác thực, mọi người dùng đều có lịch sử mua, nên mức tăng rõ hơn: 0,4983 lên 0,5198."*

### Câu 6: Dòng BIPN-Aligned trên Tmall là mô hình gì?
*"Đó là lần chạy lại code gốc `official-bipn` với độ kiên nhẫn dừng sớm 10 epoch, đạt đỉnh ở epoch 47 (Test HR@10 0,1410). Trên Retailrocket, BIPN-Aligned là khung `bipn/` của nhóm sau khi đã đồng bộ với code gốc."*

### Câu 7: Các p-value được tính thế nào, và có tính lại được không?
*"Nhóm dùng paired t-test hai phía, ghép cặp theo từng người dùng trên cùng tập kiểm tra. Ví dụ, với mỗi người dùng, so xem mô hình A và mô hình B có gợi ý trúng hay không. Các script nằm trong thư mục `significance/`: `per_user_bipn.py` chấm checkpoint của `bipn/`, `per_user_official.py` chấm checkpoint của code gốc, và `ttest.py` tính t và p. Mọi p-value trong bài đã được tính lại khớp."*

```powershell
bipn\.venv\Scripts\python.exe significance\per_user_bipn.py --dataset tmall --model weighted
bipn\.venv\Scripts\python.exe significance\per_user_official.py --checkpoint "backups\20261025_suboptimal_results_pre_improvement\official_bipn_checkpoint\model2026-10-17 13_56_43.pth" --name official_ep33
bipn\.venv\Scripts\python.exe significance\ttest.py significance\results\tmall_official_ep33.npz significance\results\tmall_weighted.npz
```

### Câu 8: Cách chia dữ liệu Retailrocket có bị rò rỉ dữ liệu tương lai không?
*"Không. Theo `bipn/prepare_retailrocket.py`: lượt mua cuối cùng của mỗi người dùng được đưa vào tập kiểm tra; lượt mua áp chót vào tập xác thực nếu người đó có từ ba lượt mua trở lên. Lượt xem và lượt thêm vào giỏ chỉ được giữ trong tập huấn luyện nếu xảy ra trước lượt mua sớm nhất bị tách ra."*

### Câu 9: Dừng sớm và chọn epoch tốt nhất hoạt động thế nào?
*"Code gốc chọn epoch có Valid Hit@20 cao nhất và dừng khi 5 epoch liên tiếp không cải thiện, nên bản tái lập dừng ở epoch 38 và lấy epoch 33. Khung `bipn/` chọn theo Valid HR@10, nếu bằng nhau thì xét NDCG@10. Độ kiên nhẫn là 5 epoch với Hướng 1 và với Hướng 2 trên Retailrocket, 10 epoch với Hướng 2 trên Tmall. Khung `bipn/` có thêm `--resume` để dừng rồi chạy tiếp mà kết quả không đổi."*

### Câu 10: Nhóm tối ưu code thế nào để chạy được trên laptop?
*"Theo báo cáo bước 4 của nhóm (`docs/bao-cao-tong-ket-buoc-4.md`) và `official-bipn/SUA-DOI.md`: đưa ma trận kề lên GPU một lần lúc khởi tạo thay vì chép lại mỗi lần lan truyền, đổi tra cứu mẫu âm từ `np.isin` sang `set`, và bật `pin_memory`. Thời gian mỗi epoch của code gốc trên Tmall giảm từ khoảng 16,5 phút xuống khoảng 6,2 phút. Log sau tối ưu ghi khoảng 5,4–5,6 phút huấn luyện cộng khoảng 0,7 phút chấm điểm mỗi epoch. Các thay đổi này không làm thay đổi công thức của mô hình."*

---

## 7. Biên dịch PDF

### 7.1. Trên máy (MiKTeX hoặc TeX Live)

```powershell
cd paper
latexmk -pdf main.tex
```

Bài dùng 7 hình bản `_vi`: `fig_behavior_distribution_vi.pdf`, `fig_convergence_curve_vi.pdf`, `fig_performance_metrics_vi.pdf`, `fig_adv1_graph_connectivity_vi.pdf`, `fig_sparsity_robustness_vi.pdf`, `fig_relative_gain_ablation_vi.pdf`, `fig_adv3_alignment_uniformity_vi.pdf`.

### 7.2. Trên Overleaf

1. Bản trên Overleaf của nhóm được sửa lần cuối ngày 27/10/2026, cũ hơn bản trong repo. Trước khi biên dịch, cần tải lên `main.tex` mới nhất, cùng `refs.bib` và 7 hình ở trên.
2. Chọn **Compiler: pdfLaTeX** và **Main document: main.tex**.
3. Bấm **Recompile**, rồi kiểm tra tiêu đề, tác giả, hai bảng, bảy hình và danh mục tài liệu tham khảo.
