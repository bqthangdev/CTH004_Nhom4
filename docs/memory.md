# Ghi nhớ hiện trạng

Cập nhật 14/12/2026.

## Đã chốt

Đường làm là BIPN, SIGIR 2024, arXiv 2404.18166. Khung nằm ở `bipn/`. Code gốc nằm ở `official-bipn/`.

Bộ một là Tmall. Bộ hai là Retailrocket, chuyển bằng `bipn/prepare_retailrocket.py`. Plan: `docs/plan-bipn.md`. Từ commit `f705a09` (05/11/2026), bài có hai hướng cải tiến. Hướng 1 dùng trọng số nghịch đảo tần suất trên khung cũ. Hướng 2 gồm chuẩn hóa L2 từng tầng, kết nối dư nhánh mua, λ logarit khi xếp hạng, và trọng số hành vi bảo toàn thang đo (`weighted`, `learned`). Tổng kết số: `docs/bao-cao-tong-ket-cai-tien.md`.

Báo cáo là LNCS, `paper/main.tex`. Tác giả trên bài: Huỳnh Chí Dũng và Bành Quốc Thắng, Trường Công nghệ Thông tin, Đại học Cần Thơ. PDF biên dịch lại sau khi kéo `f705a09`: 19 trang, 655912 byte, chưa commit.

Slide báo cáo: `slide_bao_cao/CTH004_Nhom4_BaoCao.pptx`, 16 slide, kịch bản nằm trong note. Sinh lại bằng `slide_bao_cao/build/`: `python make_figures.py`, rồi `python build_slides.py`. Template gốc `slide_bao_cao/LAM-BAOCAO_20260607.pptx` giữ nguyên. Từ 14/12/2026, cả thư mục `slide_bao_cao/` nằm trong `.gitignore`, chỉ có trên máy này.

## Máy train

Máy đang mở repo, đã kiểm bằng lệnh ngày 12/10/2026: RTX 3050 Ti Laptop, 4096 MiB, driver 617.42, RAM 31,7 GB. `bipn/.venv` trên máy này lúc kiểm là torch 2.14.1+cpu.

Bản train dài do Huỳnh Chí Dũng chạy trên RTX 4050 Laptop, 6 GB, Core Ultra 9 185H, 32 GB RAM, torch 2.14.1+cu130. Đây là cấu hình ghi trong `docs/bao-cao-tong-ket-buoc-4.md`.

Máy đang mở repo đã cài `torch 2.14.1+cu130` vào `bipn/.venv` ngày 24/10/2026. GPU là RTX 3050 Ti Laptop, 4096 MiB. Batch trong code vẫn là 1024. Một epoch `--model learned` trên Tmall mất 29 phút 49 giây, đo trên code trước `f705a09`. Lần thử batch 4096 hết 14 phút 14 giây và không được giữ. Máy này không có log hay checkpoint của Hướng 2; các số Hướng 2 do Huỳnh Chí Dũng chạy.

## Dữ liệu

Bộ BIPN đã giải nén tại `data/Tmall`, `data/taobao`, `data/Yelp`, `data/ML10M`. Tmall: 41738 user, 11953 item. Retailrocket đã giải nén và chuyển tại `data/retailrocket`: 11719 user, 31839 item, train view 88304, cart 22716, buy 8666, test 11719 dòng, validation 885 dòng. Hướng dẫn tải nằm ở `docs/huong-dan-chay.md`. File dữ liệu không đưa vào git.

## Số đã ghi

Tmall BIPN gốc, epoch 33: HR@10 0,1398, NDCG@10 0,0736. Bài báo công bố 0,1414 và 0,0741. Gần, không trùng.

Tmall có trọng số, epoch 4: 0,0071 và 0,0032. Tmall LightGCN, epoch 20: 0,0141 và 0,0070.

Retailrocket BIPN, epoch 1: 0,1275 và 0,0901. Có trọng số, epoch 1: 0,1229 và 0,0865. LightGCN, epoch 1: 0,0003 và 0,0001.

Hướng 2, theo Bảng 2 của `paper/main.tex` (Test HR@10 / NDCG@10). Tmall: BIPN-Aligned epoch 47, 0,1410 / 0,0732; Learned epoch 47, 0,1460 / 0,0772; Weighted epoch 58, 0,1472 / 0,0771. Riêng λ logarit trên Weighted: 0,1447 lên 0,1472. Retailrocket: Aligned epoch 5, 0,8571 / 0,7451; Weighted epoch 2, 0,8590 / 0,7459; Learned epoch 4, 0,8599 / 0,7462. Valid HR@10 Retailrocket 0,4983 lên 0,5198.

Log code gốc nằm trong `official-bipn/log/`. Log và checkpoint của pipeline nằm ngoài git (`bipn/logs/`, `bipn/checkpoints/`).

## Còn lại

`README.md` đã ghi tên hai tác giả. PDF 19 trang còn một bảng tràn lề khoảng 43 pt. Mẫu LNCS hay mẫu tạp chí vẫn là câu mở nếu giảng viên yêu cầu mẫu tạp chí.

Đã đếm trên `data/retailrocket` ngày 18/11/2026: 10035 trên 11719 món test (85,6%) đã có trong `cart.txt` của chính người dùng. Vì vậy HR@10 khoảng 0,86 chủ yếu do bài toán dễ. Slide ghi điểm này là vấn đề chưa xử lý.

Ba chỗ lệch dữ liệu (68,4%, Collect/Buy trong hình phân bố, nhãn ×1111) đã sửa ngày 14/12/2026.

Log và checkpoint các lần chạy Hướng 2 bằng `bipn/` không có trong git. Ngày 14/12/2026 đã chép từ máy Huỳnh Chí Dũng vào `bipn/logs/` và `bipn/checkpoints/` trên máy này. Dòng BIPN-Aligned Tmall trong Bảng 2 là lần chạy lại `official-bipn` với patience 10, log ở `backups/20261027_pre_architecture_alignment_and_lambda_improvement/official_bipn_rerun/`.

## Nhật ký

### 2026-10-12

- Đối chiếu BIPN, CRGCN và MBHT. Chọn BIPN làm hướng viết plan.
- Tạo khung `bipn/`, mẫu LNCS và `docs/plan-bipn.md`.
- Cài `bipn/.venv` với torch 2.14.1+cpu. `--smoke` cho loss 0.5902 rồi 0.5755 trên dữ liệu giả.
- Đếm bốn bộ trong `data.zip`. Đề xuất Retailrocket. Ghi `docs/cau-hoi-can-xac-nhan.md`.
- Ghi máy RTX 3050 Ti đã kiểm, và máy RTX 4050 theo lời thành viên.

### 2026-10-16

- Gom cách chạy vào `docs/huong-dan-chay.md`. Thêm `bipn/run_pipeline.py` trên GPU.
- Viết lại hướng dẫn thành một quy trình: tải zip, giải nén đúng cấp, tiền xử lý trong pipeline, train GPU, rồi mới sửa `config.py`.
- Viết lại `docs/huong-dan-chay.md` cho dễ đọc. Tách lệnh thử một epoch và lệnh train. Bảng sáu bước là phần giải thích pipeline, không phải lệnh phải gõ.
- Ghi rõ mục tiền xử lý không có lệnh. Mọi khối lệnh trong hướng dẫn chạy bằng PowerShell.
- Train lưu epoch tốt nhất theo HR@10 validation vào `bipn/checkpoints/`. Thêm `run_check.py` để nạp lại và chấm validation, test.
- Đặt repo BIPN gốc tại `official-bipn`, commit `31f3a7c`. Sửa `np.float`, seed CUDA, đường dữ liệu và `cuda:0` trong mã. Thêm `run_tmall.ps1` và `SUA-DOI.md`.
- Ghi phép cải tiến vào `docs/cai-tien.md`: trọng số BCE cho cart và hành vi đích.
- Tham số BIPN gốc lấy từ `b_tmall.sh`: học 0.0001, beta 0.3. Không dùng `cuda:6`.

### 2026-10-15

- Chốt BIPN và Retailrocket.
- Viết `docs/plan-trien-khai-2026-10-15.md` trước khi sửa code.
- Thêm `--model weighted` và `--model lightgcn`. Thêm `prepare_retailrocket.py`.
- Viết phần lý thuyết trong `paper/main.tex`. PDF biên dịch lại còn 4 trang. Bảng kết quả vẫn để trống.
- `--smoke` trên dữ liệu giả: BIPN loss 0.5902 rồi 0.5755, weighted 0.5894 rồi 0.5748, LightGCN 0.5645 rồi 0.5726. Bộ chuyển Retailrocket đã thử trên file CSV nhỏ, đúng phép chia theo thời gian.
- Giải nén zip BIPN vào `data/`. Thư mục này nằm trong `.gitignore`.
- Giải nén Retailrocket từ `data/archive.zip` vào `data/retailrocket/` và chạy `prepare_retailrocket.py`.
### 2026-10-17

- Hoàn thành kiểm tra và tối ưu hóa phần cứng trên máy RTX 4050 (Intel Core Ultra 9 185H, 32 GB RAM, torch 2.14.1+cu130).
- Tối ưu hóa `official-bipn`: Khử nút thắt PCIe cho `A_adj_matrix`, tối ưu hash set tra cứu mẫu âm $O(1)$, bật `pin_memory` và cuDNN benchmark. Tốc độ tăng gấp ~3.2 lần (từ 2.1 it/s lên 6.8 it/s).
- Hoàn thành huấn luyện Mục 4 (`run_tmall.ps1`) với 38 epoch, dừng sớm tại epoch 33 (best).
- Kết quả test: HR@10 = 0.1398, NDCG@10 = 0.0736. Bài báo là 0.1414 và 0.0741. Checkpoint lưu tại `official-bipn/check_point/model2026-10-17 13_56_43.pth`.
- Tạo báo cáo tổng kết chi tiết tại `docs/bao-cao-tong-ket-buoc-4.md`. Sẵn sàng chạy Mục 5 (pipeline).

### 2026-10-18

- Chạy kiểm tra 1-epoch trên 5 mô hình (`run_pipeline.py --epochs 1`): cả 5 bước đều in `done`.
- Chạy huấn luyện toàn bộ pipeline Mục 5 (`run_pipeline.py`). Tất cả 5 mô hình đều hoàn thành và hội tụ (Early Stopping `patience=5`).
- Kiểm tra lại checkpoint bằng `run_check.py`: tất cả các cặp chỉ số `saved` và `reload` đều khớp chính xác đến 16 chữ số thập phân.
- Đã có đầy đủ 6/6 cặp số đo cho Bảng 2 của bài báo (`paper/main.tex`).
- Hoàn thành Mục 6: Điền đầy đủ 6 cặp số đo vào Bảng 2 của `paper/main.tex`, cập nhật Tóm tắt, Kết quả phân tích và Kết luận.
- Tạo tài liệu hướng dẫn và cẩm nang toàn diện viết báo cáo và bảo vệ tại `docs/cam-nang-viet-bao-cao-va-bao-ve.md`.
- Commit `c0bec20`: log Tmall của lần chạy nhóm, điền bảng, thêm biểu đồ và `docs/phan-tich-chuyen-sau-truc-quan-hoa.md`.

### 2026-10-20

- Commit `253a451`: viết lại `paper/main.tex`, thêm tên và email hai tác giả, bổ sung `paper/refs.bib`.
- Chỉnh lại bộ hình song ngữ. Chuyển script vẽ sang `visualization/`.

### 2026-10-23

- Đối chiếu bảy commit trên `main`. Cập nhật phần đầu file này cho khớp bản đã train.
- Biên dịch lại `paper/main.pdf`: 16 trang, 615544 byte. Không còn citation undefined. Bảng kết quả vẫn overfull khoảng 61 pt.

### 2026-10-24

- Viết lại `docs/cai-tien.md`. Mỗi hướng có vấn đề, giả thuyết, chỗ sửa và cách kiểm tra. Chỉ hướng trọng số BCE là đã chạy.
- Ghi rõ hướng 1 đến 4 xuất phát từ đếm dòng của bộ đang dùng. Chuẩn giảng viên yêu cầu là tổng hợp từ các bài trước, rồi mới sửa phương pháp.
- Đề xuất lại trong `docs/cai-tien.md`: sửa λ của nhánh GCN theo mục 4.4 và kết luận của BIPN, có đối chiếu MBGCN và CRGCN. Chưa cài, chưa đo.
- Hai câu trong kết luận bài nhóm: trọng số học được có nguồn từ MBGCN nhưng chưa chỉ chỗ sửa; chuỗi thời gian là MBHT, không phải một sửa nhỏ trong BIPN, và file Tmall không còn thời điểm.
- Phân tích ghép trọng số học với hướng 2, 3, 4 và với công thức λ. Hướng 2 và 3 trùng việc. Hướng 4 và λ ghép được. Chưa cài.
- Cài `torch 2.14.1+cu130` trên máy RTX 3050 Ti. Batch trong code vẫn là 1024. Một epoch Tmall `--model learned` mất 29 phút 49 giây. Lần thử batch 4096 không được giữ và checkpoint của lần đó đã xóa.
- Cài `--model learned`: mỗi hành vi một logit học được trong BCE, `alpha = softmax(log n_b + logit)`, `w_b = alpha_b * N / n_b`. Chỉ sửa `_bce_loss`, không thêm vào `run_pipeline.py`, không đổi số đã ghi.
- Kiểm tra: logit 0 cho mọi `w_b` = 1; tăng logit một hành vi thì w của nó tăng và w còn lại giảm; `behavior_logit.grad` khác None. `--smoke` vẫn chạy cho bipn, weighted và learned. Chưa có HR/NDCG của learned.
- Thêm `--resume`. Sau mỗi epoch ghi `{dataset}_{model}.resume.pt`. Trên dữ liệu giả, 3 epoch chạy liền và 3 epoch dừng rồi chạy tiếp khớp loss, trọng số và Adam từng bit, cả CPU 8 luồng lẫn CUDA.

### 2026-11-05

- Commit `f705a09` của hcdung trên `stop_and_continue_run`. Sửa `bipn/model.py` theo Hướng 2 và vector hóa lấy mẫu âm trong `bipn/data.py`. Thêm `docs/bao-cao-tong-ket-cai-tien.md` và `backups/`. Viết lại `paper/main.tex` với hai hướng cải tiến.

### 2026-11-18

- Kéo `f705a09` và biên dịch lại PDF: 19 trang, 655912 byte.
- Làm slide từ template `LAM-BAOCAO_20260607.pptx` (template của môn CTH607). Script nằm ở `slide_bao_cao/build/`. Script gỡ font K2D nhúng vì đó là bản subset, thiếu glyph tiếng Việt mới. Máy trình chiếu cần cài K2D. Render để soát bằng ONLYOFFICE `x2t` (`render.py`), vì máy này không có PowerPoint và LibreOffice bị hỏng. Validator của skill pptx báo đạt.
- Hình tự sinh trong `slide_bao_cao/figures/` lấy số từ `data/`. Slide 10 có một khung chờ ảnh terminal khi chạy `--resume`.

### 2026-12-14

- Thêm `slide_bao_cao/` vào `.gitignore` để thư mục slide không hiện trong danh sách thay đổi của git.
- Sửa ba chỗ lệch dữ liệu trong bài. `main.tex`: 68,4% thành 81,4% (hai chỗ), 4,75 thành 4,35 lượt mua/người (Bảng 1 và đoạn độ thưa). `visualization/generate_figures.py`: Collect 221514, Buy 181428, mật độ mua Tmall 181428/41738. `visualization/generate_advanced_figures.py`: nhãn trọng số thành `w_cart = 370,5x`.
- Vẽ lại ba hình `fig_behavior_distribution`, `fig_sparsity_robustness`, `fig_adv3_alignment_uniformity` (vi, en) bằng cách gọi riêng từng hàm, vì máy này không có log để vẽ hình hội tụ. Python hệ thống có matplotlib, `bipn/.venv` thì không.
- Build lại PDF bằng `latexmk`: 19 trang, 764556 byte.
- `paper/overleaf.txt` là bản Overleaf sửa ngày 27/10/2026, cũ hơn `f705a09`. Dùng `main.tex` local làm gốc.
- Sửa độ thưa Tmall trong Bảng 1 từ 99,64% thành 99,96%. Build lại PDF: 19 trang.
- `git fetch`: không có commit mới hơn `f705a09`.
- Nhận `bipn/logs/` (7 log) và `bipn/checkpoints/` (7 checkpoint và 7 file resume) từ Huỳnh Chí Dũng, chạy ngày 26–27/10/2026. 8 dòng Hướng 2 trong Bảng 2 khớp log. Chấm lại bằng `--eval` với code hiện tại trên RTX 3050 Ti: 7/7 checkpoint khớp. Riêng Retailrocket weighted lệch HR@20 test ở chữ số thứ tư: 0,8805 thành 0,8804.
- Còn thiếu: lần chạy so sánh riêng λ (0,1447), cách tính p-value, và file `.pth` của lần chạy `official-bipn` patience 10.
- Tái lập phép so sánh riêng λ. Chấm `tmall_weighted.pt` với λ = 1/N_u được Test HR@10 0,1447 và NDCG@10 0,0754, khớp bài báo. Paired t-test hai phía theo từng người dùng: t = 3,74, p = 1,84e-4 và t = 6,38, p = 1,78e-10, khớp bài báo.
- Retailrocket: Learned so với Aligned (`retailrocket_bipn.pt`) có Valid HR@10 t = 2,98, p = 2,96e-3; Valid NDCG@10 t = 3,53, p = 4,34e-4; Test HR@10 t = 3,08, p = 2,09e-3. Weighted so với Aligned có Test HR@10 p = 0,0445. Tất cả khớp bài báo. Dấu sao trên các dòng Retailrocket đúng.
- Ghi nhận thêm. Tmall Learned so với Weighted không khác biệt: Test HR@10 p = 0,45. Trên Retailrocket, khi bỏ λ logarit, Weighted còn Valid HR@10 0,4915, thấp hơn Aligned 0,4983. Phần tăng chủ yếu do λ logarit.
- Các điểm còn phải hỏi Huỳnh Chí Dũng ghi ở `docs/cau-hoi-can-xac-nhan.md`, mục 2 đến 5. Script tính theo từng người dùng hiện chỉ nằm ở thư mục tạm, chưa đưa vào repo.
- Nhận `backups/` từ Huỳnh Chí Dũng, có hai file `.pth` của `official-bipn`. Bốn file đã commit trong `backups/` chỉ khác ký tự xuống dòng nên đã khôi phục về bản git. Chạy `data/Tmall/data_process.py` để sinh các file mà code gốc cần.
- Chấm lại hai checkpoint `official-bipn` theo vòng đánh giá của code gốc. Epoch 33 cho test 0,1398 / 0,0736 / 0,2000 / 0,0884, valid HR@10 0,2245. Epoch 47 cho 0,1410 / 0,0732 / 0,2032 / 0,0884. Cả hai khớp log.
- Tính lại được mọi p-value Tmall trong bài: t = 3,39 và t = 2,80 cho Weighted, t = 2,83 cho Learned. Dấu sao trên Tmall là so với `official-bipn` epoch 33. Các điểm cần sửa ghi ở `docs/cau-hoi-can-xac-nhan.md`.
- Đưa ba script vào thư mục `significance/`. `per_user_bipn.py` chấm checkpoint `bipn/` theo từng người dùng, có tùy chọn `--plain-lambda`. `per_user_official.py` chấm checkpoint `official-bipn` trên Tmall. `ttest.py` chạy paired t-test giữa hai file kết quả. Kết quả lưu ở `significance/results/`, thư mục này nằm trong `.gitignore`. Đã chạy thử từ gốc repo: Retailrocket Learned so với Aligned được t = 2,98; Tmall Weighted so với `official-bipn` epoch 47 được t = 2,80, p = 5,18e-3. Cả hai khớp bài báo.
- Sửa bài báo, nhóm B. Valid HR@10 của `official-bipn` 0,2249 thành 0,2245. Valid HR@10 của LightGCN-Base Retailrocket 0,0011 thành 0,0000, theo log. Chú thích Bảng 2 ghi rõ mốc của dấu sao. Thêm p-value của Learned so với Aligned. Câu NDCG@20 p < 0,001 chỉ còn cho Weighted. Độ kiên nhẫn của Hướng 2 trên Retailrocket là 5 epoch, không phải 10. Độ thưa trong phần mở đầu sửa thành 99,9%.
- Nhóm D: viết `visualization/compute_graph_stats.py` và `visualization/compute_alignment_uniformity.py`; kết quả nằm ở `visualization/data/*.json`. Hình đồ thị và hình alignment/uniformity giờ đọc số từ JSON. Script alignment trích code `bipn/` cũ ở commit c0bec20 để đọc checkpoint Hướng 1; code cũ chấm lại đúng log. Số đo: GCC Retailrocket 13,3% (chỉ cạnh mua) và 98,0% (gộp hành vi); Tmall 97,1% và 99,98%. Alignment/uniformity Tmall: `official-bipn` (1,18; −3,80), InvWeight (1,19; −1,12), Weighted và Learned (1,18; −3,79). Hình ablation (b) đổi cột Retailrocket Hướng 2 sang Test HR@10 (+0,2% và +0,3%).
- Nhóm C: ghi Tmall BIPN-Aligned là `official-bipn` với patience 10; ghi bước chuẩn hóa L2 và kết nối dư là bước đồng bộ khung với mã nguồn gốc, không phải đóng góp mới; ghi Learned so với Weighted có p = 0,45, trọng số thực tế 0,98–1,01, mức tăng chủ yếu do λ; ghi giới hạn 50 món; ghi 85,6% món test có sẵn trong giỏ hàng trên Retailrocket.
- Bước 4: đối chiếu với bài BIPN gốc trên arXiv. Mục 4.4 chỉ nói quy tắc 1/N_u chưa tối ưu với nhiều người dùng; hai lập luận về N_u = 1 và về tốc độ giảm là của nhóm, đã ghi lại cho đúng. Bỏ câu "theo đúng định hướng Mục 4.4". Trường hợp λ khi N_u = 0 ghi theo mã nguồn gốc. Các công thức khớp với mã nguồn gốc. Build lại PDF: 19 trang.
- Còn mở: hình độ thưa (Hình sparsity) so HR@10 giữa hai bộ dữ liệu khác nhau, cần user quyết định giữ hay bỏ.
- Bỏ phần (b) "tỷ lệ bảo toàn" của hình độ thưa theo quyết định của user; sửa chú thích và câu dẫn. Build lại PDF: 19 trang.
- Backup bài báo: `backups/20261214_paper_1_ban_git_goc/` (bản ở `f705a09`, PDF build lại) và `backups/20261214_paper_2_sua_buoc_1-4/`. Bản thứ ba, sau khi sửa câu chữ ở bước 5, sẽ tạo sau. User chỉ cần ba bản này.
- Trên Tmall, Weighted không có λ logarit (0,1447) so với Aligned (0,1410): p = 0,094, không có ý nghĩa. Mức tăng có ý nghĩa của Hướng 2 đến từ λ logarit.
- Bước 5, sửa câu chữ. Sửa câu phóng đại, câu diễn giải không có căn cứ, câu bị ghép sai trong phần tóm tắt. Sửa câu "hành vi mua luôn có tần suất thấp nhất", sai vì giỏ hàng Tmall ít hơn. Sửa thuật ngữ: "chuẩn hóa Laplacian" thành "chuẩn hóa đối xứng", "BPR tương phản" thành "BPR theo cặp". Ba thành phần của BIPN ghi theo bài gốc. Thêm đoạn hạn chế vào phần kết luận. Sửa câu cuối bài về nơi lưu log. Đổi tên mục Thảo luận và các đoạn trong mục. Sửa nhãn phóng đại trong hình ablation. Sửa toàn bộ chỗ tràn lề: Bảng 1 dùng resizebox, công thức alignment/uniformity tách hai dòng. Build lại PDF: 19 trang, không còn chỗ tràn lề.
- Backup bản 3: `backups/20261214_paper_3_sua_cau_chu/`.
- Rút gọn các đoạn dài: phần tóm tắt, hai nhận xét kết quả trên Tmall và Retailrocket, câu cuối đoạn thảo luận về Hướng 2, đoạn đầu phần kết luận. Tách đoạn thiết lập thực nghiệm thành hai đoạn. Đổi chín bảng và hình từ [H] sang [!htbp] để bỏ các khoảng trống lớn ở cuối trang. PDF còn 17 trang, không tràn lề. Đã cập nhật lại backup bản 3.
- Chuyển hai khối liệt kê thành đoạn văn: hai biến thể trọng số ở Mục 2.4, bốn nhận xét ở Mục 3.4. PDF 18 trang. Cập nhật lại backup bản 3.
- Kiểm tra font: thân bài đồng nhất (font VN Computer Modern, chữ 10 pt; tóm tắt và chú thích 9 pt theo mẫu LNCS). Chưa đồng nhất: chữ trong Bảng 2 chỉ còn khoảng 4,2 pt do resizebox thu nhỏ bảng 9 cột; chữ trong hình dùng DejaVu Sans, chỉ khoảng 3–6,7 pt sau khi thu nhỏ vào khổ trang. Đã báo user, chờ quyết định có sửa không.
- Bảng 2 dựng lại thành 7 cột, nhóm theo bộ dữ liệu và hướng tiếp cận, thu vừa khổ trang. Chữ trong bảng khoảng 7,9 pt (trước là 4,2 pt). Tên ngắn trong bảng, phần giải thích chuyển xuống chú thích.
- Viết lại `visualization/generate_figures.py`: vẽ đủ 7 hình của bài, bản vi và en, đúng khổ in (6 inch), font DejaVu Serif, chữ khoảng 6,5–7,4 pt khi in (trước là 3–6,7 pt). Bỏ tiêu đề lớn trong hình và các nhãn số trên từng cột trùng với Bảng 2. Bản vi dùng dấu phẩy thập phân và dấu trừ thật; bản en dùng dấu chấm. Hai bản sinh từ cùng một bộ số. Hàm vẽ adv1 và adv3 chuyển sang đây; `generate_advanced_figures.py` chỉ còn adv2 và adv4, bài không dùng hai hình này và số trong đó là số gõ tay. Script chạy bằng Python hệ thống, vì `bipn/.venv` không có matplotlib.
- Thêm thiết lập đặt hình (topfraction, textfraction…) vào phần khai báo của main.tex; không còn trang trống. PDF 17 trang. Sửa chú thích Hình 2 và Hình 3 cho khớp bố cục mới. Đã cập nhật backup bản 3.
- `docs/cam-nang-viet-bao-cao-va-bao-ve.md` vẫn mô tả các hình cũ (adv2, adv4, số gõ tay) và hướng dẫn chạy script bằng `bipn/.venv`. Đã viết lại ngày 14/12, xem dòng dưới.
- Viết lại `docs/cam-nang-viet-bao-cao-va-bao-ve.md` theo bài hiện tại, giữ bố cục 7 mục. Cập nhật bản đồ tệp, Bảng 1, Bảng 2 kèm Hướng 2, bảng p-value, các thông điệp chính và hạn chế, 7 hình kèm nguồn số liệu (ghi rõ không dùng adv2 và adv4), lệnh vẽ lại, 10 câu hỏi bảo vệ có câu trả lời đã kiểm chứng, và cách biên dịch (lưu ý bản Overleaf cũ ngày 27/10). Bỏ các đoạn văn viết sẵn cũ có số sai.
- Cập nhật slide (`slide_bao_cao/`, ngoài git) theo bài báo đã sửa. Sửa nội dung trong `build/build_slides.py` (36 chỗ, cả slide lẫn ghi chú) và chú thích sơ đồ kiến trúc trong `build/make_figures.py`, rồi build lại. Các thay đổi: độ thưa 99,96%; Valid HR@10 của bản tái lập 0,2245; LightGCN-Base Retailrocket 0,0000; chuẩn hóa L2 và kết nối dư ghi là bước đồng bộ với mã gốc, không phải đóng góp mới; BIPN-Aligned Tmall là official-bipn với patience 10; Learned so với Weighted p = 0,45, mức tăng chủ yếu nhờ λ logarit; tách số thời gian chạy (mã gốc 16,5 → 6,2 phút, khung của nhóm 3,8 phút); thêm hạn chế "không chạy BIPN-Base trên Tmall"; sửa các câu nói quá. Validator đạt, đã render soát 16 slide. Slide 10 vẫn còn khung chờ ảnh terminal `--resume`.

### 2026-12-15

- Slide 11: nhãn số trên biểu đồ ghi bằng chữ với dấu phẩy và 4 chữ số như bảng; trục tung ẩn số. Sửa trong `slide_bao_cao/build/build_slides.py`.
- Slide 10: `build_slides.py` tự chèn `slide_bao_cao/figures/resume_terminal.png` nếu có. Viết `slide_bao_cao/huong-dan-chup-anh-resume.md`: sao lưu `bipn/checkpoints` (có checkpoint Retailrocket của Huỳnh Chí Dũng), chạy minh họa `--model bipn` rồi `--resume`, chụp ảnh, khôi phục và kiểm bằng `--eval`. Đã chạy thử quy trình trên bản sao code ở thư mục tạm và thử lệnh sao lưu, khôi phục trên thư mục giả.
- Đã chụp ảnh `--resume` và khôi phục checkpoint; kiểm bằng `--eval`: epoch 5, Valid HR@10 0,4983. Cắt ảnh thành `slide_bao_cao/figures/resume_terminal.png` và build lại slide. Khi có ảnh, slide 10 đặt chữ trải rộng ở trên và ảnh thành dải rộng ở dưới.

