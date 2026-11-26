# Chạy thí nghiệm robust YOLO-MoE trên server

```bash
git clone --depth 1 https://github.com/thuanbui1309/YOLO-Master.git
cd YOLO-Master
bash run_robustness.sh
```

Chạy trên Linux x86_64 có NVIDIA driver hoạt động, GPU có ít nhất 6 GiB VRAM
(khuyến nghị GPU 12 GiB trở lên), Internet và khoảng 15 GB đĩa trống cho setup/lượt chạy mới.
GB ở đây là 10^9 byte; log hiển thị dung lượng đã dùng, còn trống và phần dự phòng còn cần.
Git, Bash, curl, tar và util-linux/flock là các công cụ hệ thống cần có.
Không cần Conda, Python, CUDA toolkit hoặc cài package thủ công; không dùng sudo.
Lần chạy mới chọn GPU có nhiều VRAM trống nhất trong `CUDA_VISIBLE_DEVICES`.
Khi chưa đủ **6 GiB VRAM trống**, worker hiện `[WAIT_GPU]` cùng tên GPU, VRAM
trống/tổng và tự kiểm tra lại mỗi 30 giây. Đủ trống thì tự tiếp tục; vẫn có thể
ngắt SSH hoặc `Ctrl-C` phần xem log. Đây là mức dự phòng vào chạy, chưa phải peak
training đã đo và không bảo đảm tránh OOM nếu job khác dùng thêm VRAM sau đó.
GPU tổng dung lượng dưới ngưỡng sẽ được báo lỗi rõ, không chờ vô hạn.
Không thay đổi hoặc dừng job khác trên server. Run đã bắt đầu giữ đúng GPU/UUID
khi resume; lần thất bại trước khi tạo protocol/results được chọn GPU lại.

Nếu gặp lỗi cũ `Need at least 6 GiB free GPU memory`, cập nhật bằng
`git pull --ff-only` rồi `bash run_robustness.sh`. Environment đã cài được dùng
lại. Không phải xóa `device-lock.json` thủ công. Khi còn `[WAIT_GPU]`, thí nghiệm
**chưa bắt đầu** và chỉ tự tiếp tục khi VRAM đạt ngưỡng.

Bản compact ước tính **12–14 GB** cho toàn bộ lượt chạy, dự phòng 15 GB:

| Thành phần | Dung lượng |
|---|---:|
| Environment CUDA/PyTorch | khoảng 7,4 GB; cache và venv dùng chung inode |
| ZIP VisDrone train + val | 1,632 GB, giữ nguyên archive |
| Adversarial tensors | khoảng 1,64–2,03 GB theo 128 mẫu đã đo, cho 1.440 ảnh theo lịch |
| Python, metadata, checkpoint, predictions, log, bundle và file tạm | phần dự phòng còn lại |

Không tạo thêm 8,62 GB cache ảnh NPY: ảnh được đọc trực tiếp từ ZIP, resize/pad
trong RAM bằng cùng phép xử lý và kiểm tra hash đầu vào. Tensor tấn công được
nén **lossless**, không đổi FP32, dataset, epoch hoặc attack. Cache package được
cố định cùng `.robustness/` để hardlink với environment. Dự toán toàn lượt chạy
chưa được đo sau training; tỷ lệ nén phụ thuộc tensor nên **15 GB không phải
trần cứng**. Server còn 46 GB phù hợp dự toán. `[DISK]` cập nhật dung lượng thực
sau chuẩn bị dữ liệu và sau từng nhánh.

Khi environment, checkpoint và toàn bộ source data đã có, **resume chỉ giữ ngưỡng
1 GiB trống cho ghi file**; phần còn lại của dự toán 15 GB là cảnh báo, không chặn
resume. Đây là dung lượng làm việc tối thiểu, không bảo đảm đủ cho toàn bộ phần
thí nghiệm còn lại. Python vẫn kiểm tra integrity các assets trước khi chạy.
Nếu setup chưa đủ hoặc dependency lock thay đổi, kiểm tra dự phòng setup vẫn áp dụng.

Với lỗi `Used 10.38 GB; free 4.45 GB; remaining reserve 4.62 GB`, chạy
`git pull --ff-only` rồi `bash run_robustness.sh`. Bản sửa disk gate này chỉ đổi
bootstrap/tài liệu/fixture shell; giữ nguyên toàn bộ nguồn được khóa trong run
`2a7f3e1`, nên checkpoint và kết quả đã hoàn tất được tiếp tục dùng. Không xóa
`.robustness`. Job khác vẫn có thể chiếm thêm đĩa hoặc VRAM trong lúc chạy.

Nếu lần chạy trước dừng ngay ở thông báo thiếu 50 GiB, cập nhật tại checkout cũ:

```bash
git pull --ff-only
bash run_robustness.sh
```

Không cần xóa dữ liệu hoặc cài lại thủ công. Với run đã bắt đầu bằng phiên bản
cũ, giữ checkout cũ để source lock bảo vệ kết quả; bản compact không xóa cache
hay chuyển đổi checkpoint/results cũ tự động.

Script tự tạo Python 3.11.14 và environment riêng, cài dependency pin phiên bản/hash,
tải checkpoint và VisDrone theo SHA256, chuyển checkpoint an toàn sang tensor-only,
kiểm tra dữ liệu, chạy baseline, train các nhánh, đánh giá và xuất báo cáo.
Checkpoint contributor C05 được tải từ publisher; không chứa weights trong repo.
Không thực thi pickle/model object tải từ bên ngoài.

**Worker chạy nền và tiếp tục khi ngắt SSH.** Terminal tự bám log có màu:
`SETUP → WAIT_GPU (nếu thiếu VRAM) → PREFLIGHT → DATA → EVAL → ARM → TRAIN → CHECKPOINT → DONE`.
`Ctrl-C` chỉ ngắt phần xem log. Chạy lại đúng lệnh để nối vào worker hoặc resume
checkpoint nếu job đã dừng. Không cần activate environment.

Lệnh tùy chọn, không bắt buộc cho luồng chạy:

```bash
bash run_robustness.sh --status
bash run_robustness.sh --stop
```

`--stop` dừng bước chờ GPU trong khoảng một giây; khi đang train, yêu cầu lưu
checkpoint sau optimizer update hiện tại rồi dừng. Mất điện/
kill cưỡng bức có thể mất tối đa 24 update kể từ checkpoint định kỳ; chạy lại tự
resume. Checkpoint giữ model, optimizer, RNG, epoch và vị trí dữ liệu. Nguồn code,
protocol, dataset và evaluation identity được kiểm tra khi dùng lại kết quả.
Nếu code/protocol thay đổi, job từ chối trộn kết quả; giữ checkout của lần chạy đó.

## Ma trận chạy mặc định

| Nhánh | Kiến trúc | Huấn luyện |
|---|---|---|
| `native` | C05 sparse YOLO-MoE | Không train, baseline |
| `clean_ft` | Giữ kiến trúc | Clean fine-tuning, đối chứng ngân sách |
| `ordinary_at` | Giữ kiến trúc | 0.5 clean + 0.5 adversarial detection loss |
| `margin_at` | Giữ kiến trúc | Ordinary AT + object-balanced class/IoU margin |
| `regional_margin_at` | Thêm correction tại block 3/6 | Cùng margin loss, sửa 25% tile mỗi block |

Mỗi nhánh train từ cùng C05, cùng thứ tự dữ liệu/seed: 6.469 ảnh train duy nhất,
10 epoch, effective batch 8 (physical batch 1 để giữ chính xác semantics sparse
per-image), 8.090 optimizer update/nhánh, FP32, AdamW, PGD7 epsilon 2/255.
Tất cả tham số detector train trừ DFL projection; BN buffers cố định và sparse
inference path hoạt động ngay trong forward có gradient. Hai ảnh train trùng và
một box diện tích 0 được loại có ghi bằng chứng. Không overlap train/val theo ID,
file hash hoặc RGB hash. Không augmentation trong protocol này.

10 epoch là ngân sách thí nghiệm đã định trước, **không bảo đảm hội tụ hoặc phục
hồi 20%**. Bốn nhánh chạy lần lượt và có thể cần hàng chục giờ tùy GPU. Log tự tính
ETA theo tốc độ thực tế của từng nhánh. Không dùng CPU fallback cho training.

Đánh giá:

- 32 ảnh development giữ nguyên để đối chiếu baseline lịch sử khoảng
  clean 20,0898%, robust PGD20x2 khoảng 0,16%; seed tấn công mới có thể khác nhẹ.
- Development ở epoch 1/3/5/10, không chọn checkpoint tốt nhất.
- Clean trên toàn bộ 548 ảnh validation.
- 64 ảnh holdout khóa trước chạy: PGD50x3 detection-combined và classification,
  đánh trực tiếp lên từng checkpoint; thêm hai BPDA attacks cho regional branch.
- BPDA giữ nguyên hard forward nhưng dùng dense correction derivative; chỉ xử lý
  tile selector, **không phải surrogate cho native ES Top2/pruning**.
- Tấn công giữ padding nguyên vẹn, kiểm L-infinity bằng float64, giữ iterate tốt
  nhất gồm cả ảnh clean, lưu trajectory/prediction/tensor để kiểm lại.
- NMS cap 300 và 500; báo mAP50–95, AP50/AP75, precision/recall, từng class.
- Đo paired native/candidate forward FP32 batch1, thứ tự xen kẽ, cùng 32 ảnh và
  session. MAC chỉ gồm convolution/matmul; latency gồm cả scoring/sort/gather.

Đây là **converted-label YOLO AP**, không phải official VisDrone challenge AP có
ignored-region handling. Không so clean 548 ảnh trực tiếp với robust 64 ảnh để
khẳng định đã phục hồi cùng một tập; `holdout-clean` là mốc clean khớp robust.

## Ý nghĩa hai giả thuyết mới

Với detector `f`, current-clean TAL supports `A_s` và teacher C05 supports `A_t`:

```
L_AT = 0.5 L_det(f(x), A_s) + 0.5 L_det(f(x+δ), A_s)
L_margin = mean_over_objects mean_over_assigned_anchors [L_cls_margin + L_loc_margin]
L_cls_margin = [m - s_true + max(s_other)]+ + [logit(0.25) + m - s_true]+
L_loc_margin = mean_tau [tau - IoU(b, g)]+ + 0.1 mean(|b-g| / GT_side_lengths)
δ* = argmax_{||δ||inf<=2/255} [0.5 L_det(f(x+δ), A_s) + λ L_margin(f(x+δ), A_t)]
L_total = L_AT + λ L_margin; m=0.5, tau∈{0.5,0.75}, λ=1
```

Teacher supports chỉ cần khi train. Object balancing tránh để nhiều anchor của
object lớn lấn át object nhỏ; margin không nhân quality score nên còn supervision
khi quality thấp. Giữ đúng target class do TAL trả về kể cả quality vector bằng 0.
Nếu logit-gap hàm Lipschitz L và margin vượt Lε thì riêng quyết định class tương
ứng không đổi trong ball ε; code **không ước lượng/chứng nhận L**, và margin này
không chứng minh robustness toàn bộ NMS/AP. Loss là giả thuyết cần kiểm nghiệm.

Regional correction chia feature thành tile 4×4, chọn 25% tile có spatial variance
trung bình theo channel cao nhất. Mỗi tile chọn dùng `U SiLU(DWConv(D tile))`,
rank C/16; cộng residual và zero-init U để giữ output C05 ban đầu. Fixed fraction
giữ trần số tile được sửa; native ES vẫn Top2, threshold 0.4. Scoring variance là
proxy giả định của vùng cần sửa, không phải bộ phát hiện attack đã được chứng minh.
Mỗi tile có chi phí MAC `16(2Cr+9r)`. Trên support cố định, residual có bound
`Lip ≤ 1 + ||U|| ||DW|| Lip(SiLU) ||D||`; bound này không bảo đảm contraction.
Selector rời rạc có thể đổi support, do đó phải dùng kiểm tra adaptive/BPDA.
Đối chứng `margin_at` tách tác dụng correction khỏi loss; `ordinary_at` tách tác
dụng loss khỏi tăng ngân sách AT. Chưa có claim novelty hoặc A* được chấp nhận.

## Kết quả và theo dõi

Mọi file nằm trong `.robustness/` (tự loại khỏi Git):

| File | Nội dung |
|---|---|
| `console.log`, `status.json`, `events.jsonl` | Trạng thái và tiến độ trực tiếp |
| `report.html`, `learning-curves.png` | Bảng so sánh, đường loss/quality; tự cập nhật sau evaluation |
| `summary.csv`, `summary.json` | Clean/robust %, gain theo **điểm phần trăm**, tốc độ, trạng thái ngưỡng |
| `results/<arm>/latest.pt`, `final.pt` | Resume checkpoint và fixed-final model |
| `results/<arm>/training.jsonl` | Loss, gradient, quality normalizer, VRAM, LR, từng update |
| `results/<arm>/*/` | Identity, predictions, metrics, trajectory và adversarial tensors |
| `environment.json`, `protocol-lock.json`, `assets.json` | Nguồn code, phiên bản, protocol và provenance |
| `results-bundle.tar.gz` | Gói log/metrics/trajectories/báo cáo để gửi lại cùng phân tích |

Adversarial tensors nằm trong `adversarial/<image-id>.npz`. Để đọc lại đúng từng
bit, dùng reference CPU chuẩn của codec; model/attack vẫn dùng normalization
CUDA ban đầu. Hai phép chia FP32 CPU/CUDA có thể lệch 1 ULP nên không tự thay
reference bằng tensor chuẩn hóa trên thiết bị khác:

```python
from scripts.robustness.storage import load_reference, load_adversarial

# row là bản ghi của ảnh tương ứng trong assets.json; path trỏ tới file .npz.
z_numpy = load_adversarial(path, load_reference(row))
```

Hash reference, hash tensor tấn công và hash clean input CUDA thực tế được ghi
trong metadata. Reference chỉ dùng để giải nén, không đưa vào model thay ảnh gốc.

Bundle không gồm dataset, environment, model weights hoặc adversarial tensors lớn;
những file này vẫn giữ trên server. Bundle được sinh sau từng nhánh và khi kết
thúc/lỗi runtime. Lỗi bootstrap được ghi rõ trong `console.log` và `exit-code`.

Ngưỡng mặc định: gain robust ít nhất **+5 điểm phần trăm** so native trên cùng
holdout attack suite, ưu tiên +7; clean full-val giảm không quá 0,2 điểm; MAC thêm
không quá 5%, paired latency thêm không quá 10%. Hai giới hạn clean/compute là
ngưỡng thực nghiệm trong gói, không phải kết quả đã đạt. Báo riêng gain so với
ordinary AT và margin-only. `NUMERIC_TARGET_MET` chỉ xác nhận các số đo đạt ngưỡng;
`research_acceptance` luôn `NOT_ESTABLISHED_SINGLE_SEED`. Không có conditional GO,
không kết luận A* từ một seed hoặc một threat model. Hướng không đạt là
`NO_GO_THIS_CONFIGURATION`; file thiếu chưa hoàn tất là `PENDING`.

## Kiểm tra package không train

```bash
bash scripts/robustness/bootstrap.sh --bootstrap-only
bash scripts/robustness/test_disk_resume.sh
.robustness/venv/bin/python -m unittest scripts.robustness.test_assets scripts.robustness.test_runtime scripts.robustness.test_launcher scripts.robustness.test_bootstrap scripts.robustness.test_storage scripts.robustness.test_gpu -v
.robustness/venv/bin/python -m scripts.robustness.run --self-test --root /tmp/robustness-selftest
```

Các kiểm tra này không chạy detector optimizer step. Thí nghiệm đầy đủ chỉ bắt
đầu qua `bash run_robustness.sh` hoặc module runner không có `--self-test`.

Package verification được ghi trong `verification.json`: kiểm thử dữ liệu/runtime/
launcher/bootstrap/codec, toàn bộ 7.017 input hashes và labels khớp bản cache cũ,
CPU clean32 mAP 20.089774015%, input-gradient PGD/margin/BPDA và initial output
parity PASS. Codec được đối chiếu từng bit trên 128 tensor tấn công có sẵn.
Environment hardlink: 54 package tương thích; shell syntax/lint PASS. Full
detector training/server experiment: NOT RUN locally.
