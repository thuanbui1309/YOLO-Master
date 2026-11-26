# Chạy thí nghiệm robust YOLO-MoE trên server

```bash
git clone --depth 1 https://github.com/thuanbui1309/YOLO-Master.git
cd YOLO-Master
bash run_robustness.sh
```

Chạy trên Linux x86_64 có NVIDIA driver hoạt động, ít nhất 6 GiB VRAM trống
(khuyến nghị GPU 12 GiB trở lên), Internet và ít nhất 50 GiB đĩa trống lúc setup.
Git, Bash, curl, tar và util-linux/flock là các công cụ hệ thống cần có.
Không cần Conda, Python, CUDA toolkit hoặc cài package thủ công; không dùng sudo.
Script dùng một GPU có nhiều VRAM trống nhất trong `CUDA_VISIBLE_DEVICES`.
Không thay đổi hoặc dừng job khác trên server.

Script tự tạo Python 3.11.14 và environment riêng, cài dependency pin phiên bản/hash,
tải checkpoint và VisDrone theo SHA256, chuyển checkpoint an toàn sang tensor-only,
kiểm tra dữ liệu, chạy baseline, train các nhánh, đánh giá và xuất báo cáo.
Checkpoint contributor C05 được tải từ publisher; không chứa weights trong repo.
Không thực thi pickle/model object tải từ bên ngoài.

**Worker chạy nền và tiếp tục khi ngắt SSH.** Terminal tự bám log có màu:
`SETUP → DATA → PREFLIGHT → EVAL → ARM → TRAIN → CHECKPOINT → DONE`.
`Ctrl-C` chỉ ngắt phần xem log. Chạy lại đúng lệnh để nối vào worker hoặc resume
checkpoint nếu job đã dừng. Không cần activate environment.

Lệnh tùy chọn, không bắt buộc cho luồng chạy:

```bash
bash run_robustness.sh --status
bash run_robustness.sh --stop
```

`--stop` yêu cầu lưu checkpoint sau optimizer update hiện tại rồi dừng. Mất điện/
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
.robustness/venv/bin/python -m unittest scripts.robustness.test_assets scripts.robustness.test_runtime -v
.robustness/venv/bin/python -m scripts.robustness.run --self-test --root /tmp/robustness-selftest
```

Các kiểm tra này không chạy detector optimizer step. Thí nghiệm đầy đủ chỉ bắt
đầu qua `bash run_robustness.sh` hoặc module runner không có `--self-test`.

Package verification trước publication: 17 focused tests PASS trong environment mới và checkout sạch; shell syntax/lint PASS; đầy đủ train caches/labels khớp dữ liệu cũ; CPU clean32 mAP 20.089774015%; input-gradient PGD/margin/BPDA và initial output parity PASS. Bootstrap CUDA operation và dependency checks PASS; lần kiểm tra local dùng cache đã xác thực cho Torch sau timeout tải trực tiếp. Full detector training/server experiment: NOT RUN locally.
