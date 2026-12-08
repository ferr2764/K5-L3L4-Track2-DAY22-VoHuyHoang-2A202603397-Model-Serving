# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Võ Huy Hoàng - 2A202603397 · Máy: Intel Core i9-12900H, RAM 24 GB, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM), Windows 11 · Engine + phiên bản: llama.cpp 1.1.1-dev (build 13070, commit b40e0def7)
Model: Qwen3-8B · Ngày đo: 08/12/2026 · Python: 3.12.10 · Driver NVIDIA: 610.74

## Khuyến nghị

Trong các cấu hình đã thử, **tôi chọn `llama.cpp` build 13070, `Qwen3-8B-Q4_K_M.gguf`, bố cục prompt A và 2 slot** để tiếp tục tối ưu. Bản Q4 qua được quality gate, đạt điểm tiếng Việt 24/30 ngang Q8 và decode được 9,8 ± 0,6 token/s khi giới hạn 12 layer trên GPU.

Khi đo tải với offload mặc định, mức 2 slot có knee theo TTFT là **0.05 req/s** (trung bình 20 giây một request), TTFT p95 đạt **1,301 s** và goodput là **0,0372 req/s**. Tuy nhiên, ITL p95 lên tới **121,2 ms**, vượt ngưỡng 100 ms, và chỉ 75% request đạt đồng thời cả hai ngưỡng. Vì vậy, **tôi chưa khuyến nghị triển khai cấu hình này** nếu giữ nguyên toàn bộ SLO hiện tại. Lưu ý thêm là tốc độ ở Task 3 và knee ở Task 4 đo bằng hai cách offload khác nhau nên không gộp chung thành một cấu hình chạy duy nhất.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M.gguf, qua gate | `results/quant.json` |
| Số slot (-np) | 2, theo sweep dùng offload mặc định | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.05 theo TTFT; chưa xác nhận đạt toàn bộ SLO do ITL | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Với attention chuẩn, mỗi token lưu một vector K và một vector V cho mỗi KV head trong mỗi layer:

```text
bytes/token = 2 × layers × kv_heads × head_dim × bytes/phần tử
KV MiB = bytes/token × context_cells / 2^20
```

Với KV f16, mỗi phần tử chiếm 2 byte. Kết quả tính từ các config, lấy từ `results/kv.json`:

| Config | Layers | KV heads | Head dim | Byte/token (f16) | KV MiB tại 4096 cell |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |

Đối chiếu thực tế với `Qwen3-8B-Q4_K_M.gguf`, `-c 4096`, `-np 1`, `-ctk f16 -ctv f16`: tính ra **576 MiB**, server cũng báo **576 MiB** cho 4096 cell, sai lệch **0,00%** (đạt yêu cầu ≤ 2%). Công thức khớp vì Qwen3 dùng attention chuẩn với GQA, tính theo số KV head thay vì query head. Lưu ý Q4_K_M là quant của trọng số, còn KV cache trong phép đo này vẫn là f16; công thức này không dùng trực tiếp cho hybrid attention hay MLA.

Lệnh tái lập:

```powershell
python steps/1_kv.py --model models/Qwen3-8B-Q4_K_M.gguf --config data/configs/Qwen3-8B.json --ctx 4096 --cache-types f16
```

Để chạy trên Windows, đã sửa phần dừng tiến trình trong `servekit/server.py`: dùng `terminate()` thay cho `send_signal(SIGINT)` trên Windows vì cách cũ gây lỗi `Unsupported signal: 2`. Thay đổi này phục vụ quản lý tiến trình, không thay đổi công thức hay cách tính số đo.

## 2 · Thứ tự prompt

**Dự đoán trước khi chạy Task 2:** Bố cục A sẽ có TTFT trung vị thấp hơn B vì phần system, luật và tool schema cố định nằm ở đầu prompt, giúp tái sử dụng prefix dài. Ở B, timestamp thay đổi ngay gần đầu prompt làm prefix chung ngắn lại, nên `cache_n` sẽ thấp hơn và `prompt_n` cao hơn A.

Với B khi bật `--cache-reuse 256`, theo tài liệu của b12977 thì reuse cũng không khắc phục được việc token đầu prompt bị thay đổi, nên TTFT vẫn sẽ cao gần như khi tắt reuse.

Kế hoạch đo: ba biến thể A (reuse 0), B (reuse 0), B (reuse 256), mỗi biến thể 20 lượt đo sau warm-up, một slot, cùng model Qwen3-8B-Q4_K_M.

Kết quả từ `results/prompt_order.json`, mỗi biến thể 20 lượt sau warm-up:

| Biến thể | TTFT trung vị (ms) | prompt_n trung vị | cache_n trung vị |
|---|---:|---:|---:|
| A, reuse 0 | 773 | 42,5 | 2990 |
| B, reuse 0 | 21586 | 3018,5 | 14 |
| B, reuse 256 | 21832 | 3018,5 | 14 |

B với reuse 0 có TTFT trung vị cao gấp khoảng **27,9 lần** A. A lấy lại được 2990 token từ cache và chỉ tính mới 42,5 token; ngược lại B chỉ lấy được 14 token và phải tính lại tới 3018,5 token. Đúng như dự đoán, đặt timestamp thay đổi ở đầu prompt làm mất khả năng tái sử dụng phần prefix cố định.

Khi tăng `cache-reuse` từ 0 lên 256 cho B, `cache_n` và `prompt_n` trung vị vẫn giữ nguyên; TTFT trung vị là 21,832 s so với 21,586 s (chênh khoảng 1,1%). Như vậy trên build 13070, `cache-reuse` đúng là không vượt qua được token thay đổi ở đầu prompt. Bố cục hợp lý là đặt phần system, luật và tool schema cố định lên trước, thông tin thay đổi đưa ra sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng chốt trong `submission/gate.json` trước khi đo Task 3: mean KLD ≤ 0,05; same-top ≥ 90% so với BF16; điểm tiếng Việt giảm ≤ 5 điểm phần trăm so với Q8_0. Bộ 30 câu có bước điểm ~3,33 điểm phần trăm, nên mức giảm 5 điểm đồng nghĩa với việc chỉ cho phép sai nhiều hơn tối đa 1 câu so với Q8_0.

Base logits đã tự tạo từ `unsloth/Qwen3-8B-GGUF`, revision `a6adef130ffb23ddaf1a62fec9dced968c9bc482`, file `Qwen3-8B-BF16.gguf` (16388044384 byte), SHA256 đã kiểm khớp `5e416a2020fe63e76ea13c8979be35fc6070aaf3578f7876400c55c2f5c3eb30`. Dùng `data/logix/kld_text.txt`, 8 chunk × 512 token, `-ngl 8`; tiến trình thoát mã 0, tạo `results/Qwen3-8B-BF16.kld` có 619931604 byte. BF16 chỉ dùng làm tham chiếu phân phối, còn điểm tiếng Việt so với Q8_0. File BF16 đặt tạm trên ổ C để tránh đầy ổ D; base logits, manifest và log được giữ trong repo.

Đã bổ sung tùy chọn `--gpu-layers` cho Task 3 để dùng cùng giới hạn offload ở Q4 và Q8 trên GPU 6 GB; khi bỏ tùy chọn, script giữ hành vi cũ. Script lưu thêm argv và log benchmark, cùng kết quả tiến độ sau mỗi model. Những thay đổi này không sửa công thức KLD, chấm điểm tiếng Việt hay tiêu chí gate. Số tốc độ Task 3 với giới hạn offload tường minh không được xem là cùng cấu hình engine với phép sweep dùng mặc định.


Kết quả `results/quant.json`, benchmark lặp 5 lần với cùng `-ngl 12` ở hai quant; tốc độ ghi mean ± stddev:

| Bản quant | GiB | tg128 token/s | pp512 token/s | Mean KLD | Same-top % | PPL quant/base | Điểm Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Qwen3-8B-Q4_K_M | 4,68 | 9.8 ± 0.6 | 881,8 ± 10,7 | 0,012659 | 91,225 | 1,013721 | 24/30 (80%) | Qua |
| Qwen3-8B-Q8_0 | 8,11 | 6.3 ± 0.1 | 611,6 ± 13,9 | 0,000601 | 96,471 | 1,001339 | 24/30 (80%) | Qua |

Cả hai bản đều qua cửa 1 (mean KLD ≤ 0,05, same-top ≥ 90%) và cửa 3 (Q4 giảm 0 điểm phần trăm so với Q8). Q8 bám sát phân phối BF16 hơn, nhưng trên 30 câu tiếng Việt này thì điểm tổng ngang nhau (24/30, vẫn sai 6 câu). Cửa 2 cho context dài chưa đo.

Trên cấu hình chia tải CPU/GPU này (`-ngl 12`), Q4 có tốc độ decode cao hơn Q8 khoảng **54,5%** và prefill cao hơn khoảng **44,2%**. Như vậy thực tế đo ở đây cho thấy quant có làm tăng tốc cả prefill chứ không chỉ decode. Vì không benchmark bản BF16 nên chỉ so sánh trực tiếp được Q4 với Q8.

Lệnh tái lập sau khi đã có base logits:

```powershell
python steps/3_quant.py --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf --kld-base results/Qwen3-8B-BF16.kld --ctx 512 --chunks 8 --repeats 5 --reference models/Qwen3-8B-Q8_0.gguf --gpu-layers 12
```

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO đặt trước khi chạy Task 4: TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Phép đo dùng Qwen3-8B-Q4_K_M, open-loop Poisson, các mức slot 1, 2, 4, 20 request mỗi mức rate, output 32 token với ignore_eos và seed 22. Dùng dải rate tự chọn bởi starter, warm-up các slot trước khi đo và giữ context 4096 cell mỗi slot.

Task 4 chạy trước Task 3 nên việc chọn Q4_K_M ở bước này chỉ để khảo sát hiệu năng trước. Ngoài ra, hàm tìm knee của starter chỉ xét TTFT, lỗi và độ ổn định, nên khi phân tích cần đối chiếu thêm ITL p50/p95 và goodput.

Lần khảo sát đầu dùng rate tự chọn 0,138–0,831 req/s; dữ liệu và log được lưu riêng tại `results/sweep-initial/` trước khi đo bổ sung.

| Slot | Số mức tải đã đo | TTFT p95 tại 0,138 req/s (s) | ITL p50 tại 0,138 req/s (ms) | Knee (req/s) | Goodput lớn nhất quan sát (req/s) |
|---|---:|---:|---:|---|---:|
| 1 | 1 | 8,550 | 95,7 | Chưa tìm được | 0,0471 |
| 2 | 5 | 3,643 | 77,7 | Chưa tìm được | 0,1652 |
| 4 | 6 | 2,132 | 125,4 | Chưa tìm được | 0,0504 |

Cả ba cấu hình đều trượt TTFT SLO ngay ở rate thấp nhất nên `knee_rate` là `null`. Với 1 slot, script dừng ngay sau mức đầu vì TTFT p95 vượt 2,5 × SLO, chưa đủ 4 mức tải theo verifier.

Ở 4 slot, mức 0,346 req/s có TTFT p95 là 1,269 s nhưng không được tính là knee vì các mức thấp hơn đã trượt; ITL p50 tại đây cũng lên tới 185,5 ms, vượt xa ngưỡng 100 ms. Tăng số slot giúp giảm thời gian chờ nhưng làm chậm nhịp decode. Tất cả điểm đo đều không lỗi request và được starter đánh dấu `stable`, nhưng ổn định hàng chờ không có nghĩa là đạt SLO. Goodput lớn nhất trong bảng là giá trị quan sát được trên các mức tải, không phải goodput tại knee.

Kế hoạch bổ sung: giữ nguyên SLO, model, output, seed và số request; khảo sát các rate 0,05 / 0,08 / 0,11 / 0,138 req/s cho các slot 1, 2, 4. Tăng stop-factor lên 10 chỉ để hạn chế dừng sớm; không thay đổi tiêu chí đạt SLO hay cách tính knee.

Phép đo bổ sung đã hoàn tất; `results/sweep.json` và `results/sweep.svg` hiện chứa lần đo này. Mỗi đường có đủ bốn mức tải, tất cả điểm đều không có lỗi request và được starter đánh dấu stable.

| Slot | TTFT p95 tại 0,05 / 0,08 / 0,11 / 0,138 req/s (s) | Knee theo starter (req/s) |
|---|---|---|
| 1 | 3,142 / 4,190 / 5,033 / 5,359 | Chưa tìm được |
| 2 | 1,301 / 2,784 / 3,823 / 2,659 | 0.05 |
| 4 | 1,687 / 2,253 / 1,465 / 1,471 | 0.05 |

| Slot | ITL p50 tại knee (ms) | ITL p95 tại knee (ms) | Goodput tại knee (req/s) | Tỷ lệ request đạt cả ngưỡng TTFT và ITL |
|---|---:|---:|---:|---:|
| 2 | 66,7 | 121,2 | 0,0372 | 75% |
| 4 | 81,0 | 161,6 | 0,0297 | 60% |

ITL ở đây được tính trung bình trên các khoảng cách streaming của từng request, sau đó lấy p50/p95 giữa các request. Goodput của starter chỉ đếm request có TTFT ≤ 2 s và ITL trung bình ≤ 100 ms, chia cho tổng thời gian phép đo.

Ở 2 slot và 4 slot, knee theo TTFT đều là 0.05 req/s, trong đó 2 slot tốt hơn hẳn về cả TTFT, ITL p50/p95 lẫn goodput. Tuy nhiên, ITL p95 của cả hai đều vượt 100 ms (chỉ 75% và 60% request đạt đồng thời hai ngưỡng), nên chưa cấu hình nào đáp ứng trọn vẹn SLO. Với 1 slot, ITL p95 giữ quanh 82–84 ms nhưng TTFT p95 luôn trượt.

Ở 4 slot, TTFT p95 giảm xuống dưới 2 s tại 0,11 và 0,138 req/s, nhưng starter đã dừng xét knee từ điểm trượt ở 0,08 req/s. Đường đo không đơn điệu phần nào do mỗi mức chỉ chạy 20 request nên khá nhạy với biến động của máy.

Lệnh tái lập phép đo bổ sung:

```powershell
python steps/4_sweep.py --model models/Qwen3-8B-Q4_K_M.gguf --np 1 2 4 --rates 0.05 0.08 0.11 0.138 --n 20 --n-predict 32 --slo-ttft 2 --slo-itl 0.1 --stop-factor 10
```

![Knee](../results/sweep.svg)

## Giới hạn

Phép đo thực hiện trên một máy laptop (RTX 3060 6 GB, RAM 24 GB, Windows 11), với số lần lặp ít (5 lần cho benchmark, 20 request mỗi mức tải cho sweep), nên p95 dễ bị ảnh hưởng bởi các đợt request dồn hoặc trạng thái nhiệt/điện của máy.

Phần đánh giá chất lượng mới chạy trên 8 chunk × 512 token LogiX và 30 câu tiếng Việt; chưa kiểm tra context dài, tool calling thực tế hay benchmark bản BF16. Ngoài ra, Task 3 cố định 12 layer GPU còn Task 4 dùng offload mặc định của engine, nên hai bộ số liệu này không ghép chung thành một cấu hình triển khai duy nhất.
