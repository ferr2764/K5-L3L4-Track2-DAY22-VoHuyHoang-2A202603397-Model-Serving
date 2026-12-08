# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Võ Huy Hoàng - 2A202603397 · Máy: Intel Core i9-12900H, RAM 24 GB, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM), Windows 11 · Engine + phiên bản: llama.cpp 1.1.1-dev (build 13070, commit b40e0def7)
Model: Qwen3-8B · Ngày đo: 08/12/2026 · Python: 3.12.10 · Driver NVIDIA: 610.74

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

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

Đối chiếu thực tế với `Qwen3-8B-Q4_K_M.gguf`, `-c 4096`, `-np 1`, `-ctk f16 -ctv f16`: tính được **576 MiB**, server báo **576 MiB** cho 4096 cell, sai lệch **0,00%**, đạt yêu cầu ≤ 2%. Kết quả phù hợp vì Qwen3 dùng attention chuẩn với GQA; phép tính sử dụng số KV head thay vì số query head. Q4_K_M là kiểu quant của trọng số, còn cache trong phép đo này vẫn là f16. Công thức trên không áp dụng trực tiếp cho hybrid attention hoặc MLA.

Lệnh tái lập:

```powershell
python steps/1_kv.py --model models/Qwen3-8B-Q4_K_M.gguf --config data/configs/Qwen3-8B.json --ctx 4096 --cache-types f16
```

Để chạy trên Windows, đã sửa phần dừng tiến trình trong `servekit/server.py`: dùng `terminate()` thay cho `send_signal(SIGINT)` trên Windows vì cách cũ gây lỗi `Unsupported signal: 2`. Thay đổi này phục vụ quản lý tiến trình, không thay đổi công thức hay cách tính số đo.

## 2 · Thứ tự prompt

**Dự đoán trước khi chạy Task 2:** A sẽ có TTFT trung vị thấp hơn B vì khối system, luật và tool schema cố định nằm ở đầu prompt, cho phép tái sử dụng một prefix dài. Ở B, timestamp thay đổi gần đầu prompt sẽ làm prefix chung ngắn lại; do đó dự đoán `cache_n` thấp hơn và `prompt_n` cao hơn A.

Dự đoán B với `--cache-reuse 256` vẫn không đạt mức TTFT thấp như A: dựa trên hướng dẫn đã đọc về b12977, reuse không khắc phục được token mới thay đổi ở đầu prompt. Đây là giả thuyết có tham khảo tài liệu lab, chưa phải kết quả trên máy này; cần kiểm chứng với build 13070 đang sử dụng.

Kế hoạch đo: ba biến thể A (reuse 0), B (reuse 0), B (reuse 256), mỗi biến thể 20 lượt đo sau warm-up, một slot, cùng model Qwen3-8B-Q4_K_M.

Kết quả từ `results/prompt_order.json`, mỗi biến thể 20 lượt sau warm-up:

| Biến thể | TTFT trung vị (ms) | prompt_n trung vị | cache_n trung vị |
|---|---:|---:|---:|
| A, reuse 0 | 773 | 42,5 | 2990 |
| B, reuse 0 | 21586 | 3018,5 | 14 |
| B, reuse 256 | 21832 | 3018,5 | 14 |

B với reuse 0 có TTFT trung vị cao gấp khoảng **27,9 lần** A. A lấy được 2990 token từ cache và chỉ tính lại trung vị 42,5 token; B chỉ lấy được 14 token từ cache và phải tính lại trung vị 3018,5 token. Kết quả phù hợp với dự đoán: đặt timestamp thay đổi ở đầu làm mất khả năng tái sử dụng phần lớn prefix cố định.

Với B, tăng cache-reuse từ 0 lên 256 không cải thiện lượng cache: cache_n và prompt_n trung vị giữ nguyên; TTFT trung vị là 21,832 s so với 21,586 s. Chênh lệch TTFT khoảng 1,1% không đủ để kết luận reuse làm chậm; bằng chứng rõ hơn là không có thêm token được lấy từ cache. Quan sát trên build 13070 phù hợp với cơ chế đã mô tả trong tài liệu lab: reuse không vượt qua được token mới thay đổi ở đầu prompt. Khuyến nghị về bố cục là đặt system, luật và tool schema cố định trước, thông tin thay đổi sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
