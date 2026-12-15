# Truy xuất đa bước [M4 – Cường]

## Luồng xử lý
Hop 1 (câu hỏi gốc) → lấy `beam` đoạn đầu → sinh truy vấn hop 2 → gộp mọi danh sách bằng RRF.
Tổng trọng số các truy vấn hop 2 bằng `hop_weight`; hop 1 có trọng số 1.

## Ba chiến lược
| Cấu hình | Truy vấn hop 2 |
|---|---|
| `multihop_expand` | câu hỏi + title + câu đầu đoạn hop 1 |
| `multihop_entity` | câu hỏi + thực thể cầu nối |
| `multihop_entity_only` | thực thể cầu nối |

**Thực thể cầu nối:** title trong corpus được nhắc trong đoạn hop 1, chưa có trong câu hỏi.

**Dừng:** đạt `max_hops`, không sinh được truy vấn mới, hoặc hop mới không thêm đoạn nào.

## Tái lập
```bash
uv run python scripts/multihop_experiments.py tune    # train
uv run python scripts/multihop_experiments.py eval    # dev
```
Thêm `--base hybrid_rrf` để dùng truy xuất lai (cần dựng dense trước, xem DENSE.md).
Kết quả: `runs/multihop/`.

## Kết quả
Dev 7.405 câu, bộ truy xuất mỗi hop: `bm25_tuned`. Tham số dò trên 1.000 câu train.

| Cấu hình | R@10 | R@100 | MAP | nDCG@10 | MRR | Đủ 2 đoạn @10 | Hop 2 trượt top-100 | ms/câu |
|---|---|---|---|---|---|---|---|---|
| bm25_tuned | 0,7858 | 0,9099 | 0,6339 | 0,7214 | 0,8568 | 0,5941 | 19,22% | – |
| multihop_expand | 0,7790 | 0,9099 | 0,6212 | 0,7095 | 0,8415 | 0,5806 | 19,22% | 491,6 |
| multihop_entity | 0,7988 | 0,9319 | 0,6414 | 0,7279 | 0,8556 | 0,6196 | 13,67% | 58,3 |
| multihop_entity_only | 0,8049 | 0,9419 | 0,6362 | 0,7202 | 0,8240 | 0,6384 | 10,34% | 33,9 |

| Chiến lược | beam | max_entities | hop_weight |
|---|---|---|---|
| expand | 5 | 3 | 0,25 |
| entity | 1 | 1 | 1,0 |
| entity_only | 1 | 3 | 1,0 |

### Nhận xét
- `entity_only` bao phủ tốt nhất: hop 2 trượt top-100 giảm từ 19,22% xuống 10,34%, đủ 2 đoạn @10 tăng 4,4 điểm phần trăm.
- Đổi lại MRR giảm (0,857 → 0,824) và nDCG@10 gần như không đổi.
- `entity` cân bằng hơn: MAP, nDCG@10 cao nhất, MRR gần bằng BM25.
- `expand` kém hơn BM25 ở mọi độ đo xếp hạng và chậm nhất. Giả thuyết (chưa kiểm chứng): truy vấn dài gây nhiễu.

## Phân tích hop 2
5.631 câu bridge dev xác định được đoạn hop 2. Tái lập: `uv run python scripts/analyze_multihop.py`.

| Cấu hình | Top-k | Một bước | Đa bước | Cứu được | Làm mất |
|---|---|---|---|---|---|
| entity | 10 | 60,9% | 64,3% | 228 | 34 |
| entity | 100 | 80,8% | 86,3% | 348 | 36 |
| entity_only | 10 | 60,9% | 68,9% | 521 | 69 |
| entity_only | 100 | 80,8% | 89,6% | 562 | 62 |

Title hop 2 nằm trong các thực thể trích được ở 17,5% số câu (`entity`) và 36,8% (`entity_only`).
Đây là điểm nghẽn chính: tham số đã dò chỉ dùng đoạn đầu của hop 1 (`beam = 1`) để trích thực thể.

### Hạn chế
- Chưa kiểm định ý nghĩa thống kê.
- Chưa thử với `hybrid_rrf` làm bộ truy xuất mỗi hop.
- Một số tham số chọn ở biên lưới, có thể chưa tối ưu.
