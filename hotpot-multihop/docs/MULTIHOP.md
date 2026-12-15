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

## Nền truy xuất lai (`hybrid_rrf`)
Mỗi hop dùng truy xuất lai BM25 + dense của M3 thay cho BM25. Dò lại trên cùng 1.000 câu train, lưới thêm `stop_titles ∈ {0, 2}`
(bỏ hop 2 nếu title của 2 đoạn đầu hop 1 đều có trong câu hỏi, nhắm vào câu comparison). Tái lập:
```bash
uv run python scripts/multihop_experiments.py tune --base hybrid_rrf   # train: runs/multihop/tune_hybrid_rrf.csv
uv run python scripts/multihop_experiments.py eval --base hybrid_rrf   # dev:   runs/multihop/dev_hybrid_rrf.csv
```

Tham số tốt nhất mỗi chiến lược trên train (mục tiêu đủ 2 đoạn @10, hoà thì xét R@100):

| Chiến lược | beam | max_entities | hop_weight | stop_titles | Đủ 2 đoạn @10 (train) | R@100 (train) |
|---|---|---|---|---|---|---|
| expand | 1 | 3 | 0,5 | 2 | 0,772 | 0,9725 |
| entity | 1 | 3 | 1,0 | 0 | 0,789 | 0,9780 |
| entity_only | 1 | 5 | 1,0 | 0 | **0,809** | 0,9790 |

Dev 7.405 câu (độ trễ đo trên máy bàn RTX 5070 Ti, dense chạy GPU):

| Cấu hình | R@10 | R@100 | MAP | nDCG@10 | MRR | Comparison nDCG@10 | Đủ 2 đoạn @10 | Hop 2 trượt top-100 | ms/câu |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_rrf | 0,8527 | 0,9425 | 0,7340 | 0,8049 | 0,9161 | 0,9411 | 0,7159 | 12,77% | – |
| multihop_expand | 0,8598 | 0,9631 | 0,7337 | 0,8055 | 0,9144 | 0,9360 | 0,7298 | 8,17% | 67,8 |
| multihop_entity | 0,8703 | 0,9735 | 0,7472 | 0,8161 | 0,9168 | 0,9387 | 0,7495 | 4,90% | 75,0 |
| multihop_entity_only | 0,8800 | 0,9732 | 0,7307 | 0,8030 | 0,8789 | 0,8740 | 0,7710 | 4,55% | 43,5 |

- Cả ba chiến lược đều tăng bao phủ trên nền lai, kể cả `expand` (trên nền BM25 thì không). `entity_only` tốt nhất theo mục tiêu đã
  chọn trên train: đủ 2 đoạn @10 tăng 5,5 điểm, hop 2 trượt top-100 giảm từ 12,77% xuống 4,55%.
- Cái giá vẫn như trên BM25: thứ tự đầu danh sách kém đi (MRR 0,916 → 0,879), nhất là câu comparison (nDCG@10 0,941 → 0,874),
  vì danh sách hop 2 chỉ gồm tên thực thể chen vào top đầu.
- `stop_titles = 2` không được chọn: trung bình trên 84 cặp tham số, nó tăng nDCG@10 comparison 1,3 điểm nhưng giảm nhẹ R@100,
  và mục tiêu (đủ 2 đoạn @10) gần như không đổi.
- Cấu hình chốt trong `config/parts/multihop.yaml`: `hybrid_2hop` (= `entity_only` ở trên) và `hybrid_2hop_rerank` (thêm
  cross-encoder `bge-reranker-base` chấm lại 100 đoạn đầu sau khi gộp hop, như `rerank_hybrid` của M3). Rerank sửa được phần
  thứ tự bị kém đi mà vẫn giữ tập ứng viên rộng hơn. Trên dev, `hybrid_2hop_rerank` đạt nDCG@10 0,892, MRR 0,965, đủ 2 đoạn
  @10 0,843 và comparison nDCG@10 0,993. So với `rerank_hybrid` một lượt, nDCG@10 +0,9, R@100 +3,1 và đủ 2 đoạn @10 +3,1 điểm,
  cả ba với p < 0,001. F1 câu trả lời của FLAN-T5 là 0,621 (một lượt: 0,610). Bảng đầy đủ: `runs/eval/bang_ket_qua.md`, mục 5
  của `BAO_CAO.md`.

### Hạn chế
- Chưa kiểm định ý nghĩa thống kê trong bảng của mục này (bảng ablation chung của M5 có kiểm định cặp).
- Một số tham số chọn ở biên lưới (`beam = 1`, `max_entities = 5`), có thể chưa tối ưu.
