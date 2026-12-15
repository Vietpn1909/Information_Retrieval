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
Chưa chạy trên HotpotQA.
