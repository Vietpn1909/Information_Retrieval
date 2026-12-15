# Sinh câu trả lời

> Tổng quan dự án: [README](../README.md). Quy ước chung: [HUONG_DAN_THANH_VIEN.md](HUONG_DAN_THANH_VIEN.md).

> **Quan hệ với phần của Vinh.** `scripts/evaluate_answers.py` [M5] chấm câu trả lời của một LLM bên ngoài
> (Claude Haiku) trên mẫu 200 câu. Ở đây bộ đọc là FLAN-T5 chạy trong máy, tất định, nên chấm được toàn bộ 7405 câu và ai
> cũng chạy lại được. Hai bên dùng chung hàm chấm `hmr.eval.answer`, và cho cùng một kết luận (xem cuối file).

Bước cuối của hệ thống: lấy `top_n` đoạn đầu trong run của một cấu hình truy xuất, đưa cho bộ đọc FLAN-T5 sinh câu trả
lời ngắn, rồi chấm Exact Match (EM) và F1 theo cách chấm chính thức của HotpotQA. Bộ đọc dùng nguyên mô hình có sẵn,
không huấn luyện thêm. Mục đích là đo xem chất lượng truy xuất chuyển thành chất lượng câu trả lời tới đâu, không phải
để đạt kỷ lục EM.

## Chạy

```bash
uv sync --extra dense                     # cần torch + transformers (đã có trong extra dense)
uv run python scripts/answer_questions.py --run runs/rerank_hybrid.txt --device cuda
uv run python scripts/answer_questions.py --run runs/bm25_tuned.txt runs/hybrid_rrf.txt gold \
    --device cuda --csv-out runs/answer/dev.csv
```

- `--run` nhận run file của **mọi** cấu hình, kể cả đa bước. `gold` nghĩa là đưa thẳng 2 đoạn vàng: mức trần khi truy xuất hoàn hảo.
- `--reader`, `--top-n` nhận nhiều giá trị để dò; mặc định lấy từ `config/parts/answer.yaml`.
- Mỗi lần chạy ghi `runs/answer/<run>.<split>.<reader>.top<n>.jsonl` (không commit), gồm câu hỏi, đáp án, dự đoán, EM, F1,
  doc_id đã dùng và cờ "có đủ 2 đoạn vàng". Vinh dùng file này để phân tích lỗi.
- Trên CPU, FLAN-T5-large mất khoảng 1 giây mỗi câu; nên dùng `flan_t5_base` hoặc `--limit` khi không có GPU.

## Cài đặt

| File | Nội dung |
|---|---|
| `eval/answer.py` [M5] | chấm EM / F1 theo script chính thức HotpotQA (dùng chung với `evaluate_answers.py`) |
| `answer/reader.py` | `Seq2SeqReader`: prompt, cắt độ dài, sinh tham lam (tất định); bf16 trên GPU |
| `scripts/answer_questions.py` | đọc run, gọi bộ đọc, chấm điểm, ghi bảng CSV |
| `config/parts/answer.yaml` | mô hình, `top_n`, độ dài tối đa, thiết bị |
| `tests/test_answer.py` | thứ tự đoạn trong prompt, cắt độ dài (test EM / F1 ở `test_eval_answer.py`) |

**Prompt** theo đúng mẫu FLAN "Read this and answer the question": các đoạn `title: text` theo thứ tự xếp hạng, câu hỏi ở cuối.
Nếu vượt `max_input_tokens`, bộ đọc bỏ dần các đoạn xếp hạng thấp nhất, nên câu hỏi không bao giờ bị cắt.

**Bài học về prompt.** Bản đầu đặt câu hỏi trước các đoạn và dặn "trả lời bằng cụm từ ngắn, hoặc yes / no". Mô hình khi đó trả lời
yes / no cho 998/1000 câu, EM chỉ 3–5%. Thử nhanh trên 200 câu train (5 đoạn đầu của `rerank_hybrid`):

| Prompt | base: EM | large: EM | Số câu trả lời yes/no (trên 200) |
|---|---|---|---|
| Câu hỏi trước, dặn "yes hoặc no" | 0,030 | 0,040 | 200 |
| Đoạn văn trước, `Q: ... A:` | 0,545 | 0,585 | 10 |
| **Mẫu FLAN, câu hỏi cuối** (đang dùng) | **0,570** | **0,590** | 9–10 |
| Dặn "trả lời ngắn", câu hỏi cuối | 0,550 | 0,585 | 10 |

Trong 200 câu này có đúng 10 câu đáp án là yes/no, khớp với 9–10 câu yes/no mà các prompt tốt sinh ra.

## Chọn bộ đọc (train, không dùng dev) — `runs/answer/tune.csv`

1.000 câu train đầu tiên, ứng viên lấy từ `rerank_hybrid`. "Đủ vàng" là tỉ lệ câu có cả 2 đoạn vàng trong ngữ cảnh đưa vào bộ đọc.

| Bộ đọc | top_n | EM | F1 | F1 bridge | F1 comparison | Đủ vàng | ms/câu (GPU) |
|---|---|---|---|---|---|---|---|
| flan-t5-base | 2 | 0,592 | 0,670 | 0,660 | 0,713 | 0,688 | 10 |
| flan-t5-base | 5 | 0,622 | 0,687 | 0,689 | 0,678 | 0,827 | 16 |
| flan-t5-base | 10 | 0,612 | 0,677 | 0,677 | 0,679 | 0,879 | 36 |
| flan-t5-large | 2 | 0,637 | 0,710 | 0,688 | **0,809** | 0,688 | 20 |
| flan-t5-large | 3 | 0,657 | 0,726 | 0,710 | 0,802 | 0,776 | 24 |
| **flan-t5-large** | **5** | 0,670 | 0,738 | 0,732 | 0,767 | 0,827 | 35 |
| flan-t5-large | 10 | **0,673** | **0,742** | **0,733** | 0,784 | 0,879 | 642* |

\* Đầu vào 10 đoạn làm bộ nhớ GPU 16 GB đầy, tràn sang RAM nên chậm bất thường.

Chọn **flan-t5-large, top_n = 5**. 10 đoạn chỉ thêm 0,4 điểm F1 mà chậm hơn 18 lần. Hai quan sát:

- **Thêm đoạn không phải lúc nào cũng tốt.** Tỉ lệ đủ vàng tăng từ 69% lên 88%, nhưng F1 khi đã đủ vàng giảm (large: 0,885 → 0,818)
  vì các đoạn nhiễu làm bộ đọc phân tâm. Với câu comparison, 2 đoạn là tốt nhất.
- **Truy xuất là nút thắt.** Khi thiếu đoạn vàng, F1 chỉ còn khoảng 0,19–0,32, thấp hơn nhiều so với khi đủ vàng (0,82–0,88).

## Kết quả trên dev — `runs/answer/dev.csv`

| Ngữ cảnh đưa vào bộ đọc | EM | F1 | F1 bridge | F1 comparison | Đủ 2 đoạn vàng trong 5 đoạn |
|---|---|---|---|---|---|
| 5 đoạn đầu của `bm25_tuned` | 0,405 | 0,516 | 0,482 | 0,653 | 44,3% |
| 5 đoạn đầu của `hybrid_rrf` | 0,438 | 0,555 | 0,520 | **0,693** | 61,2% |
| 5 đoạn đầu của `rerank_hybrid` | 0,490 | 0,610 | 0,591 | 0,688 | 75,2% |
| 5 đoạn đầu của `hybrid_2hop` | 0,478 | 0,599 | 0,577 | 0,689 | 66,2% |
| 5 đoạn đầu của `hybrid_2hop_rerank` | **0,499** | **0,621** | **0,604** | 0,689 | **77,1%** |
| 2 đoạn vàng (mức trần) | 0,649 | 0,790 | 0,807 | 0,724 | 100% |

Bộ đọc cố định (flan-t5-large, 5 đoạn), chỉ đổi bộ truy xuất:

- **Truy xuất tốt hơn thì trả lời tốt hơn, đúng theo thứ tự của nDCG@10.** Từ BM25 lên lai + xếp hạng lại, F1 tăng 9,4 điểm
  (0,516 → 0,610), phần lớn ở câu bridge (+10,9 điểm).
- **Khoảng cách tới mức trần vẫn còn 18 điểm F1** (0,610 so với 0,790). Với `rerank_hybrid`, ở 24,8% số câu bộ đọc không nhận được
  đủ 2 đoạn vàng, và F1 ở nhóm này chỉ 0,228 so với 0,737 khi đủ. Đây là phần truy xuất đa bước có thể cải thiện.
- **Câu comparison không hưởng lợi từ xếp hạng lại** (0,693 → 0,688), vì truy xuất lai đã đưa đủ hai đoạn lên đầu.
  Với câu loại này, bộ đọc chứ không phải truy xuất là giới hạn: ngay cả với 2 đoạn vàng, F1 comparison chỉ 0,724.
- **Đa bước tăng F1 ở câu bridge.** So với cấu hình một lượt tương ứng (kiểm định cặp theo câu, như `runs/eval/so_sanh.csv`):
  - `hybrid_2hop` so với `hybrid_rrf`: F1 +4,4 điểm (KTC 95% [+3,8, +5,1]), câu bridge +5,7.
  - `hybrid_2hop_rerank` so với `rerank_hybrid`: F1 +1,1 điểm ([+0,7, +1,4]), câu bridge +1,3. Cả hai p < 0,001.

  Câu comparison không đổi ở cả hai cặp (p > 0,4). Khoảng cách tới mức trần còn 16,9 điểm F1.
- **Điểm dev thấp hơn train** (F1 0,610 so với 0,738 với cùng cấu hình), vì dev của HotpotQA chỉ gồm câu khó (`hard`),
  còn train lấy mẫu cả ba mức. Không dùng dev để chọn tham số.

## Hạn chế

- FLAN-T5 được huấn luyện trên một tập lớn gồm nhiều bộ dữ liệu, có thể gồm cả phần train của HotpotQA. Dev không có trong đó,
  nhưng nên coi số tuyệt đối là tham khảo; phép so sánh **giữa các cấu hình truy xuất** (cùng bộ đọc) mới là điều báo cáo cần.
- Chọn prompt bằng 200 câu train và chọn bộ đọc bằng 1.000 câu train, chưa dò kỹ hơn.
- Bộ đọc không chỉ ra câu bằng chứng (`RankedPassage.sent_ids` vẫn trống), nên chưa có độ đo mức câu của HotpotQA.

## So với bộ đọc Claude Haiku của Vinh

Cùng 3 bộ truy xuất và mức trần. Bộ đọc Haiku chấm trên mẫu 200 câu (`runs/eval/tra_loi.csv`), FLAN-T5 trên toàn bộ 7405 câu:

| Ngữ cảnh | F1 Haiku (200 câu) | F1 FLAN-T5-large (7405 câu) |
|---|---|---|
| 5 đoạn đầu của BM25 | 0,457 | 0,516 |
| 5 đoạn đầu của lai | 0,518 | 0,555 |
| 5 đoạn đầu của lai + rerank | 0,597 | 0,610 |
| 2 đoạn vàng (mức trần) | 0,771 | 0,790 |

Hai bộ đọc khác hẳn nhau nhưng cho cùng thứ tự và khoảng cách tới mức trần gần như nhau (17–18 điểm F1). Kết luận
"truy xuất tốt hơn thì trả lời tốt hơn, và phần thiếu chủ yếu nằm ở truy xuất" vì vậy không phụ thuộc bộ đọc.
Haiku thấp hơn ở BM25 chủ yếu vì nó được phép trả lời "unknown" (39% số câu), còn FLAN-T5 luôn đoán.
