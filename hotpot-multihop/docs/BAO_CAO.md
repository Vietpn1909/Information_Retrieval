# Truy xuất đa bước trên HotpotQA: từ chỉ mục ngược đến truy xuất lặp có dẫn hướng

Báo cáo bài tập lớn IT5411 Truy vấn dữ liệu, HUST. Nhóm: Nguyên (M1), Việt (M2), Khiêm (M3), Cường (M4), Vinh (M5).

> **Bản nháp.** Các mục 4.1, 4.4 và những dòng "chưa có" chờ phần của M1 và M4. Phần còn lại dùng số liệu đã chạy thật,
> lấy từ `runs/eval/`, `runs/sparse/`, `runs/dense/`.

## 1. Bài toán

Cho một câu hỏi và kho 105 862 đoạn văn Wikipedia, hệ thống trả về danh sách đoạn văn xếp hạng đủ để trả lời. Câu hỏi
HotpotQA cần ghép thông tin từ **hai** đoạn. Với câu loại *bridge*, đoạn thứ hai thường không có từ nào trùng với câu hỏi:

> *What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?*

Đoạn 1 (phim *Kiss and Tell*) cho biết vai này do Shirley Temple đóng. Đoạn 2 (*Shirley Temple*) mới có đáp án *Chief of
Protocol*, nhưng câu hỏi không nhắc tới tên bà.

**Số liệu mở đầu.** Trên 5631 câu bridge của tập dev xác định được đoạn hop 2, BM25 đã tinh chỉnh để lọt đoạn hop 2 khỏi
top-100 ở **19.2%** số câu, còn đoạn hop 1 chỉ bị lọt ở 3.5%. Truy xuất một lượt có trần, và trần đó nằm ở hop 2.

![Độ phủ hop 1 và hop 2 theo k](hinh/do_phu_hop.png)

## 2. Dữ liệu

HotpotQA bản *distractor*: 5000 câu train (dò tham số) và toàn bộ 7405 câu dev (báo cáo), gồm 5918 câu bridge và 1487 câu
comparison. Ngữ cảnh của mọi câu được gộp thành một kho chung, nên đoạn nhiễu của câu này là nhiễu thật của câu khác. Mỗi
câu có đúng 2 đoạn vàng. Toàn bộ dev thuộc mức `hard`, nên không tách kết quả theo `level`.

Đơn vị truy xuất là đoạn văn; dẫn chứng chấm thêm ở mức câu. Tiền xử lý dùng chung một hàm cho cả chỉ mục và truy vấn: chữ
thường, tách từ, bỏ stopword NLTK, Porter stemmer.

## 3. Cách đánh giá

Mọi cấu hình đi qua cùng một harness và được chấm trên cùng tập câu hỏi. Ngoài P@5, R@k, MAP, nDCG@10 và MRR, báo cáo dùng
**AllGold@10**: tỉ lệ câu có đủ cả hai đoạn vàng trong top-10. Đây là điều kiện cần để trả lời được câu hỏi hai bước. Chênh
lệch giữa hai cấu hình đi kèm khoảng tin cậy 95% (bootstrap theo câu hỏi) và p-value (kiểm định hoán vị).

Mọi tham số (k1, b, trọng số RRF, độ sâu rerank, cách chọn câu dẫn chứng) được dò trên train.

## 4. Hệ thống

### 4.1 Chỉ mục ngược và nén (M1)

*Chờ M1.* Chỉ mục hiện tại có vị trí từ và chưa nén: 192 823 term, 34.5 MB cho doc_id + tf và 23.2 MB cho vị trí từ, dựng
trong khoảng 15 giây.

### 4.2 Truy xuất thưa (M2)

TF-IDF theo ký pháp SMART và BM25, tự cài đặt. Dò 96 cặp (k1, b) trên train, tốt nhất là k1 = 0.9, b = 1.0. Bề mặt khá phẳng
quanh đỉnh: b lớn luôn có lợi, k1 lớn có hại vì 80% postings có tf = 1.

![Recall@100 theo k1 và b](hinh/bm25_k1_b.png)

### 4.3 Truy xuất dày, lai và rerank (M3)

BGE-small mã hoá đoạn văn, tìm bằng FAISS. Danh sách BM25 và dense được gộp bằng RRF (rrf_k = 20, trọng số 1 : 1.5), rồi
cross-encoder `bge-reranker-base` chấm lại 100 đoạn đầu. Hai bộ bổ sung cho nhau: top-100 chỉ trùng 19%.

### 4.4 Truy xuất đa bước (M4)

*Chờ M4.* Ba chiến lược cần so sánh: trích thực thể cầu nối, mở rộng truy vấn bằng phản hồi giả liên quan, và sinh truy vấn
bằng LLM.

## 5. Kết quả

### 5.1 Trục 1: theo phương pháp truy xuất

| Cấu hình | P@5 | R@10 | R@100 | MAP | nDCG@10 | MRR | AllGold@10 | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF lnc.ltc | 0.267 | 0.769 | 0.909 | 0.589 | 0.682 | 0.804 | 0.567 | 37.0 | 116.4 |
| BM25 (k1=0.9, b=1.0) | 0.278 | 0.786 | 0.910 | 0.634 | 0.721 | 0.857 | 0.594 | 37.0 | 117.2 |
| Dense BGE-small | 0.303 | 0.807 | 0.912 | 0.710 | 0.776 | 0.902 | 0.642 | 18.5 | 22.6 |
| Lai BM25 + dense (RRF) | 0.318 | 0.853 | 0.943 | 0.734 | 0.805 | 0.916 | 0.716 | 60.7 | 125.0 |
| Lai + rerank, 1 hop | 0.348 | 0.903 | 0.943 | 0.837 | 0.882 | 0.964 | 0.811 | 1095.0 | 1229.8 |
| Lai, 2 hop | chưa có (M4) | – | – | – | – | – | – | – | – |
| Lai, 2 hop + rerank | chưa có (M4) | – | – | – | – | – | – | – | – |

Các bước cải thiện nDCG@10 đều có ý nghĩa thống kê (p < 0.001, `runs/eval/so_sanh.csv`):

- **BM25 so với TF-IDF**: nDCG@10 +3.9 điểm, nhưng R@100 không khác (p = 0.24). BM25 xếp hạng tốt hơn chứ không tìm được
  nhiều hơn.
- **Dense so với BM25**: nDCG@10 +5.5 điểm, R@100 cũng không khác (p = 0.36).
- **Lai so với dense**: R@100 +3.0 điểm. Đây là bước duy nhất ở trục này mở rộng được tập ứng viên, vì hai bộ bỏ sót những
  đoạn khác nhau.
- **Rerank so với lai**: nDCG@10 +7.8 điểm và AllGold@10 +9.5 điểm. R@100 giữ nguyên vì rerank chỉ sắp lại ứng viên.

Hai cấu hình 2 hop chờ M4.

### 5.2 Trục 2: theo loại câu hỏi

| Cấu hình | Bridge nDCG@10 | Bridge AllGold@10 | Hop 1 @10 | Hop 2 @10 | Comparison nDCG@10 | Comparison AllGold@10 |
|---|---|---|---|---|---|---|
| TF-IDF lnc.ltc | 0.675 | 0.520 | 0.887 | 0.591 | 0.711 | 0.754 |
| BM25 (k1=0.9, b=1.0) | 0.712 | 0.540 | 0.895 | 0.609 | 0.758 | 0.810 |
| Dense BGE-small | 0.727 | 0.555 | 0.895 | 0.617 | 0.972 | 0.989 |
| Lai BM25 + dense (RRF) | 0.771 | 0.647 | 0.934 | 0.692 | 0.941 | 0.990 |
| Lai + rerank, 1 hop | 0.855 | 0.764 | 0.955 | 0.795 | 0.994 | 0.997 |

![Đủ 2 đoạn vàng theo loại câu](hinh/loai_cau.png)

- **Câu comparison gần như đã giải xong.** Từ dense trở đi, khoảng 99% số câu có đủ hai đoạn vàng trong top-10, vì tên cả hai
  thực thể có sẵn trong câu hỏi. Đa bước hầu như không còn gì để cải thiện ở nhóm này.
- **Câu bridge còn cách xa trần.** Cấu hình tốt nhất đạt AllGold@10 = 0.764. Đoạn hop 1 lọt top-10 ở 95.5% số câu, đoạn hop 2
  chỉ 79.5%.
- **Gộp lai có mặt trái**: trên câu comparison, nDCG@10 giảm từ 0.972 (dense) xuống 0.941 (p < 0.001), nhiều khả năng do
  thứ hạng kém hơn của BM25 kéo xuống. Rerank sửa được điểm này (0.994).

Giả thuyết "đa bước giúp mạnh ở bridge, gần như vô ích ở comparison" chưa kiểm chứng được khi chưa có M4, nhưng số liệu
một lượt đã cho biết dư địa nằm ở đâu. Với cấu hình tốt nhất, 20.5% câu bridge trượt đoạn hop 2 khỏi top-10. Trong số đó,
**82%** đã có đoạn hop 1 trong top-10 và đoạn này nhắc đúng tên đoạn còn thiếu. Thông tin cần cho
bước trích thực thể cầu nối phần lớn đã có sẵn; việc còn lại là chọn đúng thực thể trong số nhiều tên riêng của đoạn. Con số
này là cận trên, vì hop 2 vốn được suy ra chủ yếu từ chính quan hệ nhắc tên đó (4594/5631 câu).

### 5.3 Trục 3: hiệu quả và hiệu năng

| Cấu hình chỉ mục | Postings (MB) | Dựng (s) | p50 (ms) | p95 (ms) | R@100 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (k1=0.9, b=1.0) | 34.5 | 15.2 | 37.0 | 117.2 | 0.910 | 0.721 |
| Nén delta + VByte | – | chưa có (M1) | – | – | – | – |
| Champion list r=100 | 44.7 | 21.2 | 5.8 | 14.8 | 0.846 | 0.704 |
| Champion r=500, không skip | 52.7 | 22.4 | 13.3 | 39.8 | 0.905 | 0.721 |
| Champion r=500, skip √P | 52.7 | 21.7 | 14.3 | 41.7 | 0.905 | 0.721 |
| Champion r=500, skip 8 | 52.7 | 21.2 | 13.9 | 41.3 | 0.905 | 0.721 |
| Chỉ mục phân tầng | 69.1 | 23.4 | 11.8 | 42.5 | 0.686 | 0.610 |

![Đánh đổi hiệu quả và độ trễ](hinh/hieu_qua_do_tre.png)

Postings tính doc_id + tf và phần dựng thêm (champion list, tầng), không tính vị trí từ và overhead của Python.

- **Champion list r = 500 là điểm vận hành tốt nhất của nhóm thưa**: nhanh hơn 2.6 lần so với vét cạn (14.3 so với 37.0 ms),
  nDCG@10 gần như giữ nguyên (0.721), R@100 mất 0.5 điểm. Đổi lại, postings tăng từ 34.5 lên 52.7 MB.
- **r = 100** nhanh hơn 6.4 lần nhưng R@100 mất 6.4 điểm, dồn vào câu bridge (mất 7.6 điểm).
- **Skip pointer không làm nhanh hơn.** Kết quả trùng hệt, còn độ trễ cao hơn khoảng 4–7% ở cả hai lần đo. Skip pointer giảm số phép
  so sánh (M2 đo được giảm 23–32% với bước 8), nhưng trong Python chi phí kiểm tra bước nhảy lớn hơn phần tiết kiệm được.
- **Chỉ mục phân tầng bị lấn át hoàn toàn**: chậm hơn champion list r = 100 mà nDCG@10 chỉ 0.610.
- **Rerank là bước đắt nhất**: 1.1 giây mỗi câu, gấp 18 lần cấu hình lai.

Độ trễ đo trên Intel Core i5-11400H, 32 GB RAM, RTX 3060 Laptop 6 GB. Dense và rerank chạy trên GPU, phần còn lại trên CPU. GPU
chạm 89 °C và bị giảm xung khi chạy rerank, nên 1.1 giây cao hơn mức GPU này đạt được khi mát; máy
của M3 (RTX 4090) đo được 0.18 giây.

Đo lại nhanh trên một máy bàn (CPU Intel 24 luồng, RTX 5070 Ti; 500 câu dev, `scripts/benchmark_latency.py`,
`runs/latency/latency.csv`): BM25 15 ms, champion list r = 500 7 ms, dense 12 ms, lai 30 ms, lai + rerank **247 ms** mỗi câu.
Thứ tự và kết luận giữ nguyên; rerank vẫn chiếm gần 90% thời gian của cấu hình tốt nhất. **[CẦN BỔ SUNG – Vinh: chạy lại
`run_ablation.py run` trên một máy không giảm xung để mọi dòng của bảng trên cùng điều kiện]**

### 5.4 Dẫn chứng và câu trả lời

| LLM được đọc | Top-5 đủ 2 đoạn vàng | EM | F1 | Joint-F1 | Trả lời "unknown" | SP-F1 (toàn dev) |
|---|---|---|---|---|---|---|
| BM25 | 46% | 0.355 | 0.457 | 0.230 | 39% | 0.411 |
| Lai BM25 + dense | 63% | 0.395 | 0.518 | 0.285 | 29% | 0.477 |
| Lai + rerank | 72% | 0.470 | 0.597 | 0.376 | 23% | 0.577 |
| Đưa sẵn 2 đoạn vàng (trần) | 100% | 0.600 | 0.771 | – | 2% | – |

EM, F1 và Joint-F1 chấm trên **mẫu 200 câu dev** chọn ngẫu nhiên (seed 42), cùng một mẫu cho mọi cấu hình. SP-F1 chấm trên toàn bộ
7405 câu. LLM là Claude Haiku, prompt cố định, đọc 5 đoạn đầu và chỉ được dùng nội dung các đoạn đó.

- Truy xuất tốt hơn kéo theo câu trả lời tốt hơn ở từng bước: F1 +6.1 điểm khi chuyển từ BM25 sang lai (KTC 95% [+0.4, +11.9],
  p = 0.038) và +7.9 điểm khi thêm rerank ([+3.2, +12.7], p < 0.001).
- Vẫn còn 17.4 điểm F1 tới trần của tầng LLM ([+11.9, +23.1], p < 0.001). Phần lớn khoảng cách này do truy
  xuất; một phần nhỏ có thể do điều kiện trần chỉ đưa 2 đoạn, ít nhiễu hơn 5 đoạn.
- EM thấp ngay cả khi đọc đúng hai đoạn vàng (0.600), phần lớn vì khác cách viết: "40" so với "40 members", "Norwegian" so với
  "Norwegian language".

**Kiểm chứng bằng bộ đọc thứ hai, trên toàn bộ dev.** Để loại trừ khả năng kết luận trên chỉ đúng với Claude Haiku hoặc với mẫu
200 câu, nhóm chạy thêm FLAN-T5-large (mô hình mở, chạy trong máy, tất định) trên cả 7405 câu, cùng 5 đoạn đầu và cùng hàm chấm.
Mô hình và số đoạn chọn trên 1000 câu train (`docs/ANSWER.md`, `runs/answer/tune.csv`).

| FLAN-T5-large được đọc | Top-5 đủ 2 đoạn vàng | EM | F1 | F1 bridge | F1 comparison |
|---|---|---|---|---|---|
| BM25 | 44% | 0.405 | 0.516 | 0.482 | 0.653 |
| Lai BM25 + dense | 61% | 0.438 | 0.555 | 0.520 | 0.693 |
| Lai + rerank | 75% | 0.490 | 0.610 | 0.591 | 0.688 |
| Đưa sẵn 2 đoạn vàng (trần) | 100% | 0.649 | 0.790 | 0.807 | 0.724 |

Hai bộ đọc cho cùng thứ tự và cùng khoảng cách tới trần (17–18 điểm F1). Với lai + rerank, ở 25% số câu bộ đọc không nhận được
đủ 2 đoạn vàng, và F1 ở nhóm này chỉ 0.23 so với 0.74 khi đủ. Riêng câu comparison không hưởng lợi từ rerank (0.693 → 0.688);
ngay cả với 2 đoạn vàng, F1 comparison chỉ đạt 0.724, nên ở loại câu này bộ đọc mới là giới hạn.

Một bài học thực nghiệm: khi đặt câu hỏi trước các đoạn văn và dặn "trả lời cụm từ ngắn hoặc yes/no", FLAN-T5 trả lời yes/no cho
998/1000 câu (EM 3–5%). Đặt câu hỏi ở cuối theo đúng mẫu huấn luyện của FLAN nâng EM lên khoảng 0.59 trên cùng dữ liệu.

### 5.5 Phân tích lỗi

Trong mẫu 200 câu, cấu hình tốt nhất (lai + rerank) có 73 câu đạt F1 dưới 0.5. Báo cáo lấy ngẫu nhiên 50 câu trong số này, gán
nhãn tự động theo đúng thứ tự pipeline, rồi đọc từng câu để sửa nhãn (18 câu đổi nhãn). Hồ sơ đầy đủ:
[`runs/eval/loi_50_ho_so.md`](../runs/eval/loi_50_ho_so.md), nhãn và lý do: `runs/eval/loi_50.csv`.

| Nguyên nhân | Số câu | Tỉ lệ |
|---|---|---|
| Hop 1 không lấy được đoạn đúng | 1 | 2% |
| Hop 1 đúng, trích sai thực thể cầu nối | 0 | 0% |
| Hop 2 không lấy được đoạn đúng | 29 | 58% |
| Đủ đoạn, LLM trả lời sai | 5 | 10% |
| Nhãn gốc sai hoặc mơ hồ | 9 | 18% |
| Trả lời đúng ý, khác cách viết | 6 | 12% |

> Nhãn do Claude đọc và gán, **nhóm cần soát lại trước khi nộp**.

- **15/50 câu không phải lỗi của hệ thống**: nhãn gốc sai hoặc mơ hồ (9 câu), hoặc trả lời đúng ý nhưng khác cách viết (6 câu). Ví
  dụ, câu *"In what year was the most famous statute at Po Lin Monastery built?"* có đáp án gốc là *Tian Tan Buddha*, trong khi hệ
  thống trả lời đúng là 1993. F1 vì vậy đánh giá thấp hệ thống.
- **Trong 35 lỗi thật, 29 câu (83%) là trượt hop 2.** Ở 16 câu, đoạn hop 2 đã có trong danh sách nhưng ở hạng 6–100, ngoài tầm đọc
  của LLM; 13 câu còn lại nằm ngoài top-100.
- Mẫu lỗi điển hình: *"When was the singer of Miss Emily's Picture born?"*. Đoạn hop 1 đứng hạng 1 và nêu tên ca sĩ John Conlee,
  nhưng bốn đoạn tiếp theo là Mick Jagger, Mariah Carey, Gwen Stefani và David Bowie. Bộ truy xuất hiểu "ca sĩ" và "ngày sinh", còn
  tên ca sĩ thì chỉ biết được **sau khi** đọc đoạn thứ nhất.
- Nhóm "trích sai thực thể cầu nối" bằng 0 vì hệ thống hiện tại chỉ có một hop, chưa có bước trích thực thể.

## 6. Kết luận

1. **Mỗi thành phần đóng góp một việc khác nhau.** BM25 và dense có R@100 ngang nhau nhưng bỏ sót những đoạn khác nhau, nên gộp lại
   mới tăng được recall. Rerank không tăng recall nhưng đưa nDCG@10 từ 0.805 lên 0.882.
2. **Truy xuất một lượt có trần, và trần đó là hop 2.** Cấu hình tốt nhất vẫn trượt đoạn hop 2 khỏi top-10 ở 20.5% câu bridge, và
   83% lỗi thật trong mẫu phân tích thuộc loại này. Câu comparison thì gần như đã giải xong.
3. **Đa bước có dư địa rõ ràng**: ở 82% số lần trượt hop 2, đoạn hop 1 đã lấy được và có nhắc tên đoạn cần tìm.
4. **Về hiệu năng**, champion list r = 500 là lựa chọn hợp lý nhất cho truy xuất thưa. Skip pointer và chỉ mục phân tầng không có lợi
   trong cài đặt này.

**Hạn chế.** Độ trễ của dense, rerank (GPU) và BM25 (CPU, Python thuần) không cùng loại phần cứng. EM/F1 của Claude Haiku chỉ chấm
trên 200 câu (bộ đọc FLAN-T5 chấm toàn dev cho cùng kết luận). Thứ tự
hop suy ra bằng heuristic, nên 287 câu bridge không xác định được bị loại khỏi các số liệu theo hop.

## 7. Việc còn lại trước khi nộp

- M1 (đã merge): điền mục 4.1 từ phần "Tóm tắt cho báo cáo chung" cuối `docs/INDEX.md`, và dòng "Nén delta + VByte" ở mục 5.3
  (cấu hình `bm25_vbyte` của M5 và `bm25_tuned_vbyte` của M1 là một: giữ một tên).
- M4 (đã merge bản chạy trên BM25): chuyển sang nền `hybrid_rrf`, dò lại trên train, chốt tên cấu hình với `ablation.systems`,
  rồi điền mục 4.4, hai dòng cuối bảng 5.1, và kiểm chứng giả thuyết ở mục 5.2.
- Thêm dòng FLAN-T5 cho cấu hình 2 hop: `scripts/answer_questions.py --run runs/<cấu hình 2 hop>.txt`.
- Soát lại nhãn 50 câu lỗi do Claude gán (mục 5.5).
- Chạy lại `run_ablation.py run`, `report` và `plot_results.py` sau mỗi lần merge.

Cách chạy lại từng bảng: [DANH_GIA.md](DANH_GIA.md).
