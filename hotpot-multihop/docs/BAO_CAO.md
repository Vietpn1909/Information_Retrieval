# Truy xuất đa bước trên HotpotQA: từ chỉ mục ngược đến truy xuất lặp có dẫn hướng

Báo cáo bài tập lớn học phần **Truy vấn dữ liệu (IT5411)**, HUST.

Giảng viên hướng dẫn: Trần Đức Thắng, Lê Thanh Hương.

Nhóm thực hiện:

| Mã | Họ tên | MSSV |
|---|---|---|
| M1 (Nguyên) | Phạm Nguyễn Hùng Nguyên | 20260082E |
| M2 (Việt) | Phạm Nguyên Việt | 20250751E |
| M3 (Khiêm) | Phạm Gia Khiêm | 20260037E |
| M4 (Cường) | Hoàng Đức Cường | 20225698 |
| M5 (Vinh) | Nguyễn Quang Vinh | 20250752E |

> Mọi số liệu đã chạy thật, lấy từ `runs/eval/`, `runs/sparse/`, `runs/dense/`, `runs/multihop/`, `runs/answer/`. Độ trễ ở
> mục 5 đo trên cùng một máy cho mọi cấu hình.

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

Văn bản được đưa về chữ thường, tách từ, bỏ stopword và rút gọn bằng Porter stemmer, rồi lập thành chỉ mục ngược có vị trí
từ gồm 105 862 đoạn văn, 192 823 term và 4.5 triệu posting. Trên tập dev, bỏ stopword giúp mỗi câu hỏi phải chấm ít posting
hơn 11 lần mà không giảm chất lượng, còn stemming tăng nDCG@10 thêm 1.3 điểm (0.7095 → 0.7228).

Postings được nén bằng delta kết hợp variable-byte (IIR mục 5.3): mỗi `doc_id` được thay bằng khoảng cách tới `doc_id` liền
trước, sau đó mỗi số chỉ dùng số byte vừa đủ. Không nén delta cho vị trí từ, vì đoạn văn ngắn nên hầu hết vị trí đã vừa một byte.
Để không phải giải mã cả danh sách khi tra cứu, skip pointer được đặt theo khối 64 posting ngay trên dãy byte đã nén: thêm 4.8%
dung lượng, thời gian giao hai term giảm 19%, và nhanh hơn 7.6 lần khi một term phổ biến gấp từ 100 lần term kia.

| | Không nén | Delta + VByte | Thay đổi |
|---|---|---|---|
| Postings (doc_id, tf, vị trí) | 60.6 MB | 17.0 MB | nhỏ đi 3.6 lần |
| File chỉ mục | 74.0 MB | 22.9 MB | nhỏ đi 3.2 lần |
| RAM sau khi nạp | 156.8 MB | 75.7 MB | nhỏ đi 2.1 lần |
| Đọc lại toàn bộ postings | 0.36 s | 0.80 s | chậm hơn 2.2 lần |
| BM25 đã tinh chỉnh, thời gian mỗi câu | 21.0 ms | 22.9 ms | chậm hơn 9% |
| BM25 đã tinh chỉnh, R@100 / nDCG@10 | 0.9099 / 0.7214 | 0.9099 / 0.7214 | không đổi |

Nén không làm mất thông tin: trên 7405 câu dev, run của TF-IDF, BM25 và champion list trùng từng byte giữa hai chỉ mục (kiểm
chứng lại độc lập khi review). File và RAM tính cả phần lợi do đổi kiểu dữ liệu trong Python; riêng phần nén giảm file 2.9 lần
và RAM 1.6 lần. Chi tiết: `docs/INDEX.md`, `runs/index/`.

### 4.2 Truy xuất thưa (M2)

TF-IDF theo ký pháp SMART và BM25, tự cài đặt. Dò 96 cặp (k1, b) trên train, tốt nhất là k1 = 0.9, b = 1.0. Bề mặt khá phẳng
quanh đỉnh: b lớn luôn có lợi, k1 lớn có hại vì 80% postings có tf = 1.

![Recall@100 theo k1 và b](hinh/bm25_k1_b.png)

### 4.3 Truy xuất dày, lai và rerank (M3)

BGE-small mã hoá đoạn văn, tìm bằng FAISS. Danh sách BM25 và dense được gộp bằng RRF (rrf_k = 20, trọng số 1 : 1.5), rồi
cross-encoder `bge-reranker-base` chấm lại 100 đoạn đầu. Hai bộ bổ sung cho nhau: top-100 chỉ trùng 19%.

### 4.4 Truy xuất đa bước (M4)

Hop 1 truy xuất bằng câu hỏi gốc. Từ đoạn đầu của hop 1, hệ thống trích **thực thể cầu nối**: những title có trong kho được
nhắc tới trong đoạn đó mà chưa xuất hiện trong câu hỏi. Title của kho đóng vai trò từ điển thực thể, nên không cần mô hình NER.
Mỗi thực thể thành một truy vấn hop 2, chạy bằng chính bộ truy xuất của hop 1, rồi mọi danh sách được gộp bằng RRF.

Ba cách sinh truy vấn hop 2 được so sánh:

- `entity_only`: chỉ tên thực thể.
- `entity`: câu hỏi kèm tên thực thể.
- `expand`: câu hỏi kèm title và câu đầu của đoạn hop 1 (phản hồi giả liên quan).

Phương án sinh truy vấn bằng LLM chưa làm.

Tham số được dò trên 1000 câu train với mục tiêu AllGold@10: số đoạn hop 1 dùng để trích, số thực thể, trọng số hop 2, và có bỏ hop
2 hay không khi câu hỏi đã nêu tên các đoạn đầu. Trên nền lai, `entity_only` tốt nhất với 1 đoạn hop 1, tối đa 5 thực thể, trọng số
1. AllGold@10 trên train của nó là 0.809, so với 0.789 của `entity` và 0.772 của `expand`. Trên nền BM25, ba chiến lược xếp theo
cùng thứ tự.

Cấu hình chốt là `hybrid_2hop`. Bản `hybrid_2hop_rerank` thêm cross-encoder chấm lại 100 đoạn đầu sau khi gộp hop. Chi tiết và
kết quả trên nền BM25: `docs/MULTIHOP.md`.

## 5. Kết quả

### 5.1 Trục 1: theo phương pháp truy xuất

| Cấu hình | P@5 | R@10 | R@100 | MAP | nDCG@10 | MRR | AllGold@10 | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF lnc.ltc | 0.267 | 0.769 | 0.909 | 0.589 | 0.682 | 0.804 | 0.567 | 11.8 | 35.5 |
| BM25 (k1=0.9, b=1.0) | 0.278 | 0.786 | 0.910 | 0.634 | 0.721 | 0.857 | 0.594 | 12.2 | 37.7 |
| Dense BGE-small | 0.303 | 0.807 | 0.912 | 0.710 | 0.776 | 0.902 | 0.642 | 11.4 | 13.3 |
| Lai BM25 + dense (RRF) | 0.318 | 0.853 | 0.943 | 0.734 | 0.805 | 0.916 | 0.716 | 26.3 | 48.5 |
| Lai + rerank, 1 hop | 0.348 | 0.903 | 0.943 | 0.837 | 0.882 | 0.964 | 0.811 | 231.3 | 257.8 |
| Lai, 2 hop | 0.328 | 0.880 | **0.973** | 0.731 | 0.803 | 0.879 | 0.771 | 47.4 | 77.0 |
| Lai, 2 hop + rerank | **0.352** | **0.919** | **0.973** | **0.848** | **0.892** | **0.965** | **0.843** | 247.6 | 279.7 |

Các bước cải thiện nDCG@10 đều có ý nghĩa thống kê (p < 0.001, `runs/eval/so_sanh.csv`):

- **BM25 so với TF-IDF**: nDCG@10 +3.9 điểm, nhưng R@100 không khác (p = 0.24). BM25 xếp hạng tốt hơn chứ không tìm được
  nhiều hơn.
- **Dense so với BM25**: nDCG@10 +5.5 điểm, R@100 cũng không khác (p = 0.36).
- **Lai so với dense**: R@100 +3.0 điểm. Đây là bước duy nhất ở trục này mở rộng được tập ứng viên, vì hai bộ bỏ sót những
  đoạn khác nhau.
- **Rerank so với lai**: nDCG@10 +7.8 điểm và AllGold@10 +9.5 điểm. R@100 giữ nguyên vì rerank chỉ sắp lại ứng viên.
- **2 hop so với lai một lượt**: R@100 +3.1 điểm và AllGold@10 +5.5 điểm, nhưng nDCG@10 không đổi (p = 0.22). MRR giảm từ
  0.916 xuống 0.879, vì các đoạn do truy vấn hop 2 lấy về chen vào đầu danh sách.
- **Rerank trên kết quả 2 hop**: nDCG@10 +8.9 điểm, AllGold@10 +7.2 điểm.
- **Cấu hình tốt nhất so với lai + rerank một lượt** (cặp so sánh thêm qua `ablation.extra_pairs`): nDCG@10 +0.9 điểm, R@100
  +3.1 điểm, AllGold@10 +3.1 điểm, cả ba với p < 0.001. Độ trễ chỉ tăng 16 ms (231 → 248 ms).

### 5.2 Trục 2: theo loại câu hỏi

| Cấu hình | Bridge nDCG@10 | Bridge AllGold@10 | Hop 1 @10 | Hop 2 @10 | Comparison nDCG@10 | Comparison AllGold@10 |
|---|---|---|---|---|---|---|
| TF-IDF lnc.ltc | 0.675 | 0.520 | 0.887 | 0.591 | 0.711 | 0.754 |
| BM25 (k1=0.9, b=1.0) | 0.712 | 0.540 | 0.895 | 0.609 | 0.758 | 0.810 |
| Dense BGE-small | 0.727 | 0.555 | 0.895 | 0.617 | 0.972 | 0.989 |
| Lai BM25 + dense (RRF) | 0.771 | 0.647 | 0.934 | 0.692 | 0.941 | 0.990 |
| Lai + rerank, 1 hop | 0.855 | 0.764 | 0.955 | 0.795 | 0.994 | 0.997 |
| Lai, 2 hop | 0.785 | 0.722 | 0.926 | 0.778 | 0.874 | 0.966 |
| Lai, 2 hop + rerank | **0.866** | **0.804** | 0.955 | **0.837** | 0.993 | 0.997 |

![Đủ 2 đoạn vàng theo loại câu](hinh/loai_cau.png)

- **Câu comparison gần như đã giải xong.** Từ dense trở đi, khoảng 99% số câu có đủ hai đoạn vàng trong top-10, vì tên cả hai
  thực thể có sẵn trong câu hỏi. Đa bước hầu như không còn gì để cải thiện ở nhóm này.
- **Câu bridge còn cách xa trần.** Cấu hình tốt nhất đạt AllGold@10 = 0.764. Đoạn hop 1 lọt top-10 ở 95.5% số câu, đoạn hop 2
  chỉ 79.5%.
- **Gộp lai có mặt trái**: trên câu comparison, nDCG@10 giảm từ 0.972 (dense) xuống 0.941 (p < 0.001), nhiều khả năng do
  thứ hạng kém hơn của BM25 kéo xuống. Rerank sửa được điểm này (0.994).

Số liệu một lượt cho biết dư địa của đa bước nằm ở đâu. Với cấu hình một lượt tốt nhất, 20.5% câu bridge trượt đoạn hop 2 khỏi
top-10. Trong số đó, **82%** đã có đoạn hop 1 trong top-10, và đoạn này nhắc đúng tên đoạn còn thiếu. Thông tin cần cho bước trích
thực thể cầu nối phần lớn đã có sẵn; việc còn lại là chọn đúng thực thể trong số nhiều tên riêng của đoạn. Con số này là cận trên,
vì hop 2 vốn được suy ra chủ yếu từ chính quan hệ nhắc tên đó (4594/5631 câu).

**Kiểm chứng giả thuyết "đa bước giúp mạnh ở bridge, gần như vô ích ở comparison".**

- **Đúng với câu bridge.** So với lai + rerank một lượt, bản 2 hop + rerank tăng AllGold@10 từ 0.764 lên 0.804 (+3.9 điểm, KTC
  95% [+3.4, +4.5]). Tỉ lệ đoạn hop 2 lọt top-100 tăng từ 87.2% lên 95.5%.
- **Đúng với câu comparison.** AllGold@10 không đổi (0.997 so với 0.997, p = 1.0).
- **Không có rerank, đa bước còn có hại cho câu comparison.** nDCG@10 giảm từ 0.941 xuống 0.874 (p < 0.001), vì hai đoạn vàng đã
  có từ hop 1, còn các đoạn hop 2 chỉ chen vào giữa. Rerank xoá được phần thiệt này (0.993).
- **Phần còn lại là xếp hạng, không phải tìm.** Sau đa bước + rerank, vẫn còn 16.3% câu bridge trượt đoạn hop 2 khỏi top-10.
  Nhưng đoạn đó đã lọt top-100 ở 95.5% số câu: thực thể đúng thường đã được trích, chỉ chưa được xếp lên đầu.

### 5.3 Trục 3: hiệu quả và hiệu năng

| Cấu hình chỉ mục | Postings (MB) | Dựng (s) | p50 (ms) | p95 (ms) | R@100 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (k1=0.9, b=1.0) | 34.5 | 7.9 | 12.2 | 37.7 | 0.910 | 0.721 |
| Nén delta + VByte | 10.3 | 7.3 | 16.1 | 49.3 | 0.910 | 0.721 |
| Champion list r=100 | 44.7 | 10.7 | 2.5 | 6.2 | 0.846 | 0.704 |
| Champion r=500, không skip | 52.7 | 10.3 | 5.5 | 15.9 | 0.905 | 0.721 |
| Champion r=500, skip √P | 52.7 | 10.9 | 5.8 | 16.1 | 0.905 | 0.721 |
| Champion r=500, skip 8 | 52.7 | 12.0 | 5.8 | 16.8 | 0.905 | 0.721 |
| Chỉ mục phân tầng | 69.1 | 11.6 | 5.0 | 16.6 | 0.686 | 0.610 |

![Đánh đổi hiệu quả và độ trễ](hinh/hieu_qua_do_tre.png)

Postings tính doc_id + tf và phần dựng thêm (champion list, tầng), không tính vị trí từ và overhead của Python.

- **Nén delta + VByte**: postings doc_id + tf giảm từ 34.5 xuống 10.3 MB (3.4 lần), kết quả trùng hệt. Đổi lại, độ trễ trung vị
  tăng 32% (12.2 → 16.1 ms), vì phải giải mã VByte bằng Python mỗi lần đọc postings. Phép đo riêng của M1 ở mục 4.1 cho mức chậm
  hơn nhỏ hơn (9%).
- **Champion list r = 500 là điểm vận hành tốt nhất của nhóm thưa**: nhanh hơn 2.2 lần so với vét cạn (5.5 so với 12.2 ms).
  nDCG@10 gần như giữ nguyên (0.721), R@100 mất 0.5 điểm. Đổi lại, postings tăng từ 34.5 lên 52.7 MB.
- **r = 100** nhanh hơn 4.9 lần nhưng R@100 mất 6.4 điểm, dồn vào câu bridge (mất 7.6 điểm).
- **Skip pointer không làm nhanh hơn.** Kết quả trùng hệt, còn độ trễ cao hơn khoảng 5% (5.5 → 5.8 ms), giống các lần đo trước.
  Skip pointer giảm số phép so sánh (M2 đo được giảm 23–32% với bước 8), nhưng trong Python chi phí kiểm tra bước nhảy lớn hơn
  phần tiết kiệm được.
- **Chỉ mục phân tầng bị lấn át hoàn toàn**: chậm hơn champion list r = 100 (5.0 so với 2.5 ms) mà nDCG@10 chỉ 0.610.
- **Rerank là bước đắt nhất**: 231 ms mỗi câu, gấp 8.8 lần cấu hình lai (26.3 ms). Bước hop 2 rẻ hơn nhiều: thêm 21 ms khi không
  rerank (26.3 → 47.4 ms), và 16 ms khi có rerank.

Mọi độ trễ trong mục 5 đo trên cùng một máy bàn (CPU Intel 24 luồng, RTX 5070 Ti 16 GB, Windows 11), trên toàn bộ 7405 câu dev,
sau 20 câu chạy nháp. Dense và rerank chạy trên GPU, phần còn lại trên CPU (Python thuần). Lần đo trước trên laptop (i5-11400H,
RTX 3060 Laptop) cho cùng thứ tự, nhưng rerank lên tới 1.1 giây mỗi câu vì GPU giảm xung ở 89 °C; số đó không dùng nữa.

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
| Lai, 2 hop | 66% | 0.478 | 0.599 | 0.577 | 0.689 |
| Lai, 2 hop + rerank | **77%** | **0.499** | **0.621** | **0.604** | 0.689 |
| Đưa sẵn 2 đoạn vàng (trần) | 100% | 0.649 | 0.790 | 0.807 | 0.724 |

Hai bộ đọc cho cùng thứ tự và cùng khoảng cách tới trần (17–18 điểm F1).

**Đa bước cải thiện cả câu trả lời.** So với cấu hình một lượt tương ứng (kiểm định cặp theo câu):

- `hybrid_2hop` so với lai một lượt: F1 +4.4 điểm (KTC 95% [+3.8, +5.1]).
- `hybrid_2hop_rerank` so với lai + rerank: F1 +1.1 điểm ([+0.7, +1.4]).

Cả hai p < 0.001. Toàn bộ phần tăng nằm ở câu bridge; câu comparison không đổi (p > 0.4). Mức tăng khi đã có rerank nhỏ hơn, vì
bộ đọc chỉ nhận 5 đoạn đầu: 2 hop đưa đoạn hop 2 vào top-100, nhưng chỉ đôi khi đẩy được nó lên top-5 (mục 5.5). Khoảng cách tới
trần còn 16.9 điểm F1. SP-F1 của cấu hình tốt nhất là 0.581 (lai + rerank: 0.577). Với lai + rerank, ở 25% số câu bộ đọc không nhận được
đủ 2 đoạn vàng, và F1 ở nhóm này chỉ 0.23 so với 0.74 khi đủ. Riêng câu comparison không hưởng lợi từ rerank (0.693 → 0.688);
ngay cả với 2 đoạn vàng, F1 comparison chỉ đạt 0.724, nên ở loại câu này bộ đọc mới là giới hạn.

Một bài học thực nghiệm: khi đặt câu hỏi trước các đoạn văn và dặn "trả lời cụm từ ngắn hoặc yes/no", FLAN-T5 trả lời yes/no cho
998/1000 câu (EM 3–5%). Đặt câu hỏi ở cuối theo đúng mẫu huấn luyện của FLAN nâng EM lên khoảng 0.59 trên cùng dữ liệu.

### 5.5 Phân tích lỗi

Trong mẫu 200 câu, cấu hình tốt nhất (lai + rerank) có 73 câu đạt F1 dưới 0.5. Báo cáo lấy ngẫu nhiên 50 câu trong số này, gán
nhãn tự động theo đúng thứ tự pipeline, rồi đọc từng câu để sửa nhãn. Sau đó thành viên Hoàng Đức Cường soát lại toàn bộ và chỉnh 4 dòng (3 dòng đổi nhãn, 1 dòng chỉ sửa ghi chú), nên nhãn cuối khác nhãn tự động ở 20 câu. Hồ sơ đầy đủ:
[`runs/eval/loi_50_ho_so.md`](../runs/eval/loi_50_ho_so.md), nhãn và lý do: `runs/eval/loi_50.csv`.

| Nguyên nhân | Số câu | Tỉ lệ |
|---|---|---|
| Hop 1 không lấy được đoạn đúng | 2 | 4% |
| Hop 1 đúng, trích sai thực thể cầu nối | 0 | 0% |
| Hop 2 không lấy được đoạn đúng | 27 | 54% |
| Đủ đoạn, LLM trả lời sai | 5 | 10% |
| Nhãn gốc sai hoặc mơ hồ | 8 | 16% |
| Trả lời đúng ý, khác cách viết | 8 | 16% |

> Nhãn do Claude gán, sau đó được Hoàng Đức Cường soát lại. Mẫu chỉ có 50 câu nên các tỉ lệ chỉ mang tính chỉ báo.

- **16/50 câu không phải lỗi của hệ thống**: nhãn gốc sai hoặc mơ hồ (8 câu), hoặc trả lời đúng ý nhưng khác cách viết (8 câu). Ví
  dụ, câu *"In what year was the most famous statute at Po Lin Monastery built?"* có đáp án gốc là *Tian Tan Buddha*, trong khi hệ
  thống trả lời đúng là 1993. F1 vì vậy đánh giá thấp hệ thống. Tương tự, câu *"What type of art does The Consul and Arlecchino have in common?"* có đáp án gốc là *music*, còn hệ thống trả lời *opera*, cụ thể hơn và vẫn đúng.
- **Trong 34 lỗi thật, 27 câu (79%) là trượt hop 2.** Ở 14 câu, đoạn hop 2 đã có trong danh sách nhưng ở hạng 6–100, ngoài tầm đọc
  của LLM; 13 câu còn lại nằm ngoài top-100.
- Mẫu lỗi điển hình: *"When was the singer of Miss Emily's Picture born?"*. Đoạn hop 1 đứng hạng 1 và nêu tên ca sĩ John Conlee,
  nhưng bốn đoạn tiếp theo là Mick Jagger, Mariah Carey, Gwen Stefani và David Bowie. Bộ truy xuất hiểu "ca sĩ" và "ngày sinh", còn
  tên ca sĩ thì chỉ biết được **sau khi** đọc đoạn thứ nhất.
- Trượt hop 1 (2 câu) có một ca đáng chú ý: câu hỏi gọi thực thể bằng biệt danh *"Prince of tenors"* chứ không bằng tiêu đề, nên đoạn về Franco Corelli nằm ngoài top-5 và hệ thống trả lời *unknown* thay vì *Rome*.
- Nhóm "trích sai thực thể cầu nối" bằng 0 vì mẫu lỗi lấy từ cấu hình một lượt, chưa có bước trích thực thể.
- **Đa bước sửa được bước tìm, chưa sửa được bước xếp hạng.** Chạy lại 27 câu trượt hop 2 bằng cấu hình 2 hop + rerank: 25 câu có
  đủ 2 đoạn vàng trong top-100 (trước là 14), nhưng chỉ 3 câu có đủ trong top-5 mà bộ đọc nhận.

## 6. Kết luận

1. **Mỗi thành phần đóng góp một việc khác nhau.** BM25 và dense có R@100 ngang nhau nhưng bỏ sót những đoạn khác nhau, nên gộp lại
   mới tăng được recall. Rerank không tăng recall nhưng đưa nDCG@10 từ 0.805 lên 0.882.
2. **Truy xuất một lượt có trần, và trần đó là hop 2.** Cấu hình một lượt tốt nhất vẫn trượt đoạn hop 2 khỏi top-10 ở 20.5% câu
   bridge, và 79% lỗi thật trong mẫu phân tích (27/34) thuộc loại này. Câu comparison thì gần như đã giải xong.
3. **Đa bước nâng được trần đó.** Từ đoạn hop 1, hệ thống trích thực thể cầu nối bằng title của kho rồi truy xuất lần hai. Đoạn hop 2
   lọt top-100 ở 95.5% câu bridge (từ 87.2%). Có thêm rerank, cấu hình tốt nhất đạt nDCG@10 0.892, AllGold@10 0.843 và F1 0.621.
   So với lai + rerank một lượt, mỗi độ đo đều cao hơn với p < 0.001, mà mỗi câu chỉ tốn thêm 16 ms. Phần lợi nằm ở câu bridge;
   câu comparison không đổi, đúng như giả thuyết.
4. **Đa bước cần rerank đi kèm.** Không có rerank, 2 hop tăng recall nhưng làm MRR giảm. Thứ hạng câu comparison cũng kém đi (nDCG@10
   0.941 → 0.874), vì các đoạn hop 2 chen vào đầu danh sách.
5. **Phần còn lại là xếp hạng, không phải tìm.** Sau đa bước, đoạn hop 2 đã có trong top-100 ở 95.5% câu bridge, nhưng còn 16.3% chưa
   lên top-10. Trong mẫu lỗi, 25/27 câu trượt hop 2 nay có đủ đoạn vàng trong top-100, nhưng chỉ 3 câu lên được top-5.
6. **Về hiệu năng**, champion list r = 500 là lựa chọn hợp lý nhất cho truy xuất thưa. Nén delta + VByte giảm postings 3.4 lần mà
   kết quả không đổi, đổi lại truy vấn chậm hơn vì giải mã bằng Python. Skip pointer và chỉ mục phân tầng không có lợi trong cài
   đặt này.

**Hạn chế.**

- Độ trễ của dense và rerank (GPU) không so trực tiếp được với BM25 (CPU, Python thuần), dù đo trên cùng một máy.
- EM/F1 của Claude Haiku chỉ chấm trên 200 câu và chưa chấm cho cấu hình 2 hop. Bộ đọc FLAN-T5 chấm toàn dev cho mọi cấu hình.
- Thứ tự hop suy ra bằng heuristic, nên 287 câu bridge không xác định được bị loại khỏi các số liệu theo hop.
- Đa bước chỉ trích thực thể bằng tra title, chưa thử sinh truy vấn bằng LLM. Vài tham số tốt nhất nằm ở biên lưới dò
  (`beam = 1`, `max_entities = 5`).

## 7. Việc còn lại trước khi nộp

- Nếu sửa code hoặc config: chạy lại `run_ablation.py run`, `report` và `plot_results.py`.

Cách chạy lại từng bảng: [DANH_GIA.md](DANH_GIA.md).
