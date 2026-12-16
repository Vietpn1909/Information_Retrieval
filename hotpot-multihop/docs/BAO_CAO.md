# Truy xuất đa bước trên HotpotQA: từ chỉ mục ngược đến truy xuất lặp có dẫn hướng

Báo cáo bài tập lớn học phần **Truy vấn dữ liệu (IT5411)**, Đại học Bách khoa Hà Nội.

Giảng viên hướng dẫn: Trần Đức Thắng, Lê Thanh Hương.

| Thành viên | MSSV |
|---|---|
| Phạm Nguyễn Hùng Nguyên | 20260082E |
| Phạm Nguyên Việt | 20250751E |
| Phạm Gia Khiêm | 20260037E |
| Hoàng Đức Cường | 20225698 |
| Nguyễn Quang Vinh | 20250752E |

## Danh mục từ viết tắt

| **Viết tắt** | **Thuật ngữ tiếng Anh (nếu có)** | **Ý nghĩa tiếng Việt** |
|---|---|---|
| BM25 | Best Matching 25 | Hàm xếp hạng xác suất dựa trên tf, idf và độ dài đoạn |
| TF-IDF | Term Frequency – Inverse Document Frequency | Trọng số tần suất từ nhân nghịch đảo tần suất tài liệu |
| SMART | System for the Mechanical Analysis and Retrieval of Text | Ký pháp mô tả sơ đồ trọng số tf-idf |
| RRF | Reciprocal Rank Fusion | Hợp nhất các danh sách xếp hạng theo nghịch đảo thứ hạng |
| VByte | Variable-byte code | Mã độ dài biến thiên theo byte |
| FAISS | Facebook AI Similarity Search | Thư viện tìm kiếm lân cận gần nhất trên vectơ |
| BGE | BAAI General Embedding | Họ mô hình mã hóa vectơ văn bản |
| R@$k$ | Recall at $k$ | Tỉ lệ đoạn chuẩn nằm trong $k$ kết quả đầu |
| P@$k$ | Precision at $k$ | Tỉ lệ kết quả đúng trong $k$ kết quả đầu |
| nDCG@$k$ | Normalized Discounted Cumulative Gain | Độ lợi tích lũy chiết khấu đã chuẩn hóa |
| MAP | Mean Average Precision | Trung bình của độ chính xác trung bình |
| MRR | Mean Reciprocal Rank | Trung bình nghịch đảo thứ hạng của kết quả đúng đầu tiên |
| AllGold@$k$ | (Độ đo của báo cáo) | Tỉ lệ câu hỏi có đủ cả hai đoạn chuẩn trong top-$k$ |
| EM, F1 | Exact Match, F1 score | Khớp chính xác và F1 của câu trả lời |
| SP-F1 | Supporting-facts F1 | F1 của việc chọn câu dẫn chứng |
| LLM | Large Language Model | Mô hình ngôn ngữ lớn |
| NER | Named Entity Recognition | Nhận dạng thực thể có tên |
| ANN | Approximate Nearest Neighbor | Tìm kiếm lân cận gần nhất xấp xỉ |
| HNSW | Hierarchical Navigable Small World | Chỉ mục ANN dạng đồ thị phân cấp |
| IVF | Inverted File (vectơ) | Chỉ mục ANN phân cụm vectơ |
| KTC | (Viết tắt tiếng Việt) | Khoảng tin cậy |

Báo cáo trình bày bài tập lớn học phần Truy vấn dữ liệu (IT5411): xây dựng hệ thống truy xuất đoạn văn cho các câu hỏi cần tổng hợp thông tin từ hai đoạn khác nhau trên bộ dữ liệu HotpotQA [1]. Phần cốt lõi (chỉ mục ngược, TF-IDF, BM25, nén postings, skip pointer, champion list, chỉ mục phân tầng) do nhóm tự cài đặt. Trên nền đó, nhóm bổ sung truy xuất dày (dense retrieval), truy xuất lai (hybrid), xếp hạng lại (rerank) bằng cross-encoder, truy xuất đa bước dựa trên thực thể cầu nối, mô hình đọc sinh câu trả lời và một khung đánh giá thống nhất. Mọi cấu hình được tính điểm bằng cùng một bộ độ đo trên toàn bộ tập dev và được so sánh bằng kiểm định thống kê theo cặp.

**Quy ước chung.** Trừ khi ghi khác, mọi số liệu được đo trên tập dev gồm 7405 câu hỏi và kho chung 105 862 đoạn văn. Các độ đo nằm trong khoảng từ 0 đến 1; khi so sánh, “1 điểm” nghĩa là chênh lệch 0.01. Số thập phân dùng dấu chấm để thống nhất với hình và bảng số liệu. Mọi tham số được tinh chỉnh trên tập train, không tinh chỉnh trên dev. Độ trễ là trung vị thời gian xử lý một câu hỏi. *Đoạn chuẩn* (gold passage) là đoạn văn được bộ dữ liệu đánh dấu là cần thiết để trả lời. Cấu hình *đơn bước* (single-hop) truy xuất một lần bằng câu hỏi gốc; cấu hình *đa bước* (multi-hop) truy xuất thêm bằng truy vấn sinh từ kết quả bước trước. Tên cấu hình trong mã nguồn được viết bằng chữ đánh máy, ví dụ `hybrid_2hop`.

## 1. Giới thiệu bài toán
### 1.1 Truy xuất thông tin nhiều bước
Cho một câu hỏi và một kho đoạn văn Wikipedia, hệ thống phải trả về danh sách đoạn văn xếp hạng sao cho các đoạn đứng đầu chứa đủ thông tin để trả lời. HotpotQA có hai loại câu hỏi. Câu hỏi *comparison* so sánh hai thực thể đã được nêu tên, nên truy xuất thông thường thường lấy được cả hai đoạn. Câu hỏi *bridge* (bắc cầu) phải đi qua một thực thể trung gian mà câu hỏi không nhắc đến, gọi là *thực thể cầu nối*. Ví dụ từ dữ liệu:

> *What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?*

Đoạn thứ nhất (phim *Kiss and Tell*) cho biết vai Corliss Archer do Shirley Temple đóng. Đoạn thứ hai (*Shirley Temple*) mới chứa đáp án *Chief of Protocol*. Do câu hỏi không chứa tên “Shirley Temple”, một lần truy xuất theo từ khóa rất khó lấy được đoạn thứ hai. Báo cáo gọi hai đoạn này lần lượt là đoạn *hop 1* và đoạn *hop 2*.

### 1.2 Động lực: giới hạn của truy xuất đơn bước
Trên 5631 câu hỏi bridge của tập dev xác định được đoạn hop 2, BM25 đã tinh chỉnh không đưa được đoạn hop 2 vào top-100 ở **19.2%** số câu, trong khi tỉ lệ này với đoạn hop 1 chỉ là 3.5%. Hình 1 cho thấy khoảng cách này tồn tại ở mọi cấu hình đơn bước, kể cả khi dùng truy xuất lai và xếp hạng lại. Như vậy truy xuất đơn bước có một giới hạn trên, và nguyên nhân chính nằm ở đoạn hop 2.

![](hinh/do_phu_hop.png)

*Hình 1. Tỉ lệ câu bridge có đoạn hop 1 và hop 2 trong top-$k$ (dev)*

### 1.3 Mục tiêu và đóng góp
Nhóm đặt ba mục tiêu và kiểm chứng bằng thực nghiệm đối chứng:
1. Tự cài đặt tầng truy xuất thưa (chỉ mục ngược, nén, TF-IDF, BM25 và các kỹ thuật tỉa không gian tìm kiếm), đồng thời đo sự đánh đổi giữa dung lượng, thời gian và chất lượng.
2. Định lượng mức cải thiện của truy xuất dày, truy xuất lai và xếp hạng lại trên từng loại câu hỏi.
3. Xây dựng truy xuất đa bước dựa trên thực thể cầu nối và kiểm chứng giả thuyết: *truy xuất đa bước cải thiện rõ ở câu hỏi bridge và hầu như không có tác dụng ở câu hỏi comparison*.

Các đóng góp chính:
- Truy xuất đa bước không cần mô hình NER: tập tiêu đề của kho đóng vai trò từ điển thực thể.
- Khung đánh giá thống nhất với độ đo AllGold@$k$, độ phủ theo từng hop, kiểm định bootstrap theo cặp và phân tích lỗi theo thứ tự các bước xử lý.
- Cấu hình tốt nhất (truy xuất lai, 2 hop, xếp hạng lại) vượt cấu hình đơn bước tốt nhất ở nDCG@10, R@100, AllGold@10 và F1 của câu trả lời (p < 0.001), trong khi độ trễ chỉ tăng 16 ms mỗi câu.

## 2. Cơ sở lý thuyết
### 2.1 Chỉ mục ngược và nén postings
Chỉ mục ngược ánh xạ mỗi term (từ mục) tới *postings*: danh sách các đoạn chứa term đó, kèm tần suất $\mathrm{tf}$ và vị trí của từng lần xuất hiện. Với một truy vấn, hệ thống chỉ đọc postings của các term trong truy vấn thay vì duyệt cả kho [2]. Dãy $\mathrm{doc\_id}$ trong postings tăng dần nên có thể nén qua hai bước [4]:
1. **Delta (gap).** Lưu khoảng cách tới $\mathrm{doc\_id}$ liền trước thay vì chính giá trị: $g_1 = d_1$ và $g_i = d_i - d_{i-1}$ với $i > 1$. Term càng phổ biến thì khoảng cách càng nhỏ.
2. **Variable-byte (VByte).** Mỗi số dùng vừa đủ số byte. Mỗi byte chứa 7 bit dữ liệu; bit cao bằng 1 đánh dấu byte cuối của số, nhờ đó khi đọc biết chỗ ngắt.

Ví dụ: ba $\mathrm{doc\_id}$ 824, 829 và 215406 có gap 824, 5 và 214577, chiếm 6 byte thay vì 12 byte. Với term `corliss` (12 đoạn), mười hai $\mathrm{doc\_id}$ chiếm 48 byte khi không nén, 36 byte nếu chỉ dùng VByte và 21 byte khi có thêm delta.

**Skip pointer.** Khi giao hai danh sách postings, skip pointer cho phép nhảy qua những đoạn không thể khớp. Với postings đã nén, skip pointer được đặt theo khối (64 posting mỗi khối) ngay trên dãy byte nén, nên không phải giải mã cả danh sách.

### 2.2 Mô hình xếp hạng thưa
Mọi mô hình thưa trong báo cáo được viết dưới dạng $\mathrm{score}(d,q)=\sum_{t\in q} w_q(t)\cdot \mathrm{impact}_t(d)$, nhờ đó các kỹ thuật tỉa không gian tìm kiếm dùng chung được cho mọi mô hình. Gọi $N$ là số đoạn, $\mathrm{df}_t$ là số đoạn chứa $t$, $|d|$ là độ dài đoạn và $\mathrm{avgdl}$ là độ dài trung bình.

**TF-IDF theo ký pháp SMART.** Sơ đồ `lnc.ltc` dùng cho đoạn văn: tf logarit, không dùng idf, chuẩn hóa cosine; cho câu hỏi: tf logarit, idf, chuẩn hóa cosine:
$$
w_{t,d}=\frac{1+\log_{10}\mathrm{tf}_{t,d}}{\sqrt{\sum_{t'}\bigl(1+\log_{10}\mathrm{tf}_{t',d}\bigr)^{2}}},\qquad
w_{t,q}\propto\bigl(1+\log_{10}\mathrm{tf}_{t,q}\bigr)\log_{10}\frac{N}{\mathrm{df}_t}.
$$

**BM25** [3]. Nhóm dùng biến thể có idf luôn dương:
$$
\mathrm{score}(d,q)=\sum_{t\in q}\ln\!\Bigl(1+\frac{N-\mathrm{df}_t+0.5}{\mathrm{df}_t+0.5}\Bigr)\cdot
\frac{\mathrm{tf}_{t,d}\,(k_1+1)}{\mathrm{tf}_{t,d}+k_1\bigl(1-b+b\,|d|/\mathrm{avgdl}\bigr)}.
$$
Tham số $k_1$ điều chỉnh mức bão hòa của tf, $b$ điều chỉnh mức chuẩn hóa theo độ dài đoạn.

### 2.3 Tỉa không gian tìm kiếm: champion list và chỉ mục phân tầng
**Champion list** chỉ giữ $r$ đoạn có điểm thành phần cao nhất cho mỗi term; tập ứng viên được lấy từ các danh sách này rồi tính lại điểm chính xác bằng postings đầy đủ. **Chỉ mục phân tầng** (tiered index) chia postings thành các tầng và chỉ xét tầng kế tiếp khi tầng trước không cung cấp đủ ứng viên [2]. Cả hai đều đánh đổi một phần recall lấy tốc độ.

### 2.4 Truy xuất dày, lai và xếp hạng lại
**Bi-encoder.** Một mô hình mã hóa riêng câu hỏi và đoạn văn thành vectơ; điểm là tích vô hướng của hai vectơ đã chuẩn hóa L2, tức cosine: $s(q,d)=\mathbf{e}_q^{\top}\mathbf{e}_d$. Nhóm dùng BGE-small [6] (vectơ 384 chiều) và tìm kiếm chính xác bằng chỉ mục phẳng của FAISS [7].

**Hợp nhất bằng RRF** [9]. Với các danh sách xếp hạng $i=1,\dots,m$, điểm của đoạn $d$ là
$$
\mathrm{RRF}(d)=\sum_{i=1}^{m}\frac{w_i}{k+\mathrm{rank}_i(d)},
$$
trong đó $\mathrm{rank}_i(d)$ là thứ hạng của $d$ trong danh sách $i$ và $w_i$ là trọng số. RRF chỉ dùng thứ hạng nên không cần chuẩn hóa điểm giữa BM25 và cosine, vốn có thang rất khác nhau.

**Cross-encoder.** Mô hình nhận cặp (câu hỏi, đoạn văn) trong cùng một chuỗi đầu vào và cho điểm liên quan [10]. Cross-encoder chính xác hơn bi-encoder nhưng tốn tính toán hơn nhiều, nên chỉ dùng để xếp hạng lại một số đoạn đứng đầu.

### 2.5 Truy xuất đa bước và thực thể cầu nối
Truy xuất đa bước dùng kết quả của bước trước để tạo truy vấn cho bước sau [13]. Trong bài toán này, thực thể cầu nối là một tên (tiêu đề đoạn trong kho) được nhắc trong đoạn hop 1 nhưng không có trong câu hỏi. Ví dụ, đoạn *Kiss and Tell* nhắc “Shirley Temple”, đồng thời là tiêu đề của đoạn hop 2. Truy vấn hop 2 sinh từ thực thể này chứa đúng từ khóa mà câu hỏi gốc còn thiếu.

### 2.6 Các độ đo đánh giá
Mỗi câu hỏi có đúng hai đoạn chuẩn (tập $R$, $|R|=2$). Với danh sách xếp hạng và $\mathrm{rel}_i\in\{0,1\}$ là đoạn ở hạng $i$ có phải đoạn chuẩn hay không:
- $\mathrm{R@}k=|R\cap \mathrm{top}_k|/|R|$ và $\mathrm{P@}k=|R\cap \mathrm{top}_k|/k$.
- $\mathrm{nDCG@}k=\mathrm{DCG@}k/\mathrm{IDCG@}k$ [12] với $\mathrm{DCG@}k=\sum_{i=1}^{k}\mathrm{rel}_i/\log_2(i+1)$.
- MAP là trung bình theo câu của $\frac{1}{|R|}\sum_{k}\mathrm{P@}k\cdot\mathrm{rel}_k$; MRR là trung bình của $1/\mathrm{rank}$ của đoạn chuẩn đầu tiên.
- **AllGold@**$\boldsymbol{k}=\mathbf{1}[\,R\subseteq \mathrm{top}_k\,]$. Một câu hỏi hai bước chỉ trả lời được khi có đủ cả hai đoạn, nên R@$k=0.5$ trông như “được một nửa” nhưng chưa đủ để trả lời. AllGold@$k$ đo đúng điều kiện cần này.
- **Độ phủ từng hop** (Hop1@$k$, Hop2@$k$): đoạn hop 1 hoặc hop 2 có trong top-$k$ hay không, chỉ tính các câu bridge xác định được hop 2.
- **EM và F1 của câu trả lời**, **SP-F1** (F1 trên tập câu dẫn chứng) và **Joint-F1**: tính đúng theo quy tắc của chương trình đánh giá chính thức của HotpotQA.

### 2.7 So sánh thống kê theo cặp
Hiệu hai cấu hình được tính trên từng câu hỏi (cùng một câu hỏi, hai cấu hình). Khoảng tin cậy 95% lấy bằng bootstrap theo câu hỏi (10 000 lần lấy mẫu), p-value bằng kiểm định hoán vị đổi dấu. Với 10 000 lần hoán vị, p-value nhỏ nhất báo cáo được là 0.0001, nên báo cáo ghi “p < 0.001”.

## 3. Dữ liệu và thiết lập thực nghiệm
### 3.1 Dữ liệu
HotpotQA bản *distractor*: 5000 câu train lấy mẫu ngẫu nhiên (seed 42) dùng để tinh chỉnh tham số, và toàn bộ 7405 câu dev dùng để báo cáo, gồm 5918 câu bridge và 1487 câu comparison. Ngữ cảnh của mọi câu hỏi được hợp thành một kho chung gồm 105 862 đoạn văn, nên hệ thống phải tìm trên toàn kho chứ không chỉ trong 10 đoạn đi kèm mỗi câu, và đoạn nhiễu của câu này là nhiễu thực sự đối với câu khác. Mỗi câu có đúng 2 đoạn chuẩn. Toàn bộ tập dev thuộc mức `hard`, nên không tách kết quả theo độ khó. Phiên bản dữ liệu được cố định và kiểm tra bằng mã băm MD5, bảo đảm mọi thành viên dựng ra cùng một kho và cùng mã đoạn.

Thứ tự hop không có sẵn trong dữ liệu; nhóm suy ra bằng heuristic dựa trên quan hệ nhắc tên giữa hai đoạn chuẩn. Cách này xác định được đoạn hop 2 cho 5631 trong 5918 câu bridge; 287 câu còn lại bị loại khỏi các số liệu theo từng hop (nhưng vẫn có trong mọi số liệu khác).

### 3.2 Tiền xử lý
Một hàm chuẩn hóa dùng chung cho cả chỉ mục và câu hỏi: chữ thường, tách từ theo `\w+`, bỏ 198 stopword của NLTK, rút gọn bằng Porter stemmer [5]. Câu hỏi ví dụ ở Mục 1.1 trở thành: `govern posit held woman portrai corliss archer film kiss tell`. Đoạn văn được mã hóa dưới dạng “tiêu đề + nội dung” ở cả chỉ mục thưa lẫn truy xuất dày.

### 3.3 Quy trình đánh giá
- **Khung đánh giá thống nhất.** Mọi cấu hình xuất tệp kết quả theo định dạng TREC (100 đoạn mỗi câu) và được tính điểm bằng cùng một mã, trên cùng tập câu hỏi.
- **Tránh rò rỉ dữ liệu.** Tham số được tinh chỉnh trên 1000 đến 5000 câu train; tập dev chỉ dùng để báo cáo.
- **Ba khía cạnh đánh giá:** theo phương pháp truy xuất; theo loại câu hỏi (bridge, comparison) và theo từng hop; theo hiệu năng (dung lượng chỉ mục, thời gian dựng, độ trễ).
- **Điều kiện đo độ trễ.** Các bảng ở Mục 5.1 đến 5.3 đo từng câu một trên toàn bộ 7405 câu dev, sau 20 câu khởi động, trên cùng một máy (Mục 3.4). Một số phép đo thành phần thực hiện trên máy khác được ghi chú tại chỗ và chỉ so sánh trong cùng bảng.

### 3.4 Môi trường
Máy đo chính: CPU Intel 24 luồng, GPU RTX 5070 Ti 16 GB, Windows 11, Python 3.11 quản lý bằng `uv`. Chỉ mục ngược, tính điểm thưa (Python thuần) và FAISS chạy trên CPU; mã hóa câu hỏi, cross-encoder và mô hình đọc chạy trên GPU. Vì vậy độ trễ của các thành phần GPU và CPU không so sánh trực tiếp được.

## 4. Hệ thống
### 4.1 Kiến trúc tổng thể
Hình 2 mô tả luồng xử lý. Bước hop 1 truy xuất bằng câu hỏi gốc. Từ đoạn đứng đầu của hop 1, hệ thống trích các thực thể cầu nối và chạy bước hop 2 cho từng thực thể. Danh sách của hop 1 và các danh sách hop 2 được hợp nhất bằng RRF; cross-encoder (tùy chọn) xếp hạng lại 100 đoạn đầu; cuối cùng mô hình đọc nhận 5 đoạn đầu để sinh câu trả lời. Trọng tâm của dự án là tầng truy xuất; mô hình đọc được dùng để kiểm chứng rằng truy xuất tốt hơn dẫn đến câu trả lời tốt hơn.

```
Câu hỏi q → Hop 1: truy xuất bằng q (BM25, dense hoặc lai) → Trích thực thể cầu nối → Hop 2: mỗi thực thể là một truy vấn
          → Hợp nhất bằng RRF → Cross-encoder xếp hạng lại 100 đoạn → Mô hình đọc FLAN-T5 (5 đoạn đầu) → Câu trả lời
```

*Hình 2. Luồng xử lý của hệ thống truy xuất đa bước*

Mọi cấu hình đi qua cùng một giao diện truy xuất và xuất cùng định dạng, nên so sánh trực tiếp được với nhau. Bảng 19 ở cuối báo cáo nêu người phụ trách từng thành phần.

### 4.2 Chỉ mục ngược và nén
Chỉ mục ngược có vị trí từ gồm 105 862 đoạn, 192 823 term và 4.5 triệu posting. Bảng 1 so sánh bốn cách chuẩn hóa văn bản (BM25 mặc định, k1 = 1.2, b = 0.75, đánh giá trên dev).

**Bảng 1.** Ảnh hưởng của stemming và bỏ stopword

| Stemming | Bỏ stopword | Số term | Số posting | Dung lượng nén | Posting tính điểm / câu | R@100 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| không | không | 226 121 | 6 257 481 | 25.09 MB | 321 702 | 0.9007 | 0.7090 |
| không | có | 225 972 | 4 651 672 | 17.63 MB | 23 727 | 0.9068 | 0.7095 |
| có | không | 192 893 | 6 065 437 | 24.32 MB | 333 599 | 0.9027 | 0.7227 |
| **có** | **có** | **192 823** | **4 525 820** | **17.00 MB** | 30 585 | **0.9076** | **0.7228** |

Loại bỏ stopword giảm đáng kể khối lượng tính toán mà không làm giảm chất lượng: từ điển chỉ bớt 70 term nhưng dung lượng postings giảm 30% và số posting phải tính điểm mỗi câu giảm khoảng **11 lần**, vì những từ như *the*, *of*, *and* xuất hiện trong hơn 80% số đoạn nên idf chỉ từ 0.05 đến 0.19 (idf của `corliss` là 9.0). Stemming tăng nDCG@10 thêm 1.3 điểm (0.7095 → 0.7228) nhưng làm số posting phải tính điểm tăng 29%.

Postings được nén bằng delta kết hợp VByte (Mục 2.1). Delta chỉ áp dụng cho $\mathrm{doc\_id}$: dãy $\mathrm{tf}$ không tăng dần nên không có gap, còn vị trí từ không cần nén thêm vì đoạn văn ngắn (trung bình 57.6 token) và 98% giá trị vị trí đã vừa một byte. Skip pointer theo khối 64 posting làm tăng dung lượng 4.8%, giảm 19% thời gian giao hai term và nhanh hơn 7.6 lần khi một term phổ biến gấp từ 100 lần term còn lại.

**Bảng 2.** Chỉ mục không nén và chỉ mục nén delta + VByte (đo trên CPU AMD Ryzen 7 8845HS, một luồng)

| Chỉ tiêu | Không nén | Delta + VByte | Thay đổi |
|---|---|---|---|
| Postings (doc_id, tf, vị trí) | 60.6 MB | 17.0 MB | giảm 3.6 lần |
| Tệp chỉ mục | 74.0 MB | 22.9 MB | giảm 3.2 lần |
| RAM sau khi nạp | 156.8 MB | 75.7 MB | giảm 2.1 lần |
| Đọc lại toàn bộ postings | 0.36 s | 0.80 s | chậm hơn 2.2 lần |
| BM25 đã tinh chỉnh, thời gian trung bình mỗi câu | 21.0 ms | 22.9 ms | chậm hơn 9% |
| BM25 đã tinh chỉnh, R@100 / nDCG@10 | 0.9099 / 0.7214 | 0.9099 / 0.7214 | không đổi |

Phép nén không làm mất thông tin: trên 7405 câu dev, tệp kết quả của TF-IDF, BM25 và champion list trùng nhau đến từng byte giữa hai chỉ mục. Mức giảm ở tệp và RAM bao gồm cả lợi ích do đổi kiểu dữ liệu trong Python; riêng phần nén giảm tệp 2.9 lần và RAM 1.6 lần. Phép nén chỉ áp dụng cho postings, chưa áp dụng cho từ điển.

### 4.3 Truy xuất thưa
**Tinh chỉnh tham số BM25.** Nhóm tìm kiếm trên lưới 96 cặp (k1, b) với 5000 câu train, mục tiêu là R@100. Cặp tốt nhất là $k_1=0.9$, $b=1.0$ (R@100 train 0.9099, so với 0.9070 của mặc định 1.2 / 0.75). Trên dev, R@100 tăng 0.9076 → 0.9099, còn nDCG@10 giảm nhẹ 0.7229 → 0.7214 do mục tiêu tối ưu là recall. Hình 3 cho thấy bề mặt khá phẳng quanh đỉnh: $b$ lớn luôn có lợi cho recall, còn $k_1$ lớn làm giảm recall; do 80% posting có tf = 1 nên để tf bão hòa sớm là hợp lý.

![](hinh/bm25_k1_b.png)

*Hình 3. Recall@100 của BM25 theo $k_1$ và $b$ (train, 5000 câu)*

**So sánh các sơ đồ trọng số** (dev, Bảng 3). Idf là thành phần quan trọng nhất: bỏ idf (`lnc.lnc`) làm R@100 tụt 6.8 điểm. Sơ đồ `Lnc.ltc` cho kết quả trùng hệt `lnc.ltc`, đúng lý thuyết, vì hệ số theo độ dài trung bình tf là hằng số của mỗi đoạn và bị triệt tiêu khi chuẩn hóa cosine. BM25 hơn sơ đồ tf-idf tốt nhất 4.0 điểm nDCG@10 và 5.8 điểm MRR.

**Bảng 3.** Các mô hình trọng số thưa (dev, 7405 câu)

| Cấu hình | R@10 | R@100 | MAP | nDCG@10 | MRR |
|---|---|---|---|---|---|
| `lnc.ltc` | 0.7689 | 0.9086 | 0.5893 | 0.6825 | 0.8041 |
| `anc.atc` | 0.7666 | 0.9085 | 0.5847 | 0.6785 | 0.7992 |
| `ltc.ltc` | 0.7443 | 0.8968 | 0.5658 | 0.6598 | 0.7872 |
| `bnc.btc` | 0.7265 | 0.8934 | 0.5400 | 0.6338 | 0.7535 |
| `nnc.ntc` | 0.6934 | 0.8678 | 0.5298 | 0.6190 | 0.7506 |
| `lnc.lnc` (không idf) | 0.6492 | 0.8410 | 0.4860 | 0.5729 | 0.6988 |
| BM25 mặc định (1.2 / 0.75) | 0.7833 | 0.9076 | **0.6360** | **0.7229** | **0.8617** |
| **BM25 tinh chỉnh (0.9 / 1.0)** | **0.7858** | **0.9099** | 0.6339 | 0.7214 | 0.8568 |

**Champion list và chỉ mục phân tầng.** Champion list sắp postings theo *impact* của BM25 thay vì tf thô (vì 80% posting có tf = 1), sau đó tính lại điểm chính xác cho ứng viên bằng postings đầy đủ thông qua skip pointer. Bảng 4 cho thấy $r=500$ phải tính điểm ít posting hơn 9 lần và chỉ giảm 0.5 điểm R@100. Khi $r$ nhỏ, tổn thất tập trung ở câu hỏi bridge (với $r=200$, R@100 của câu bridge giảm 3.1 điểm, câu comparison chỉ giảm 0.6 điểm), do các đoạn hop 2 mang term hiếm bị loại khỏi danh sách.

**Bảng 4.** Champion list theo $r$ (dev; “trùng” là tỉ lệ trùng top-100 với BM25 duyệt vét cạn)

| Cấu hình | R@100 | nDCG@10 | Trùng@100 | Posting tính điểm / câu |
|---|---|---|---|---|
| Vét cạn (`bm25_tuned`) | 0.9099 | 0.7214 | 1.00 | 30 585 |
| $r=50$, tính lại điểm | 0.7851 | 0.6784 | 0.42 | 402 |
| $r=200$, tính lại điểm | 0.8840 | 0.7157 | 0.75 | 1 480 |
| **$r=500$, tính lại điểm** (`bm25_champion`) | **0.9047** | **0.7207** | 0.92 | 3 390 |
| $r=1000$, tính lại điểm | 0.9097 | 0.7215 | 0.98 | 6 108 |
| $r=500$, chỉ dùng điểm trong danh sách | 0.8520 | 0.6463 | 0.53 | 3 390 |

Chỉ mục phân tầng kém hơn champion list ở mọi điểm vận hành. Với quy tắc dừng của giáo trình (chỉ xét tầng sau khi tầng trước cung cấp ít hơn $k$ ứng viên), tầng 1 luôn đủ 100 ứng viên nhờ các term phổ biến nên tầng 2 không bao giờ được xét, và R@100 chỉ đạt 0.54 đến 0.85. Nâng ngưỡng lên 5000 ứng viên đưa R@100 lên 0.85 đến 0.87 nhưng độ trễ khi đó chỉ xấp xỉ duyệt vét cạn. Nguyên nhân là cách chia tầng theo tỉ lệ cắt cả postings của term hiếm, vốn là những term giàu thông tin, trong khi champion list giữ nguyên mọi term có df $\le r$.

**Skip pointer.** Trên 2000 cặp term thực tế, bước nhảy cố định 8 cho số phép so sánh thấp nhất (Bảng 5), tốt hơn bước $\sqrt{P}$. Kết quả trả về trùng hoàn toàn với khi không dùng skip pointer.

**Bảng 5.** Số phép so sánh tương đối so với không dùng skip pointer

| Bước nhảy | Giao 2 term | Tra ứng viên |
|---|---|---|
| Không dùng skip | 100% | 100% |
| $\sqrt{P}$ | 84.4% | 100.8% |
| 4 | 70.8% | 80.8% |
| **8** | **67.7%** | **76.8%** |
| 16 | 71.0% | 83.7% |
| 64 | 81.2% | 98.6% |

Giảm số phép so sánh không đồng nghĩa với giảm thời gian: trong Python, chi phí kiểm tra bước nhảy lớn hơn phần tiết kiệm được (Mục 5.3).

### 4.4 Truy xuất dày, lai và xếp hạng lại
- **Truy xuất dày.** Bi-encoder `BAAI/bge-small-en-v1.5` với tiền tố truy vấn của BGE; đoạn văn được mã hóa dưới dạng “tiêu đề. nội dung” và tìm bằng chỉ mục phẳng của FAISS (tìm kiếm chính xác). Đối chứng là bi-encoder `all-MiniLM-L6-v2`.
- **Truy xuất lai.** RRF của BM25 và dense với $k=20$, trọng số 1 : 1.5 (BM25 : dense), lấy 200 ứng viên từ mỗi thành phần. Đối chứng là tổ hợp tuyến tính sau chuẩn hóa z-score ($\alpha=0.4$ cho BM25).
- **Xếp hạng lại.** Cross-encoder `BAAI/bge-reranker-base` tính lại điểm cho 100 đoạn đầu của danh sách lai (độ dài tối đa 256 token); phần còn lại giữ nguyên thứ tự. Đối chứng là `ms-marco-MiniLM-L-6-v2`.

Hai thành phần của truy xuất lai bổ sung cho nhau: top-100 của chúng chỉ trùng 19%, và ở top-100 mỗi bên tìm được khoảng 4% số đoạn chuẩn mà bên kia bỏ sót. Bảng 6 so sánh các phương án trên dev.

**Bảng 6.** So sánh các phương án truy xuất dày, lai và xếp hạng lại (dev)

| Phương án | R@100 | nDCG@10 | AllGold@10 | Bỏ sót hop 2 ở top-100 |
|---|---|---|---|---|
| Dense, MiniLM-L6 | 0.8132 | 0.6433 | 0.4244 | 36.67% |
| Dense, BGE-small | 0.9122 | 0.7763 | 0.6419 | 18.24% |
| Lai, tổ hợp tuyến tính (z-score) | 0.9406 | 0.8238 | 0.7268 | 13.12% |
| **Lai, RRF** | **0.9425** | 0.8049 | 0.7159 | **12.77%** |
| BM25 + rerank BGE (top-100) | 0.9099 | 0.8745 | 0.7810 | 19.22% |
| Lai + rerank MiniLM (top-50, hợp nhất RRF) | 0.9425 | 0.8306 | 0.7550 | 12.77% |
| **Lai + rerank BGE (top-100)** | **0.9425** | **0.8823** | **0.8112** | **12.77%** |

**Lựa chọn tham số** được thực hiện trên train. Với phép hợp nhất, mục tiêu là R@100 vì truy xuất lai đóng vai trò sinh ứng viên cho các bước sau; RRF đạt R@100 cao nhất (0.9438), dù tổ hợp tuyến tính có nDCG@10 cao hơn (0.835 so với 0.817). Với bước xếp hạng lại, mục tiêu là nDCG@10 trên 1000 câu train: không rerank đạt 0.824; cross-encoder MiniLM dùng riêng làm giảm còn 0.813 (hợp nhất với thứ hạng gốc đạt 0.833); `bge-reranker-base` đạt 0.896, 0.911 và 0.918 khi xếp hạng lại 20, 50 và 100 đoạn đầu.

**Tìm kiếm xấp xỉ (ANN).** Nhóm so sánh chỉ mục phẳng với HNSW [8] ($M=32$) và IVF (1024 cụm). Ở cùng mức chính xác, HNSW luôn nhanh hơn IVF; với `efSearch` = 256, HNSW nhanh hơn chỉ mục phẳng khoảng 9 lần và chỉ giảm 0.5 điểm R@100 (Bảng 7). Do kho chỉ có khoảng 106 nghìn đoạn, chi phí tìm kiếm chính xác chưa phải điểm nghẽn, nên các cấu hình chính dùng chỉ mục phẳng.

**Bảng 7.** Chỉ mục phẳng và chỉ mục xấp xỉ với BGE-small (dev; thời gian tìm không gồm bước mã hóa truy vấn, chỉ so sánh trong bảng)

| Chỉ mục | R@100 | nDCG@10 | Trùng@100 | Tìm (ms/câu) |
|---|---|---|---|---|
| Phẳng (chính xác) | 0.9122 | 0.7763 | 1.00 | 13.7 |
| HNSW, `efSearch` = 64 | 0.8804 | 0.7496 | 0.88 | 0.54 |
| HNSW, `efSearch` = 256 | 0.9070 | 0.7725 | 0.98 | 1.50 |
| IVF, `nprobe` = 32 | 0.8199 | 0.7063 | 0.83 | 0.65 |
| IVF, `nprobe` = 128 | 0.8889 | 0.7600 | 0.96 | 2.09 |

### 4.5 Truy xuất đa bước
**Thuật toán.** Với câu hỏi $q$:
1. Hop 1: dùng bộ truy xuất nền (BM25 hoặc lai) lấy 100 đoạn bằng truy vấn $q$.
2. Từ `beam` đoạn đầu của hop 1, trích thực thể cầu nối. Bộ liên kết thực thể dùng tiêu đề của mọi đoạn trong kho (bỏ phần trong ngoặc, ví dụ “(1945 film)”) làm từ điển, khớp cụm từ dài nhất bắt đầu bằng chữ hoa hoặc chữ số, loại các tên đã có trong câu hỏi và tiêu đề của chính đoạn đó, rồi lấy tối đa `max_entities` tên theo thứ tự xuất hiện. Cách làm này không cần mô hình NER.
3. Hop 2: mỗi thực thể tạo một truy vấn, chạy bằng chính bộ truy xuất nền.
4. Hợp nhất danh sách hop 1 và các danh sách hop 2 bằng RRF; hop 1 có trọng số 1, tổng trọng số của các truy vấn hop 2 bằng `hop_weight`.
5. Tùy chọn: cross-encoder xếp hạng lại 100 đoạn đầu của danh sách đã hợp nhất.

**Điều kiện dừng:** đạt số hop tối đa; không sinh được truy vấn mới; các đoạn đầu của hop mới đều đã xuất hiện; hoặc (tùy chọn `stop_titles`) tiêu đề của các đoạn đầu hop 1 đều có trong câu hỏi, tức câu hỏi đã nêu tên mọi thực thể, thường là câu comparison. Điều kiện cuối không sử dụng nhãn loại câu hỏi của dữ liệu.

**Ba chiến lược sinh truy vấn hop 2:**
- `entity_only`: chỉ tên thực thể.
- `entity`: câu hỏi kèm tên thực thể.
- `expand`: câu hỏi kèm tiêu đề và câu đầu của đoạn hop 1 (phản hồi giả liên quan).

Phương án sinh truy vấn bằng LLM chưa được thực hiện. Với mỗi câu hỏi, hệ thống lưu *vết truy xuất* (hop trace) gồm truy vấn, thực thể cầu nối và các đoạn thu được ở từng hop, phục vụ phân tích lỗi và minh họa.

**Tinh chỉnh tham số.** Nhóm tìm kiếm trên 168 tổ hợp với 1000 câu train và nền lai: `beam` $\in\{1,2,3,5\}$, `max_entities` $\in\{1,3,5\}$, `hop_weight` $\in\{0.25,0.5,1.0\}$ và `stop_titles` $\in\{0,2\}$ (`expand` không trích thực thể nên không phụ thuộc `max_entities`). Mục tiêu là AllGold@10, nếu bằng nhau thì xét R@100. Bảng 8 cho kết quả. Tăng `beam` làm giảm giá trị mục tiêu ở cả ba chiến lược (với `entity_only`: 0.809 khi `beam` = 1; 0.790, 0.783 và 0.773 khi `beam` = 2, 3, 5). Giá trị `stop_titles` = 2 không được chọn: trung bình trên 84 cặp cấu hình, nó tăng nDCG@10 của câu comparison 1.3 điểm nhưng giảm nhẹ R@100 và không cải thiện mục tiêu.

**Bảng 8.** Tham số tốt nhất của mỗi chiến lược trên train (nền lai)

| Chiến lược | beam | max_entities | hop_weight | stop_titles | AllGold@10 | R@100 |
|---|---|---|---|---|---|---|
| `expand` | 1 | – | 0.5 | 2 | 0.772 | 0.9725 |
| `entity` | 1 | 3 | 1.0 | 0 | 0.789 | 0.9780 |
| `entity_only` | 1 | 5 | 1.0 | 0 | **0.809** | 0.9790 |

Cấu hình được chọn là `hybrid_2hop` (`entity_only` trên nền lai). Cấu hình `hybrid_2hop_rerank` bổ sung cross-encoder xếp hạng lại 100 đoạn đầu sau khi hợp nhất các hop.

### 4.6 Mô hình đọc sinh câu trả lời
Mô hình đọc (reader) nhận câu hỏi cùng $n$ đoạn đứng đầu và sinh câu trả lời ngắn. Nhóm dùng `flan-t5-large` [11] (mô hình mở, chạy cục bộ, giải mã tham lam nên tất định), không huấn luyện thêm. Prompt đặt các đoạn văn trước và câu hỏi ở cuối, theo đúng mẫu huấn luyện của FLAN. Cách đặt prompt ảnh hưởng rất lớn: khi đặt câu hỏi trước và yêu cầu “trả lời bằng cụm từ ngắn hoặc yes/no”, FLAN-T5 trả lời yes/no cho 998 trong 1000 câu (EM chỉ 3 đến 5%); đặt câu hỏi ở cuối nâng EM lên khoảng 0.59.

Kích thước mô hình và số đoạn $n$ được chọn trên 1000 câu train (Bảng 9). Cấu hình `flan-t5-large` với $n=5$ được chọn: $n=10$ chỉ tăng 0.4 điểm F1 nhưng chậm hơn khoảng 18 lần do đầu vào dài vượt quá bộ nhớ GPU.

**Bảng 9.** Chọn mô hình đọc và số đoạn đầu vào (1000 câu train, đoạn lấy từ lai + rerank)

| Mô hình | $n$ | EM | F1 | Đủ 2 đoạn chuẩn | ms/câu |
|---|---|---|---|---|---|
| `flan-t5-base` | 5 | 0.622 | 0.687 | 82.7% | 16 |
| `flan-t5-large` | 2 | 0.637 | 0.710 | 68.8% | 20 |
| `flan-t5-large` | 3 | 0.657 | 0.726 | 77.6% | 24 |
| **`flan-t5-large`** | **5** | **0.670** | **0.738** | **82.7%** | **35** |
| `flan-t5-large` | 10 | 0.673 | 0.742 | 87.9% | 642 |

Để kết luận không phụ thuộc vào một mô hình đọc duy nhất, nhóm đối chiếu thêm với Claude Haiku (prompt cố định, tính điểm trên mẫu 200 câu dev chọn ngẫu nhiên với seed 42).

### 4.7 Chọn câu dẫn chứng
Đơn vị truy xuất là đoạn văn, trong khi HotpotQA gán nhãn dẫn chứng (supporting facts) ở mức câu. Hệ thống dùng một bộ chọn không cần huấn luyện: xét 2 đoạn đứng đầu; ở mỗi đoạn lấy câu mở đầu và thêm 1 câu có tổng idf của các term trùng với câu hỏi lớn nhất. Ba tham số này được tinh chỉnh trên 1000 câu train. Chất lượng được đo bằng SP-F1 và Joint-F1.

### 4.8 Tổ chức phần mềm và giao diện demo
Mọi bộ truy xuất cài đặt chung một giao diện và được khởi tạo theo tên cấu hình; tham số đặt trong các tệp YAML, không viết cứng trong mã. Nhờ đó các thành phần thay thế được cho nhau (ví dụ truy xuất đa bước dùng BM25 hoặc truy xuất lai làm nền) và được đánh giá bằng cùng một quy trình. Mã nguồn có bộ kiểm thử tự động gồm 195 ca kiểm thử đạt.

Giao diện web minh họa cho phép nhập câu hỏi hoặc chọn câu mẫu, chọn cấu hình và xem: vết truy xuất theo từng hop (truy vấn, thực thể cầu nối, các đoạn thu được), danh sách đoạn xếp hạng có tô sáng term khớp, câu dẫn chứng được chọn, đánh dấu đoạn chuẩn khi câu hỏi thuộc tập dev, và câu trả lời nếu có cấu hình điểm cuối LLM.

## 5. Kết quả và phân tích
### 5.1 So sánh theo phương pháp truy xuất

**Bảng 10.** Kết quả theo phương pháp truy xuất (dev, 7405 câu; độ trễ là trung vị mỗi câu)

| Cấu hình | P@5 | R@10 | R@100 | MAP | nDCG@10 | MRR | AllGold@10 | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF `lnc.ltc` | 0.267 | 0.769 | 0.909 | 0.589 | 0.682 | 0.804 | 0.567 | 11.8 | 35.5 |
| BM25 (k1=0.9, b=1.0) | 0.278 | 0.786 | 0.910 | 0.634 | 0.721 | 0.857 | 0.594 | 12.2 | 37.7 |
| Dense BGE-small | 0.303 | 0.807 | 0.912 | 0.710 | 0.776 | 0.902 | 0.642 | 11.4 | 13.3 |
| Lai BM25 + dense (RRF) | 0.318 | 0.853 | 0.943 | 0.734 | 0.805 | 0.916 | 0.716 | 26.3 | 48.5 |
| Lai + rerank, 1 hop | 0.348 | 0.903 | 0.943 | 0.837 | 0.882 | 0.964 | 0.811 | 231.3 | 257.8 |
| Lai, 2 hop | 0.328 | 0.880 | **0.973** | 0.731 | 0.803 | 0.879 | 0.771 | 47.4 | 77.0 |
| Lai, 2 hop + rerank | **0.352** | **0.919** | **0.973** | **0.848** | **0.892** | **0.965** | **0.843** | 247.6 | 279.7 |

Các bước TF-IDF → BM25 → dense → lai → lai + rerank đều cải thiện nDCG@10 có ý nghĩa thống kê (p < 0.001). Bước bổ sung hop 2 là ngoại lệ vì mục đích của nó là tăng độ phủ. Chi tiết từng cặp:
- **BM25 so với TF-IDF**: nDCG@10 tăng 3.9 điểm nhưng R@100 không khác biệt đáng kể (p = 0.24). BM25 xếp hạng tốt hơn chứ không tìm được nhiều đoạn chuẩn hơn.
- **Dense so với BM25**: nDCG@10 tăng 5.5 điểm, R@100 cũng không khác biệt đáng kể (p = 0.36).
- **Lai so với dense**: R@100 tăng 3.0 điểm. Đây là bước đầu tiên mở rộng được tập ứng viên, vì hai bộ truy xuất bỏ sót những đoạn khác nhau.
- **Rerank so với lai**: nDCG@10 tăng 7.8 điểm và AllGold@10 tăng 9.5 điểm; R@100 không đổi vì rerank chỉ sắp xếp lại ứng viên.
- **2 hop so với lai đơn bước**: R@100 tăng 3.1 điểm và AllGold@10 tăng 5.5 điểm, nhưng nDCG@10 không đổi (p = 0.22) và MRR giảm từ 0.916 xuống 0.879, do các đoạn từ truy vấn hop 2 chiếm vị trí đầu danh sách.
- **Rerank trên kết quả 2 hop**: nDCG@10 tăng 8.9 điểm, AllGold@10 tăng 7.2 điểm.
- **Cấu hình tốt nhất so với lai + rerank đơn bước**: nDCG@10 tăng 0.9 điểm, R@100 tăng 3.1 điểm, AllGold@10 tăng 3.1 điểm, cả ba với p < 0.001; độ trễ chỉ tăng 16 ms (231 → 248 ms).

### 5.2 So sánh theo loại câu hỏi và theo hop

**Bảng 11.** Kết quả theo loại câu hỏi và theo hop (dev; Hop1/Hop2 chỉ tính câu bridge xác định được hop 2)

| Cấu hình | Bridge nDCG@10 | Bridge AllGold@10 | Hop 1 @10 | Hop 2 @10 | Comp. nDCG@10 | Comp. AllGold@10 |
|---|---|---|---|---|---|---|
| TF-IDF `lnc.ltc` | 0.675 | 0.520 | 0.887 | 0.591 | 0.711 | 0.754 |
| BM25 (k1=0.9, b=1.0) | 0.712 | 0.540 | 0.895 | 0.609 | 0.758 | 0.810 |
| Dense BGE-small | 0.727 | 0.555 | 0.895 | 0.617 | 0.972 | 0.989 |
| Lai BM25 + dense (RRF) | 0.771 | 0.647 | 0.934 | 0.692 | 0.941 | 0.990 |
| Lai + rerank, 1 hop | 0.855 | 0.764 | 0.955 | 0.795 | 0.994 | 0.997 |
| Lai, 2 hop | 0.785 | 0.722 | 0.926 | 0.778 | 0.874 | 0.966 |
| Lai, 2 hop + rerank | **0.866** | **0.804** | 0.955 | **0.837** | 0.993 | 0.997 |

![](hinh/loai_cau.png)

*Hình 4. Tỉ lệ câu có đủ hai đoạn chuẩn trong top-10, theo loại câu hỏi*

- **Câu hỏi comparison gần như bão hòa.** Các cấu hình đơn bước dùng dense trở lên đạt AllGold@10 khoảng 99%, vì tên cả hai thực thể đã có trong câu hỏi.
- **Câu hỏi bridge còn dư địa lớn.** Cấu hình đơn bước tốt nhất đạt AllGold@10 = 0.764: đoạn hop 1 nằm trong top-10 ở 95.5% số câu, đoạn hop 2 chỉ đạt 79.5%.
- **Hạn chế của truy xuất lai trên câu comparison.** nDCG@10 giảm từ 0.972 (dense) xuống 0.941 (p < 0.001), nhiều khả năng do thứ hạng kém hơn từ BM25. Bước rerank khắc phục được (0.994).

**Dư địa cho truy xuất đa bước.** Với cấu hình đơn bước tốt nhất, 20.5% câu bridge không có đoạn hop 2 trong top-10. Trong số đó, **82%** đã có đoạn hop 1 trong top-10 và đoạn này nhắc đúng tên đoạn còn thiếu: thông tin cần cho bước trích thực thể phần lớn đã sẵn có, việc còn lại là chọn đúng thực thể trong số nhiều tên riêng của đoạn. Con số này là cận trên, vì thứ tự hop vốn được suy ra chủ yếu từ chính quan hệ nhắc tên đó (4594 trong 5631 câu).

**Kiểm chứng giả thuyết “đa bước cải thiện rõ ở câu bridge, hầu như không tác dụng ở câu comparison”**
- **Đúng với câu bridge.** So với lai + rerank đơn bước, cấu hình 2 hop + rerank tăng AllGold@10 từ 0.764 lên 0.804 (+3.9 điểm, KTC 95% [+3.4, +4.5]). Tỉ lệ câu có đoạn hop 2 trong top-100 tăng từ 87.2% lên 95.5%.
- **Đúng với câu comparison.** AllGold@10 không đổi (0.997 so với 0.997, p = 1.0).
- **Không có rerank, truy xuất đa bước gây bất lợi cho câu comparison.** nDCG@10 giảm từ 0.941 xuống 0.874 (p < 0.001), vì cả hai đoạn chuẩn thường đã có từ hop 1, còn các đoạn hop 2 chỉ xen vào giữa. Bước rerank loại bỏ được tổn thất này (0.993).
- **Vấn đề còn lại chủ yếu là xếp hạng.** Sau đa bước và rerank, 16.3% câu bridge vẫn không có đoạn hop 2 trong top-10, nhưng phần lớn trong số đó (khoảng 72%) đã có đoạn này trong top-100; chỉ 4.5% tổng số câu bridge là không tìm được.

### 5.3 Hiệu năng và chi phí chỉ mục

**Bảng 12.** Chỉ mục thưa: dung lượng, thời gian dựng, độ trễ và chất lượng (dev)

| Cấu hình chỉ mục | Postings (MB) | Dựng (s) | p50 (ms) | p95 (ms) | R@100 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (k1=0.9, b=1.0) | 34.5 | 7.9 | 12.2 | 37.7 | 0.910 | 0.721 |
| Nén delta + VByte | 10.3 | 7.3 | 16.1 | 49.3 | 0.910 | 0.721 |
| Champion list $r=100$ | 44.7 | 10.7 | 2.5 | 6.2 | 0.846 | 0.704 |
| Champion $r=500$, không skip | 52.7 | 10.3 | 5.5 | 15.9 | 0.905 | 0.721 |
| Champion $r=500$, skip $\sqrt{P}$ | 52.7 | 10.9 | 5.8 | 16.1 | 0.905 | 0.721 |
| Champion $r=500$, skip 8 | 52.7 | 12.0 | 5.8 | 16.8 | 0.905 | 0.721 |
| Chỉ mục phân tầng | 69.1 | 11.6 | 5.0 | 16.6 | 0.686 | 0.610 |

Cột postings tính doc_id và tf cùng phần cấu trúc dựng thêm (champion list, các tầng); không gồm vị trí từ và phần bộ nhớ phụ trội của Python.

![](hinh/hieu_qua_do_tre.png)

*Hình 5. Đánh đổi giữa nDCG@10 và độ trễ trung vị (thang log). Đường nối là các cấu hình không bị cấu hình nào vừa nhanh hơn vừa tốt hơn*

- **Nén delta + VByte**: postings doc_id + tf giảm từ 34.5 xuống 10.3 MB (3.4 lần), kết quả truy xuất không đổi. Đổi lại, độ trễ trung vị tăng 32% (12.2 → 16.1 ms) do phải giải mã VByte bằng Python mỗi lần đọc postings. Phép đo ở Bảng 2 (máy khác, thời gian trung bình) cho mức chậm hơn thấp hơn (9%).
- **Champion list $r=500$ là điểm vận hành hợp lý nhất của nhóm truy xuất thưa**: nhanh hơn 2.2 lần so với duyệt vét cạn (5.5 so với 12.2 ms), nDCG@10 gần như không đổi (0.721), R@100 giảm 0.5 điểm. Đổi lại, postings tăng từ 34.5 lên 52.7 MB.
- **$r=100$** nhanh hơn 4.9 lần nhưng R@100 giảm 6.4 điểm, tập trung ở câu bridge (giảm 7.6 điểm).
- **Skip pointer không rút ngắn thời gian trong cài đặt này.** Kết quả không đổi, còn độ trễ cao hơn khoảng 5% (5.5 → 5.8 ms). Skip pointer giảm 23 đến 32% số phép so sánh với bước 8, nhưng trong Python chi phí kiểm tra bước nhảy lớn hơn phần tiết kiệm; lợi ích về thời gian đòi hỏi cài đặt ở mức thấp hơn hoặc postings lưu trên đĩa.
- **Chỉ mục phân tầng bị trội hoàn toàn** (Pareto-dominated): chậm hơn champion list $r=100$ (5.0 so với 2.5 ms) mà nDCG@10 chỉ đạt 0.610.
- **Rerank là bước tốn thời gian nhất**: 231 ms mỗi câu, gấp 8.8 lần cấu hình lai (26.3 ms). Bước hop 2 rẻ hơn nhiều: thêm 21 ms khi không rerank (26.3 → 47.4 ms) và 16 ms khi có rerank.

### 5.4 Đa bước trên hai nền truy xuất
Bảng 13 và 14 so sánh ba chiến lược trên nền BM25 và nền lai (dev). Trên nền BM25, tham số được tinh chỉnh riêng cho BM25 (`expand`: beam 5, trọng số 0.25; `entity`: beam 1, 1 thực thể, trọng số 1; `entity_only`: beam 1, 3 thực thể, trọng số 1).

**Bảng 13.** Đa bước trên nền BM25 (dev)

| Cấu hình | R@10 | R@100 | MAP | nDCG@10 | MRR | AllGold@10 | Bỏ sót hop 2 ở top-100 |
|---|---|---|---|---|---|---|---|
| `bm25_tuned` | 0.7858 | 0.9099 | 0.6339 | 0.7214 | 0.8568 | 0.5941 | 19.22% |
| `multihop_expand` | 0.7790 | 0.9099 | 0.6212 | 0.7095 | 0.8415 | 0.5806 | 19.22% |
| `multihop_entity` | 0.7988 | 0.9319 | 0.6414 | 0.7279 | 0.8556 | 0.6196 | 13.67% |
| `multihop_entity_only` | 0.8049 | 0.9419 | 0.6362 | 0.7202 | 0.8240 | 0.6384 | 10.34% |

**Bảng 14.** Đa bước trên nền lai (dev)

| Cấu hình | R@10 | R@100 | MAP | nDCG@10 | MRR | Comp. nDCG@10 | AllGold@10 | Bỏ sót hop 2 ở top-100 |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rrf` | 0.8527 | 0.9425 | 0.7340 | 0.8049 | 0.9161 | 0.9411 | 0.7159 | 12.77% |
| `multihop_expand` | 0.8598 | 0.9631 | 0.7337 | 0.8055 | 0.9144 | 0.9360 | 0.7298 | 8.17% |
| `multihop_entity` | 0.8703 | 0.9735 | 0.7472 | 0.8161 | 0.9168 | 0.9387 | 0.7495 | 4.90% |
| `multihop_entity_only` | 0.8800 | 0.9732 | 0.7307 | 0.8030 | 0.8789 | 0.8740 | 0.7710 | 4.55% |

- **Truy xuất đa bước hiệu quả trên cả hai nền.** Trên nền BM25, `entity_only` giảm tỉ lệ bỏ sót đoạn hop 2 ở top-100 từ 19.22% xuống 10.34% và tăng AllGold@10 4.4 điểm. Trên nền lai, tỉ lệ bỏ sót giảm từ 12.77% xuống 4.55% và AllGold@10 tăng 5.5 điểm. `expand` chỉ tăng được R@100 trên nền lai (0.9425 → 0.9631); trên nền BM25 nó không tăng R@100 (0.9099) và kém BM25 ở mọi độ đo xếp hạng, có thể do truy vấn dài gây nhiễu (giả thuyết chưa kiểm chứng).
- **Đánh đổi ở đầu danh sách.** `entity_only` làm giảm MRR (0.916 → 0.879 trên nền lai) và giảm chất lượng xếp hạng của câu comparison (nDCG@10 0.941 → 0.874). `entity` cân bằng hơn: MAP và nDCG@10 cao nhất trên cả hai nền, MRR gần bằng nền. `entity_only` được chọn cho `hybrid_2hop` theo mục tiêu AllGold@10 trên train.
- **Điểm nghẽn là bước trích thực thể.** Trên nền BM25, tiêu đề của đoạn hop 2 nằm trong các thực thể trích được ở 17.5% số câu (`entity`) và 36.8% (`entity_only`). Với `entity_only`, truy xuất đa bước thu hồi thêm 562 câu nhưng bỏ mất 62 câu ở top-100 (Bảng 15).

**Bảng 15.** Số câu bridge được thu hồi thêm và bị mất khi dùng đa bước (nền BM25, 5631 câu xác định được hop 2)

| Cấu hình | Top-$k$ | Đơn bước | Đa bước | Thu hồi thêm | Bị mất |
|---|---|---|---|---|---|
| `entity` | 10 | 60.9% | 64.3% | 228 | 34 |
| `entity` | 100 | 80.8% | 86.3% | 348 | 36 |
| `entity_only` | 10 | 60.9% | 68.9% | 521 | 69 |
| `entity_only` | 100 | 80.8% | 89.7% | 562 | 62 |

### 5.5 Chất lượng câu trả lời và dẫn chứng

**Bảng 16.** Mô hình đọc Claude Haiku (mẫu 200 câu dev; SP-F1 tính trên toàn bộ 7405 câu)

| Nguồn đoạn văn | Đủ 2 đoạn chuẩn trong top-5 | EM | F1 | Joint-F1 | Trả lời “unknown” | SP-F1 |
|---|---|---|---|---|---|---|
| BM25 | 46% | 0.355 | 0.457 | 0.230 | 39% | 0.411 |
| Lai BM25 + dense | 63% | 0.395 | 0.518 | 0.285 | 29% | 0.478 |
| Lai + rerank | 72% | 0.470 | 0.597 | 0.376 | 23% | 0.577 |
| Cung cấp sẵn 2 đoạn chuẩn (giới hạn trên) | 100% | 0.600 | 0.771 | – | 2% | – |

Truy xuất tốt hơn dẫn đến câu trả lời tốt hơn ở từng bước: F1 tăng 6.1 điểm khi chuyển từ BM25 sang lai (KTC 95% [+0.4, +11.9], p = 0.038) và tăng 7.9 điểm khi thêm rerank ([+3.2, +12.7], p < 0.001). Khoảng cách tới giới hạn trên còn 17.4 điểm F1. EM thấp ngay cả khi mô hình đọc đúng hai đoạn chuẩn (0.600), phần lớn do khác biệt về cách diễn đạt: “40” so với “40 members”, “Norwegian” so với “Norwegian language”.

**Kiểm chứng bằng mô hình đọc thứ hai trên toàn bộ dev.** Nhóm chạy FLAN-T5-large trên cả 7405 câu, cùng 5 đoạn đầu và cùng hàm tính điểm (Bảng 17).

**Bảng 17.** Mô hình đọc FLAN-T5-large trên toàn bộ dev (7405 câu)

| Nguồn đoạn văn | Đủ 2 đoạn chuẩn trong top-5 | EM | F1 | F1 bridge | F1 comparison |
|---|---|---|---|---|---|
| BM25 | 44% | 0.405 | 0.516 | 0.482 | 0.653 |
| Lai BM25 + dense | 61% | 0.438 | 0.555 | 0.520 | 0.693 |
| Lai + rerank | 75% | 0.490 | 0.610 | 0.591 | 0.688 |
| Lai, 2 hop | 66% | 0.478 | 0.599 | 0.577 | 0.689 |
| Lai, 2 hop + rerank | **77%** | **0.499** | **0.621** | **0.604** | 0.689 |
| Cung cấp sẵn 2 đoạn chuẩn (giới hạn trên) | 100% | 0.649 | 0.790 | 0.807 | 0.724 |

- Hai mô hình đọc cho cùng thứ tự giữa các cấu hình truy xuất và khoảng cách tới giới hạn trên tương đương (17 đến 18 điểm F1), nên kết luận không phụ thuộc vào mô hình đọc.
- **Truy xuất đa bước cải thiện cả câu trả lời.** Theo kiểm định cặp trên từng câu, `hybrid_2hop` tăng F1 4.4 điểm so với lai đơn bước (KTC 95% [+3.8, +5.1]) và `hybrid_2hop_rerank` tăng F1 1.1 điểm so với lai + rerank ([+0.7, +1.4]); cả hai p < 0.001. Phần tăng nằm ở câu bridge (F1 bridge tăng 5.7 và 1.3 điểm); câu comparison không đổi (p > 0.4).
- Mức tăng khi đã có rerank nhỏ hơn vì mô hình đọc chỉ nhận 5 đoạn đầu: đa bước đưa đoạn hop 2 vào top-100 nhưng không thường xuyên đẩy được lên top-5.
- **Dẫn chứng.** SP-F1 tăng theo chất lượng truy xuất: TF-IDF 0.387, BM25 0.411, dense 0.471, lai 0.478, lai + rerank 0.577 và 2 hop + rerank 0.581. Riêng `hybrid_2hop` không rerank đạt 0.472, thấp hơn lai đơn bước, do thứ tự hai đoạn đầu kém đi.
- Với lai + rerank, 25% số câu mô hình đọc không nhận đủ hai đoạn chuẩn; F1 của nhóm này chỉ 0.23 so với 0.74 khi đủ. Riêng câu comparison không hưởng lợi từ rerank (0.693 → 0.688); ngay cả với hai đoạn chuẩn, F1 comparison chỉ đạt 0.724, nên ở loại câu này mô hình đọc mới là giới hạn.

### 5.6 Phân tích lỗi
Trong mẫu 200 câu, cấu hình đơn bước tốt nhất (lai + rerank, mô hình đọc Claude Haiku) có 73 câu đạt F1 dưới 0.5. Nhóm lấy ngẫu nhiên 50 câu trong số này, gán nhãn tự động theo thứ tự các bước xử lý (lỗi xuất hiện sớm nhất được coi là nguyên nhân gốc), rồi rà soát thủ công từng câu. Hai nhãn “nhãn chuẩn sai hoặc mơ hồ” và “đúng ý, khác cách diễn đạt” không suy ra tự động được nên phải gán thủ công. Thành viên Hoàng Đức Cường rà soát toàn bộ và chốt nhãn. Nhãn cuối cùng khác nhãn tự động ở 20 trong 50 câu.

**Bảng 18.** Nguyên nhân lỗi trong 50 câu (cấu hình lai + rerank, đơn bước)

| Nguyên nhân | Số câu | Tỉ lệ |
|---|---|---|
| Bỏ sót đoạn hop 1 | 2 | 4% |
| Hop 1 đúng, trích sai thực thể cầu nối | 0 | 0% |
| **Bỏ sót đoạn hop 2** | **27** | **54%** |
| Đủ đoạn, mô hình đọc trả lời sai | 5 | 10% |
| Nhãn chuẩn sai hoặc mơ hồ | 8 | 16% |
| Trả lời đúng ý, khác cách diễn đạt | 8 | 16% |

- **16 trong 50 câu không phải lỗi của hệ thống**: nhãn chuẩn sai hoặc mơ hồ (8 câu), hoặc trả lời đúng ý nhưng khác cách diễn đạt (8 câu). Ví dụ, câu *“In what year was the most famous statute at Po Lin Monastery built?”* có đáp án chuẩn là *Tian Tan Buddha*, trong khi hệ thống trả lời đúng là 1993. Câu *“What type of art does The Consul and Arlecchino have in common?”* có đáp án chuẩn là *music*, còn hệ thống trả lời *opera*, cụ thể hơn và đúng với cả hai đoạn. Câu *“Where is the casino that Summer Nights takes place in?”* có đáp án chuẩn là *Las Vegas Strip in Paradise, Nevada*, còn hệ thống nêu tên casino *Flamingo Las Vegas*; khi rà soát, nhóm coi đây là đúng ý. Do đó F1 đánh giá thấp chất lượng thực của hệ thống.
- **Trong 34 lỗi thực sự, 27 câu (79%) do bỏ sót đoạn hop 2.** Ở 14 câu, đoạn hop 2 đã có trong danh sách nhưng ở hạng 6 đến 100, ngoài 5 đoạn mô hình đọc nhận được; ở 13 câu còn lại đoạn này nằm ngoài top-100.
- **Bỏ sót đoạn hop 1 (2 câu).** Một câu nhắc đến thực thể bằng biệt danh thay vì tiêu đề: *“In what city did the ‘Prince of tenors’ star in a film based on an opera by Giacomo Puccini?”*. Đoạn về Franco Corelli, người mang biệt danh này, không nằm trong 5 đoạn đầu, nên hệ thống trả lời *unknown* thay vì *Rome*.
- **Mẫu lỗi điển hình.** Với câu *“When was the singer of Miss Emily's Picture born?”*, đoạn hop 1 đứng hạng 1 và nêu tên ca sĩ John Conlee, nhưng bốn đoạn tiếp theo nói về Mick Jagger, Mariah Carey, Gwen Stefani và David Bowie. Bộ truy xuất khớp được khái niệm “ca sĩ” và “ngày sinh”, còn tên ca sĩ chỉ biết được *sau khi* đọc đoạn thứ nhất.
- Nhóm “trích sai thực thể cầu nối” bằng 0 vì mẫu lỗi lấy từ cấu hình đơn bước, chưa có bước trích thực thể.
- **Đa bước khắc phục được bước tìm kiếm, chưa khắc phục được bước xếp hạng.** Chạy lại 27 câu bỏ sót hop 2 bằng cấu hình 2 hop + rerank: 25 câu có đủ hai đoạn chuẩn trong top-100 (trước đó là 14), nhưng chỉ 3 câu có đủ trong top-5.

## 6. Kết luận
Báo cáo đã xây dựng chuỗi hệ thống truy xuất từ chỉ mục ngược tự cài đặt đến truy xuất đa bước, và đo đóng góp của từng bước bằng cùng một khung đánh giá.
1. **Mỗi thành phần đóng góp theo một cách khác nhau.** BM25 và dense có R@100 tương đương nhưng bỏ sót những đoạn khác nhau, nên hợp nhất mới tăng được recall. Rerank không tăng recall nhưng đưa nDCG@10 từ 0.805 lên 0.882.
2. **Truy xuất đơn bước bị giới hạn bởi đoạn hop 2.** Cấu hình đơn bước tốt nhất vẫn không đưa được đoạn hop 2 vào top-10 ở 20.5% câu bridge, và 79% lỗi thực sự trong mẫu phân tích (27 trên 34) thuộc loại này. Câu comparison gần như bão hòa.
3. **Truy xuất đa bước nâng được giới hạn đó.** Tỉ lệ câu bridge có đoạn hop 2 trong top-100 tăng từ 87.2% lên 95.5%. Kết hợp rerank, cấu hình tốt nhất đạt nDCG@10 0.892, AllGold@10 0.843 và F1 0.621, cao hơn lai + rerank đơn bước ở cả ba độ đo (p < 0.001) trong khi mỗi câu chỉ tốn thêm 16 ms. Lợi ích tập trung ở câu bridge, câu comparison không đổi, đúng với giả thuyết.
4. **Truy xuất đa bước cần đi cùng rerank.** Nếu không có rerank, 2 hop tăng recall nhưng làm giảm MRR và thứ hạng của câu comparison (nDCG@10 0.941 → 0.874).
5. **Vấn đề còn lại chủ yếu là xếp hạng.** Trong mẫu lỗi, 25 trong 27 câu bỏ sót hop 2 đã có đủ đoạn chuẩn trong top-100 sau khi dùng đa bước, nhưng chỉ 3 câu đưa được lên top-5.
6. **Về hiệu năng**, champion list $r=500$ là lựa chọn hợp lý nhất cho truy xuất thưa. Nén delta + VByte giảm postings 3.4 lần mà kết quả không đổi, đổi lại truy vấn chậm hơn do giải mã bằng Python. Skip pointer và chỉ mục phân tầng không mang lại lợi ích trong cài đặt này.

**Hạn chế.**
- Độ trễ của dense và rerank (GPU) không so sánh trực tiếp được với BM25 (CPU, Python thuần), dù đo trên cùng một máy.
- EM/F1 của Claude Haiku chỉ tính trên 200 câu và chưa tính cho cấu hình 2 hop; FLAN-T5 được tính trên toàn bộ dev.
- Thứ tự hop được suy ra bằng heuristic nên 287 câu bridge không xác định được bị loại khỏi các số liệu theo hop.
- Truy xuất đa bước chỉ trích thực thể bằng tra tiêu đề, chưa thử sinh truy vấn bằng LLM. Một số tham số tốt nhất nằm ở biên lưới tìm kiếm (`beam` = 1, `max_entities` = 5) nên có thể chưa tối ưu.
- Phân tích lỗi ở Mục 5.6 chỉ dựa trên 50 câu nên các tỉ lệ mang tính chỉ báo; ranh giới giữa “nhãn chuẩn mơ hồ” và “đúng ý, khác cách diễn đạt” còn phụ thuộc người đánh giá.

**Hướng phát triển.** (i) Cải thiện bước xếp hạng cho đoạn hop 2, vì đoạn này thường đã nằm trong top-100 nhưng chưa lên đầu, ví dụ bằng cross-encoder xét đồng thời đoạn hop 1 và đoạn ứng viên; (ii) thay bước tra tiêu đề bằng sinh truy vấn bằng LLM hoặc huấn luyện bộ truy xuất đa bước [13].

## Phụ lục: phân công và cách tái lập

**Bảng 19.** Phân công công việc

| Mã | Thành viên | Phần việc |
|---|---|---|
| M1 | Phạm Nguyễn Hùng Nguyên | Chỉ mục ngược, chuẩn hóa văn bản, nén postings (delta + VByte), skip pointer trên postings nén |
| M2 | Phạm Nguyên Việt | Truy xuất thưa (TF-IDF, BM25, tinh chỉnh k1/b, champion list, chỉ mục phân tầng); sinh câu trả lời bằng FLAN-T5; lưu vết truy xuất theo từng hop; đo thời gian chạy |
| M3 | Phạm Gia Khiêm | Truy xuất dày và lai (BGE-small, FAISS, RRF), xếp hạng lại bằng cross-encoder |
| M4 | Hoàng Đức Cường | Truy xuất đa bước: thực thể cầu nối, ba chiến lược sinh truy vấn, điều kiện dừng, rerank sau khi hợp nhất các hop |
| M5 | Nguyễn Quang Vinh | Đánh giá và demo: chương trình tính điểm, thực nghiệm ablation, kiểm định thống kê, đồ thị, phân tích lỗi, giao diện demo |

**Tái lập.** Mã nguồn và số liệu nằm trong thư mục `hotpot-multihop`. Các lệnh chính (chạy từ thư mục gốc của dự án; phần dày, xếp hạng lại và mô hình đọc cần GPU, xem Mục 3.4):

```bash
uv sync
uv run python scripts/run_ablation.py run
uv run python scripts/run_ablation.py index-cost
uv run python scripts/run_ablation.py report
uv run python scripts/plot_results.py
uv run python scripts/multihop_experiments.py tune --base hybrid_rrf
uv run python scripts/multihop_experiments.py eval --base hybrid_rrf
uv run python scripts/answer_questions.py \
    --run runs/eval/runs/hybrid_2hop_rerank.txt
uv run python scripts/error_analysis.py summarize
uv run python scripts/demo.py
uv run pytest
```

Theo thứ tự: cài đặt môi trường (thêm `--extra dense` cho phần truy xuất dày); chạy mọi cấu hình trên dev; đo chi phí chỉ mục; sinh bảng kết quả và so sánh cặp; vẽ hình; tinh chỉnh và đánh giá đa bước; sinh câu trả lời cho một tệp kết quả; tổng hợp nhãn lỗi; mở giao diện demo tại `127.0.0.1:8000`; chạy kiểm thử. Chi tiết nằm trong thư mục `docs` của dự án (`INDEX.md`, `DENSE.md`, `MULTIHOP.md`, `ANSWER.md`, `DANH_GIA.md`).

## Tài liệu tham khảo

1. Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan Salakhutdinov, Christopher D. Manning. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. *Proceedings of EMNLP*, 2018, tr. 2369–2380.
2. Christopher D. Manning, Prabhakar Raghavan, Hinrich Schütze. *Introduction to Information Retrieval*. Cambridge University Press, 2008.
3. Stephen Robertson, Hugo Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4):333–389, 2009.
4. Justin Zobel, Alistair Moffat. Inverted Files for Text Search Engines. *ACM Computing Surveys*, 38(2), 2006.
5. Martin F. Porter. An algorithm for suffix stripping. *Program*, 14(3):130–137, 1980.
6. Shitao Xiao, Zheng Liu, Peitian Zhang, Niklas Muennighoff. C-Pack: Packaged Resources To Advance General Chinese Embedding. *arXiv:2309.07597*, 2023.
7. Jeff Johnson, Matthijs Douze, Hervé Jégou. Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 7(3):535–547, 2021.
8. Yu. A. Malkov, D. A. Yashunin. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4):824–836, 2020.
9. Gordon V. Cormack, Charles L. A. Clarke, Stefan Buettcher. Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. *Proceedings of SIGIR*, 2009, tr. 758–759.
10. Rodrigo Nogueira, Kyunghyun Cho. Passage Re-ranking with BERT. *arXiv:1901.04085*, 2019.
11. Hyung Won Chung, Le Hou, Shayne Longpre, et al. Scaling Instruction-Finetuned Language Models. *Journal of Machine Learning Research*, 25(70):1–53, 2024.
12. Kalervo Järvelin, Jaana Kekäläinen. Cumulated Gain-based Evaluation of IR Techniques. *ACM Transactions on Information Systems*, 20(4):422–446, 2002.
13. Wenhan Xiong, Xiang Lorraine Li, Srini Iyer, Jingfei Du, Patrick Lewis, William Yang Wang, Yashar Mehdad, Wen-tau Yih, Sebastian Riedel, Douwe Kiela, Barlas Oğuz. Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval. *Proceedings of ICLR*, 2021.
