# Chỉ mục ngược & nén postings [M1 – Nguyên]

> Tổng quan dự án: [README](../README.md). Quy ước chung: [HUONG_DAN_THANH_VIEN.md](HUONG_DAN_THANH_VIEN.md).

Chỉ mục ngược có vị trí từ trên 105 862 đoạn văn, postings nén bằng **delta + variable-byte**
(IIR mục 5.3), kèm **skip pointer đặt ngay trên dãy byte đã nén**. So với chỉ mục không nén:

- Postings nhỏ đi **3.6 lần** (60.6 → 17.0 MB), file chỉ mục nhỏ đi 3.2 lần (74.0 → 22.9 MB).
- Kết quả truy xuất **không đổi**: run file của TF-IDF, BM25 và champion list trùng từng byte trên
  cả 7405 câu dev.
- Đổi lại, mỗi câu hỏi BM25 chậm thêm khoảng 2 ms (21.0 → 22.9 ms) vì phải giải mã.

Đoạn văn và bảng chép sẵn cho báo cáo chung nằm ở [cuối file](#tóm-tắt-cho-báo-cáo-chung).

## Chạy

```bash
uv run python scripts/build_index.py --index stem stem_vbyte        # chỉ mục gốc + chỉ mục nén (~30 giây)
uv run python scripts/run_retrieval.py --config bm25_tuned_vbyte --split dev --k 100
uv run python scripts/evaluate.py --run runs/bm25_tuned_vbyte.txt   # phải ra đúng số của bm25_tuned

# Thí nghiệm (bảng trong runs/index/)
uv run python scripts/index_experiments.py normalize  # stemming × stopword: dung lượng, chất lượng     (~6 phút)
uv run python scripts/index_experiments.py size       # dung lượng theo thành phần và theo df           (~20 giây)
uv run python scripts/index_experiments.py cost       # file, RAM, thời gian mã hoá / lưu / nạp / đọc   (~1 phút)
uv run python scripts/index_experiments.py query      # chất lượng, latency, so từng byte run file      (~20 phút)
uv run python scripts/index_experiments.py skip       # skip pointer theo khối                          (~5 phút)
# hoặc: ... all     | thêm --limit 200 để chạy thử nhanh
```

Muốn cấu hình thưa nào chạy trên chỉ mục nén thì khai báo thêm một cấu hình có `index: stem_vbyte`
(xem `bm25_tuned_vbyte` trong `config/parts/index.yaml`), không phải sửa code.

**Cách đo.** CPU AMD Ryzen 7 8845HS, một luồng, Python 3.11; 1 MB = 10⁶ byte. Thời gian lưu, nạp,
đọc là trung vị của 5 lần. Latency của hai chỉ mục được đo xen kẽ từng câu trong cùng một lần chạy
nên so được với nhau, nhưng lệch nhẹ so với bảng trong [CHI_TIET.md](CHI_TIET.md) vì khác máy.
Chất lượng, latency và skip pointer đều đo trên dev, không dùng dev để chọn cấu hình: nén và skip pointer
không làm đổi kết quả truy xuất (cỡ khối chỉ đổi tốc độ và dung lượng), còn kiểu chuẩn hoá `stem` là lựa
chọn có sẵn của nhóm.

## Chỉ mục lưu gì

**Chuẩn hoá văn bản** (`common/tokenizer.py`, dùng chung cho đoạn văn và câu hỏi): chữ thường → tách
từ theo `\w+` → bỏ 198 stopword của NLTK → Porter stemmer. Câu hỏi ví dụ trong README trở thành:

```
What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?
→ govern  posit  held  woman  portrai  corliss  archer  film  kiss  tell
```

**Postings.** Với mỗi term, `InvertedIndex` giữ ba dãy số nguyên: `doc_id` tăng dần; `tf` là số lần
term xuất hiện trong từng đoạn; `positions` là vị trí của từng lần xuất hiện, nối liền nhau (đoạn thứ
i chiếm `tf[i]` số). Term `corliss` có trong 12 đoạn, trong đó 46186 là đoạn vàng *Kiss and Tell
(1945 film)*:

```
doc_id        17688  23860  23862  44962  46180  46182  46183  46185  46186  46189  58005  93666
tf                1      1      7      1      2      1      2      3      1      1      1      1
gap           17688   6172      2  21100   1218      2      1      2      1      3  11816  35661
byte sau nén      3      2      1      3      2      1      1      1      1      1      2      3   = 21
```

## Nén như thế nào

1. **Delta (gap).** `doc_id` tăng dần nên chỉ cần lưu khoảng cách tới `doc_id` liền trước, số đầu giữ
   nguyên. Term càng phổ biến thì khoảng cách càng nhỏ.
2. **Variable-byte (VByte).** Mỗi số dùng vừa đủ số byte cần thiết thay vì luôn 4 byte. Mỗi byte chứa
   7 bit dữ liệu; bit cao bằng 1 đánh dấu byte cuối của số, nhờ đó khi đọc biết chỗ ngắt.

Ví dụ trong [IIR bảng 5.4](https://nlp.stanford.edu/IR-book/html/htmledition/variable-byte-codes-1.html):
`doc_id` 824, 829, 215406 chiếm 12 byte khi không nén và 6 byte sau khi nén.

| doc_id | gap | Byte lưu |
|---|---|---|
| 824 | 824 = 6·128 + 56 | `00000110 10111000` |
| 829 | 5 | `10000101` |
| 215406 | 214577 = 13·128² + 12·128 + 49 | `00001101 00001100 10110001` |

Với `corliss`, 12 `doc_id` chiếm 48 byte khi không nén, 36 byte nếu chỉ dùng VByte (`doc_id` nào cũng
cần 3 byte) và 21 byte khi có thêm delta.

Delta chỉ áp cho `doc_id`. `tf` không tăng dần nên không có gap để lấy. `positions` thì lấy gap được
trong từng đoạn, nhưng đoạn văn ngắn (trung bình 57.6 token) nên 98% vị trí vốn đã vừa 1 byte: thử
thêm delta chỉ bớt được 0.04 MB (6.19 → 6.15), không đáng.

## Cài đặt

| File | Nội dung |
|---|---|
| `index/compression.py` | `delta_encode` / `delta_decode`, `vbyte_encode` / `vbyte_decode`; báo lỗi khi dãy không tăng ngặt, có số âm hoặc dãy byte bị cắt cụt, không giải mã ra số sai. `vbyte_decode` có đường tắt cho dãy mà mọi số đều vừa 1 byte, như dãy `tf`. `BlockSkipPostings` và `BlockSkipTable` là skip pointer trên postings nén. |
| `index/inverted.py` | `InvertedIndex` có sẵn trong khung chung. M1 thêm `postings_bytes()` để đếm dung lượng từng thành phần và `block_skip_table(block)` để dựng bảng skip. |
| `config/parts/index.yaml` | Biến thể `stem_vbyte` (giống hệt `stem`, chỉ khác codec), cấu hình `bm25_tuned_vbyte`, tham số thí nghiệm. |
| `scripts/index_experiments.py` | Năm thí nghiệm ở mục Chạy. |
| `tests/test_index_compression.py` | 28 test, xem mục Minh chứng kiểm thử. |

## Kết quả

### Dung lượng — `size.csv`

| Thành phần | Số giá trị | Không nén (4 byte/số) | Chỉ VByte | Delta + VByte | Byte mỗi số | Nhỏ đi |
|---|---|---|---|---|---|---|
| doc_id | 4 525 820 | 18.10 MB | 12.86 MB | **6.28 MB** | 1.39 | 2.9× |
| tf | 4 525 820 | 18.10 MB | 4.53 MB | 4.53 MB | 1.00 | 4.0× |
| positions | 6 092 640 | 24.37 MB | 6.19 MB | 6.19 MB | 1.02 | 3.9× |
| **Tổng** | 15 144 280 | **60.58 MB** | 23.57 MB | **17.00 MB** | 1.12 | **3.6×** |

- VByte đem lại phần lớn lợi ích (60.58 → 23.57 MB) vì `tf` và `positions` đều là số nhỏ. Delta giảm
  tiếp `doc_id` còn một nửa (12.86 → 6.28 MB).
- `tf` đã chạm đáy của VByte: số nào cũng tốn ít nhất 1 byte, dù 80% `tf` bằng 1. Muốn nhỏ hơn nữa phải
  dùng mã theo bit. Trên kho Reuters-RCV1, mã gamma cho 101 MB so với 116 MB của VByte, nhưng giải mã
  tốn hơn ([IIR mục 5.3.2](https://nlp.stanford.edu/IR-book/html/htmledition/gamma-codes-1.html)).

### Delta có ích với term phổ biến — `size_by_df.csv`

| Số đoạn chứa term (df) | Số term | % postings | Chỉ VByte (byte/doc_id) | Delta + VByte (byte/doc_id) |
|---|---|---|---|---|
| 1 | 114 471 | 2.5% | 2.85 | 2.85 |
| 2–10 | 56 878 | 4.7% | 2.84 | 2.30 |
| 11–100 | 16 521 | 11.1% | 2.84 | 1.82 |
| 101–1 000 | 4 092 | 28.1% | 2.84 | 1.53 |
| 1 001–10 000 | 839 | 46.4% | 2.84 | 1.08 |
| trên 10 000 | 22 | 7.1% | 2.83 | **1.00** |

Với 22 term phổ biến nhất, hầu như mọi gap đều vừa 1 byte. Ngược lại, 59% term chỉ có trong một đoạn
nên không có gap nào để lấy, nhưng chúng chỉ chiếm 2.5% postings.

### Chi phí — `cost.csv`

| | `stem`: không nén (`array`) | Đối chứng: không nén, giữ trong `bytes` | `stem_vbyte`: nén |
|---|---|---|---|
| File chỉ mục | 74.0 MB | 66.5 MB | **22.9 MB** |
| RAM sau khi nạp | 156.8 MB | 119.3 MB | **75.7 MB** |
| Mã hoá postings khi dựng | 1.50 s | 0.64 s | 2.52 s |
| Lưu ra đĩa | 1.21 s | 0.27 s | 0.21 s |
| Nạp vào RAM | 1.47 s | 0.12 s | **0.10 s** |
| Đọc lại toàn bộ 4.5 triệu posting | **0.36 s** | 0.46 s | 0.80 s |

Cột đối chứng giữ nguyên dữ liệu chưa nén, chỉ đổi kiểu Python từ `array` sang `bytes` giống codec nén.
Nhờ đó tách được phần lợi do nén khỏi phần lợi do đổi kiểu:

- So với `stem`, file nhỏ đi 3.2 lần và RAM nhỏ đi 2.1 lần. **Riêng phần nén** giảm file 2.9 lần
  (66.5 → 22.9 MB) và RAM 1.6 lần (119.3 → 75.7 MB).
- Nạp nhanh hơn (1.47 → 0.10 s) **không phải nhờ nén**: bản đối chứng cũng chỉ mất 0.12 s. Lý do là
  pickle đọc thẳng `bytes`, còn `array` phải dựng lại từng cái.
- RAM còn 75.7 MB dù postings chỉ 17 MB, vì Python giữ mỗi dãy trong một object riêng (gần 580 nghìn
  dãy, mỗi term 3 dãy), cộng với từ điển.
- Cái giá của nén là thời gian: đọc lại toàn bộ postings chậm hơn 2.2 lần, và mã hoá thêm khoảng 1 s
  trong khoảng 12 s dựng chỉ mục.

### Kết quả truy xuất không đổi — `query.csv`

Mỗi cấu hình chạy hai lần trên dev (run sâu 100), chỉ khác chỉ mục:

| Cấu hình | R@100 | nDCG@10 | Latency: không nén → nén | Câu có kết quả khác | Run file |
|---|---|---|---|---|---|
| bm25 | 0.9076 | 0.7229 | 20.9 → 22.8 ms | 0 / 7405 | trùng từng byte |
| tfidf (lnc.ltc) | 0.9086 | 0.6825 | 21.3 → 23.3 ms | 0 / 7405 | trùng từng byte |
| **bm25_tuned** | 0.9099 | 0.7214 | 21.0 → 22.9 ms | 0 / 7405 | trùng từng byte |
| bm25_champion (r = 500) | 0.9047 | 0.7207 | 9.4 → 9.4 ms | 0 / 7405 | trùng từng byte |

- Nén không làm mất thông tin, nên `doc_id`, thứ hạng và điểm đều giống hệt. md5 của run `bm25` và
  `tfidf` cũng bằng md5 Việt đã ghi trong `runs/sparse/byte_check.log`.
- BM25 và TF-IDF chậm thêm khoảng 2 ms mỗi câu (9%), là thời gian giải mã postings.
- `bm25_champion` không chậm đi vì champion list và bảng skip đã được giải mã sẵn vào RAM lúc khởi
  động. Riêng bảng skip đó chiếm 85.5 MB, nhiều hơn cả chỉ mục nén (75.7 MB). Skip pointer theo khối
  dưới đây thay được bảng này.

## Skip pointer trên postings nén

Sau khi đổi sang gap, muốn biết một `doc_id` ở giữa dãy phải cộng dồn từ đầu, tức là giải mã cả danh
sách. `BlockSkipPostings` chia postings thành khối và lưu cho mỗi khối: `doc_id` đầu tiên, vị trí byte
bắt đầu của khối trong dãy `doc_id` và trong dãy `tf`. Khi tra một `doc_id`, chương trình so với các
`doc_id` đầu khối để nhảy, rồi chỉ giải mã khối có thể chứa nó. Ví dụ `corliss` với khối 4 posting:

| Khối | doc_id đầu khối | Byte bắt đầu trong dãy doc_id |
|---|---|---|
| 0 | 17688 | 0 |
| 1 | 46180 | 9 |
| 2 | 46186 | 14 |

Muốn lấy `tf` của đoạn 46186 thì nhảy thẳng tới byte 14 và giải mã 7 byte thay vì cả 21 byte.

**Giao (AND) hai term** — 2000 cặp term lấy từ câu hỏi dev, đúng bộ cặp trong thí nghiệm của Việt
(`skip_and.csv`). Mốc so sánh chạy cùng đoạn code nhưng không có skip pointer:

| Số posting mỗi khối | Số khối phải giải mã | Thời gian so với không skip | Dung lượng skip pointer |
|---|---|---|---|
| 16 | 56.0% | 85.7% | 3.32 MB (19.5% postings) |
| 32 | 66.0% | 82.3% | 1.65 MB (9.7%) |
| **64** | 74.0% | **81.1%** | **0.82 MB (4.8%)** |
| 128 | 80.3% | 82.9% | 0.40 MB (2.4%) |
| 256 | 85.4% | 85.8% | 0.19 MB (1.1%) |

Lợi ích phụ thuộc vào độ chênh giữa hai danh sách (`skip_by_ratio.csv`, khối 64):

| df term dài / df term ngắn | Số cặp | Số khối phải giải mã | Thời gian so với không skip |
|---|---|---|---|
| dưới 3 | 610 | 100% | 100% |
| 3–10 | 492 | 99.6% | 93.4% |
| 10–100 | 536 | 78.2% | 65.0% |
| từ 100 | 362 | 13.4% | **13.2%** (nhanh hơn 7.6 lần) |

Việt đã đo thấy trên `doc_id` giải mã sẵn, skip pointer bớt được phép so sánh nhưng không nhanh hơn
trong Python ([CHI_TIET.md](CHI_TIET.md)). Trên postings nén thì có lợi về thời gian, vì mỗi khối nhảy
qua là một khối không phải giải mã.

**Chấm lại trong `bm25_champion`** (`skip_champion.csv`, 7405 câu dev, 0 câu khác kết quả).
`BlockSkipPostings.lookup` có cùng cách gọi với `SkipPostings.lookup` của Việt, nên lắp thay được mà
không phải sửa `index/skip.py` hay `retrieval/champion.py`:

| Bảng skip | RAM của bảng | Latency trung bình | p95 |
|---|---|---|---|
| `index/skip.py` [M2], `doc_id` đã giải mã sẵn | 85.5 MB | **10.5 ms** | 24.5 ms |
| Khối 64 trên postings nén | **3.1 MB** | 12.4 ms | 29.2 ms |

Bảng skip trên postings nén nhỏ hơn 27 lần, đổi lại mỗi câu chậm thêm 1.8 ms.

## Ảnh hưởng của chuẩn hoá văn bản — `normalization.csv`

Bốn chỉ mục dựng từ cùng kho văn bản, chạy BM25 mặc định (k1 = 1.2, b = 0.75, chưa dò trên biến thể
nào) với 7405 câu dev:

| Stemming | Bỏ stopword | Số term | Số posting | Dung lượng sau nén | Posting phải chấm / câu | R@100 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| không | không | 226 121 | 6 257 481 | 25.09 MB | 321 702 | 0.9007 | 0.7090 |
| không | có | 225 972 | 4 651 672 | 17.63 MB | 23 727 | 0.9068 | 0.7095 |
| có | không | 192 893 | 6 065 437 | 24.32 MB | 333 599 | 0.9027 | 0.7227 |
| **có** | **có** (`stem`) | **192 823** | **4 525 820** | **17.00 MB** | 30 585 | **0.9076** | **0.7228** |

- **Bỏ stopword giảm nhiều việc mà không mất chất lượng.** So hai dòng cuối: từ điển chỉ bớt 70 term
  nhưng dung lượng postings giảm 30%, và mỗi câu hỏi phải chấm ít posting hơn **11 lần**. nDCG@10 giữ
  nguyên, R@100 tăng 0.5 điểm. Lý do: những từ như *the*, *of*, *and* có trong hơn 80% số đoạn nên idf
  chỉ 0.05–0.19 (idf của `corliss` là 9.0), gần như không góp điểm mà vẫn phải chấm.
- **Stemming tăng chất lượng.** Gộp các dạng của cùng một từ (*government*, *governing* → `govern`) giúp
  từ điển nhỏ đi 15% và nDCG@10 tăng 1.3 điểm (0.7095 → 0.7228). Đổi lại, mỗi câu phải chấm thêm 29%
  posting vì mỗi term khớp với nhiều đoạn hơn.

Bảng này chấm bằng bộ BM25 numpy của Việt (`retrieval/bm25_grid.py`) cho nhanh. Thứ tự top-100 trùng với
`BM25Retriever`; điểm lệch không quá 0.0002 so với các bảng khác do cách phá hoà điểm khi chấm.

## Dùng chỉ mục nào, và giới hạn

- **Mặc định của cả nhóm vẫn là `stem` (không nén).** Kho chỉ có 106 nghìn đoạn nên 157 MB RAM không
  phải vấn đề, còn chỉ mục không nén nhanh hơn 2 ms mỗi câu. `stem_vbyte` đáng dùng khi cần file nhỏ, ít
  RAM, hoặc khi kho lớn hơn nhiều.
- Thời gian ở đây là của Python thuần: vòng lặp giải mã từng byte chậm hơn nhiều so với C/C++. Tỉ lệ nén
  thì không phụ thuộc ngôn ngữ.
- Phần M1 chỉ nén postings, chưa nén từ điển (IIR mục 5.2). Với `stem_vbyte`, postings chiếm 17.0 trong
  22.9 MB của file; phần còn lại là từ điển 192 823 term, `df`, độ dài đoạn và phần pickle tự thêm.

## Minh chứng kiểm thử

- `uv run pytest` trên máy có dữ liệu thật: 135 passed, 1 skipped, 2 xpassed. Test bị bỏ qua cần vectơ
  dense của M3. Hai test nén có sẵn trong khung chung đã chuyển từ xfail sang XPASS.
- `tests/test_index_compression.py` (28 test): ví dụ của IIR đúng từng bit; độ dài mã đúng tại các mốc
  7 bit; 300 dãy ngẫu nhiên mã hoá rồi giải mã ra đúng dãy cũ; đầu vào sai thì báo lỗi; BM25, TF-IDF và
  champion list trên chỉ mục nén trùng từng bit với chỉ mục gốc; tra theo khối (1, 2, 7, 64, 10 000
  posting) cho cùng kết quả với `SkipPostings` của Việt.
- Trên dữ liệu thật, lệnh `size` giải mã **cả 192 823 term** và so `doc_id`, `tf`, vị trí với chỉ mục gốc:
  0 term sai khác. Lệnh `skip`: 0 sai khác trên 2000 cặp term ở mọi cỡ khối.
- Đường chạy chính thức: `run_retrieval.py` với `bm25_tuned` và `bm25_tuned_vbyte` cho hai run file giống
  hệt nhau ở cả 740 054 dòng (chỉ khác cột tên run), `evaluate.py` ra cùng một bảng điểm.

## Tóm tắt cho báo cáo chung

> **Chỉ mục ngược, chuẩn hoá văn bản và nén postings.** Văn bản được đưa về chữ thường, tách từ, bỏ
> stopword và rút gọn bằng Porter stemmer, rồi lập thành chỉ mục ngược có vị trí từ gồm 105 862 đoạn
> văn, 192 823 term và 4.5 triệu posting. Trên tập dev, bỏ stopword giúp mỗi câu hỏi phải chấm ít posting
> hơn 11 lần mà không giảm chất lượng, còn stemming tăng nDCG@10 thêm 1.3 điểm (0.7095 → 0.7228).
> Postings được nén bằng delta kết hợp variable-byte: mỗi `doc_id` được thay bằng khoảng cách tới `doc_id`
> liền trước, sau đó mỗi số chỉ dùng số byte vừa đủ. Cách này giảm postings từ 60.6 MB xuống 17.0 MB
> (3.6 lần) mà không mất thông tin: trên 7405 câu hỏi dev, kết quả của TF-IDF, BM25 và champion list
> trùng từng byte với chỉ mục không nén. Cái giá là thời gian giải mã, khiến BM25 chậm thêm khoảng 2 ms
> mỗi câu (9%). Để không phải giải mã cả danh sách khi tra cứu, skip pointer được đặt theo khối 64 posting
> ngay trên dãy byte đã nén. Với thêm 4.8% dung lượng, thời gian giao hai term giảm 19%; nếu một term phổ
> biến gấp từ 100 lần term kia thì phép giao nhanh hơn 7.6 lần.

| | Không nén | Delta + VByte | Thay đổi |
|---|---|---|---|
| Postings (doc_id, tf, vị trí) | 60.6 MB | 17.0 MB | nhỏ đi 3.6 lần |
| File chỉ mục | 74.0 MB | 22.9 MB | nhỏ đi 3.2 lần |
| RAM sau khi nạp | 156.8 MB | 75.7 MB | nhỏ đi 2.1 lần |
| Đọc lại toàn bộ postings | 0.36 s | 0.80 s | chậm hơn 2.2 lần |
| BM25 đã tinh chỉnh, thời gian mỗi câu | 21.0 ms | 22.9 ms | chậm hơn 9% |
| BM25 đã tinh chỉnh, R@100 / nDCG@10 | 0.9099 / 0.7214 | 0.9099 / 0.7214 | không đổi |

*File và RAM tính cả phần lợi do đổi kiểu dữ liệu trong Python; riêng phần nén giảm file 2.9 lần và RAM
1.6 lần.*
