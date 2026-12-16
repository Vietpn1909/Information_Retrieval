---
marp: true
paginate: true
title: Truy xuất đa bước trên HotpotQA
---

<!-- Bản nháp slide dạng Marp (mở bằng extension "Marp for VS Code", xuất PDF/PPTX được).
     Mọi số liệu đã điền từ runs/. Còn [CẦN BỔ SUNG] ở chỗ cần người thật: người trình bày, ảnh demo.
     Mỗi slide khoảng 1 phút. -->

# Truy xuất đa bước trên HotpotQA

Từ chỉ mục ngược đến truy xuất lặp có dẫn hướng

Học phần Truy vấn dữ liệu (IT5411), HUST
Giảng viên hướng dẫn: Trần Đức Thắng, Lê Thanh Hương

Phạm Nguyên Việt (20250751E) · Hoàng Đức Cường (20225698) · Phạm Gia Khiêm (20260037E)
Phạm Nguyễn Hùng Nguyên (20260082E) · Nguyễn Quang Vinh (20250752E)

---

## Bài toán: câu hỏi cần hai đoạn văn

> *What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?*

1. Đoạn **Kiss and Tell (1945 film)** → vai diễn do **Shirley Temple** đóng
2. Đoạn **Shirley Temple** → bà từng là **Chief of Protocol**

"Shirley Temple" không có trong câu hỏi → truy xuất đơn bước rất khó lấy được đoạn thứ hai.

---

## Dữ liệu và cách đo

- HotpotQA *distractor*: 5.000 câu train (tinh chỉnh tham số), 7.405 câu dev (báo cáo)
- Kho chung **105.862 đoạn** Wikipedia; mỗi câu có đúng 2 đoạn chuẩn (gold passage)
- Độ đo: R@100 (có bỏ sót không), nDCG@10 (thứ tự), cả 2 đoạn chuẩn trong top-10, EM / F1 câu trả lời
- Chỉ số riêng: **tỉ lệ câu bridge bỏ sót đoạn hop 2 ở top-100**

---

## Kiến trúc

```
Câu hỏi → Truy xuất hop 1 → Thực thể cầu nối → Truy xuất hop 2 → Hợp nhất & xếp hạng lại → Mô hình đọc → Câu trả lời
          BM25 / dày / lai                      truy vấn mới       RRF, cross-encoder     FLAN-T5
```

Chỉ mục ngược, TF-IDF, BM25 **tự cài đặt**. Mọi cấu hình xuất cùng định dạng, đánh giá bằng cùng một khung.

---

## Chỉ mục ngược và nén

| | Không nén | Delta + VByte |
|---|---|---|
| Postings | 60,6 MB | **17,0 MB** (3,6×) |
| File chỉ mục | 74,0 MB | 22,9 MB |
| BM25: R@100 / nDCG@10 | 0,910 / 0,721 | **giống hệt** (trùng từng byte) |
| BM25: thời gian mỗi câu | 21,0 ms | 22,9 ms |

Bỏ stopword: mỗi câu phải tính điểm ít posting hơn 11 lần, chất lượng không giảm.
Stemming (Porter): nDCG@10 +1,3 điểm (0,710 → 0,723).

---

## Truy xuất thưa

| | R@100 | nDCG@10 |
|---|---|---|
| TF-IDF bỏ idf | 0,841 | 0,573 |
| TF-IDF lnc.ltc | 0,909 | 0,683 |
| **BM25 tinh chỉnh** (k1 = 0,9; b = 1,0) | **0,910** | **0,721** |

- idf quan trọng nhất (bỏ idf: −6,8 điểm R@100)
- Champion list r = 500: **nhanh hơn 2,2 lần**, chỉ mất 0,5 điểm R@100

---

## Giới hạn của truy xuất đơn bước

Với BM25 đã tinh chỉnh:

- Bỏ sót đoạn hop 1 ở top-100: **3,5%** câu bridge
- Bỏ sót đoạn hop 2 ở top-100: **19,2%** câu bridge

Tinh chỉnh tham số không giúp được (19,7% → 19,2%): vấn đề là **thiếu từ khoá**, không phải công thức.

---

## Truy xuất dày, lai và xếp hạng lại

| | R@100 | nDCG@10 | AllGold@10 | Bỏ sót hop 2 |
|---|---|---|---|---|
| BM25 | 0,910 | 0,721 | 59% | 19,2% |
| Dày BGE-small | 0,912 | 0,776 | 64% | 18,2% |
| Lai (RRF) | **0,943** | 0,805 | 72% | **12,8%** |
| Lai + cross-encoder | **0,943** | **0,882** | **81%** | **12,8%** |

BM25 và dày chỉ trùng 19% top-100 → hợp nhất để bổ sung cho nhau.

---

## Truy xuất đa bước

Thực thể cầu nối = **tiêu đề Wikipedia** được nhắc trong đoạn hop 1 → truy vấn hop 2 → hợp nhất bằng RRF.

| Mỗi hop dùng BM25 | R@100 | AllGold@10 | Bỏ sót hop 2 |
|---|---|---|---|
| Đơn bước | 0,910 | 59% | 19,2% |
| Câu hỏi + thực thể | 0,932 | 62% | 13,7% |
| **Chỉ thực thể** | **0,942** | **64%** | **10,3%** |

Trên nền lai (tinh chỉnh lại trên train, chọn "chỉ thực thể"), dev:

| Mỗi hop dùng lai | R@100 | nDCG@10 | AllGold@10 | Bỏ sót hop 2 |
|---|---|---|---|---|
| Lai, đơn bước | 0,943 | 0,805 | 72% | 12,8% |
| Lai, 2 hop | **0,973** | 0,803 | 77% | **4,6%** |

---

## Đa bước + xếp hạng lại: cấu hình tốt nhất

| | R@100 | nDCG@10 | AllGold@10 | Bridge AllGold@10 | ms / câu |
|---|---|---|---|---|---|
| Lai + cross-encoder, 1 hop | 0,943 | 0,882 | 81% | 76% | 231 |
| **Lai, 2 hop + cross-encoder** | **0,973** | **0,892** | **84%** | **80%** | 248 |

- Hơn cấu hình đơn bước tốt nhất ở cả ba độ đo, p < 0,001; chỉ thêm 16 ms mỗi câu
- Lợi ích nằm trọn ở câu **bridge**; câu comparison không đổi (99,7%)
- Không có xếp hạng lại, đa bước làm giảm chất lượng xếp hạng câu comparison (nDCG@10 0,941 → 0,874)

---

## Sinh câu trả lời

Cùng mô hình đọc FLAN-T5-large, 5 đoạn đầu, chỉ đổi bộ truy xuất (dev):

| Ngữ cảnh | EM | F1 | Đủ 2 đoạn chuẩn |
|---|---|---|---|
| BM25 | 0,405 | 0,516 | 44% |
| Lai | 0,438 | 0,555 | 61% |
| Lai + xếp hạng lại | 0,490 | 0,610 | 75% |
| Lai, 2 hop | 0,478 | 0,599 | 66% |
| **Lai, 2 hop + xếp hạng lại** | **0,499** | **0,621** | **77%** |
| Cung cấp sẵn 2 đoạn chuẩn (giới hạn trên) | 0,649 | 0,790 | 100% |

Truy xuất tốt hơn → trả lời tốt hơn; còn cách giới hạn trên 17 điểm F1.

---

## Thời gian chạy

Cùng một máy (CPU Intel 24 luồng, RTX 5070 Ti), toàn bộ 7.405 câu dev, mỗi câu 100 kết quả:

| | ms / câu (trung vị) |
|---|---|
| BM25 tinh chỉnh | 12,2 |
| BM25, postings nén VByte | 16,1 |
| BM25 + champion list r = 500 | **5,5** |
| Dày BGE-small (GPU) | 11,4 |
| Lai (RRF) | 26,3 |
| Lai, 2 hop | 47,4 |
| Lai + xếp hạng lại (GPU) | 231,3 |
| Lai, 2 hop + xếp hạng lại | 247,6 |

Xếp hạng lại chiếm khoảng 80% thời gian của cấu hình tốt nhất; bước hop 2 chỉ thêm 16–21 ms.

---

## Phân tích lỗi và demo

50 câu sai (F1 < 0,5) của cấu hình đơn bước tốt nhất, gán nhãn theo thứ tự các bước xử lý:

| Nguyên nhân | Số câu |
|---|---|
| **Bỏ sót đoạn hop 2** | **27 (54%)** |
| Nhãn chuẩn sai / mơ hồ | 8 |
| Đúng ý, khác cách diễn đạt | 8 |
| Đủ đoạn, mô hình đọc trả lời sai | 5 |
| Bỏ sót đoạn hop 1 | 2 |

*"When was the singer of Miss Emily's Picture born?"*: đoạn hop 1 nêu tên John Conlee, nhưng 4 đoạn tiếp theo là Mick Jagger,
Mariah Carey, Gwen Stefani, David Bowie. Với 2 hop: 25/27 câu loại này có đủ đoạn chuẩn trong top-100 (trước 14), chỉ 3 câu lên top-5.

**[CẦN BỔ SUNG: ảnh chụp demo]**

---

## Kết luận

- Truy xuất thưa tự cài đặt là mốc mạnh, nhưng không khắc phục được khi truy vấn thiếu từ khoá
- Lai + xếp hạng lại: R@100 0,910 → 0,943; nDCG@10 0,721 → 0,882
- Đa bước (thực thể cầu nối = tiêu đề Wikipedia): tỉ lệ bỏ sót đoạn hop 2 ở top-100 giảm 12,8% → 4,6%
- Đa bước + xếp hạng lại là tốt nhất: nDCG@10 0,892, AllGold@10 84%, F1 trả lời 0,621; lợi ích nằm ở câu bridge
- Còn lại là bài toán **xếp hạng**: đoạn hop 2 đã có trong top-100 ở 95,5% câu bridge nhưng chưa lên top đầu

Hạn chế: kho nhỏ hơn Wikipedia đầy đủ; nhãn hop 2 suy ra bằng quy tắc; mô hình đọc không huấn luyện thêm.
