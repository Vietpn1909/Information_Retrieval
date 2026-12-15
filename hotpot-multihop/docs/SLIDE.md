---
marp: true
paginate: true
title: Truy xuất đa bước trên HotpotQA
---

<!-- Bản nháp slide dạng Marp (mở bằng extension "Marp for VS Code", xuất PDF/PPTX được).
     Slide có [CẦN BỔ SUNG] chờ kết quả của Nguyên, Cường, Vinh. Mỗi slide khoảng 1 phút. -->

# Truy xuất đa bước trên HotpotQA

Từ chỉ mục ngược đến truy xuất lặp có dẫn hướng

IT5411 Truy vấn dữ liệu, HUST
Nguyên · Việt · Khiêm · Cường · Vinh

---

## Bài toán: câu hỏi cần hai đoạn văn

> *What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?*

1. Đoạn **Kiss and Tell (1945 film)** → vai diễn do **Shirley Temple** đóng
2. Đoạn **Shirley Temple** → bà từng là **Chief of Protocol**

"Shirley Temple" không có trong câu hỏi → tìm một lượt rất khó ra đoạn thứ hai.

---

## Dữ liệu và cách đo

- HotpotQA *distractor*: 5.000 câu train (chọn tham số), 7.405 câu dev (báo cáo)
- Kho chung **105.862 đoạn** Wikipedia; mỗi câu có đúng 2 đoạn vàng
- Độ đo: R@100 (có bỏ sót không), nDCG@10 (thứ tự), cả 2 đoạn vàng trong top-10, EM / F1 câu trả lời
- Chỉ số riêng: **% câu bridge có đoạn hop 2 trượt top-100**

---

## Kiến trúc

```
Câu hỏi → Truy xuất hop 1 → Thực thể cầu nối → Truy xuất hop 2 → Gộp & xếp hạng lại → Bộ đọc → Câu trả lời
          BM25 / dày / lai                      truy vấn mới       RRF, cross-encoder     FLAN-T5
```

Chỉ mục ngược, TF-IDF, BM25 **tự cài đặt**. Mọi cấu hình xuất cùng định dạng, chấm cùng một harness.

---

## Chỉ mục ngược và nén

| | Không nén | Delta + VByte |
|---|---|---|
| Postings | 60,6 MB | **17,0 MB** (3,6×) |
| File chỉ mục | 74,0 MB | 22,9 MB |
| BM25: R@100 / nDCG@10 | 0,910 / 0,721 | **giống hệt** (trùng từng byte) |
| BM25: thời gian mỗi câu | 21,0 ms | 22,9 ms |

Bỏ stopword: mỗi câu chấm ít postings hơn 11 lần, chất lượng không giảm.
**[CẦN BỔ SUNG – Nguyên: soát lại số, thêm một ý về stemming]**

---

## Truy xuất thưa

| | R@100 | nDCG@10 |
|---|---|---|
| TF-IDF bỏ idf | 0,841 | 0,573 |
| TF-IDF lnc.ltc | 0,909 | 0,683 |
| **BM25 tinh chỉnh** (k1 = 0,9; b = 1,0) | **0,910** | **0,721** |

- idf quan trọng nhất (bỏ idf: −6,8 điểm R@100)
- Champion list r = 500: **nhanh hơn 2,3 lần**, chỉ mất 0,5 điểm R@100

---

## Một lượt tìm là không đủ

Với BM25 đã tinh chỉnh:

- Đoạn hop 1 trượt top-100: **3,5%** câu bridge
- Đoạn hop 2 trượt top-100: **19,2%** câu bridge

Tinh chỉnh tham số không giúp được (19,7% → 19,2%): vấn đề là **thiếu từ khoá**, không phải công thức.

---

## Truy xuất dày, lai và xếp hạng lại

| | R@100 | nDCG@10 | Cả 2 vàng @10 | Hop 2 trượt |
|---|---|---|---|---|
| BM25 | 0,910 | 0,721 | 59% | 19,2% |
| Dày BGE-small | 0,912 | 0,776 | 64% | 18,2% |
| Lai (RRF) | **0,943** | 0,805 | 72% | **12,8%** |
| Lai + cross-encoder | **0,943** | **0,882** | **81%** | **12,8%** |

BM25 và dày chỉ trùng 19% top-100 → gộp lại bổ sung cho nhau.

---

## Truy xuất đa bước

Thực thể cầu nối = **tiêu đề Wikipedia** được nhắc trong đoạn hop 1 → truy vấn hop 2 → gộp RRF.

| Mỗi hop dùng BM25 | R@100 | Đủ 2 vàng @10 | Hop 2 trượt |
|---|---|---|---|
| Một lượt | 0,910 | 59% | 19,2% |
| Câu hỏi + thực thể | 0,932 | 62% | 13,7% |
| **Chỉ thực thể** | **0,942** | **64%** | **10,3%** |

**[CẦN BỔ SUNG – Cường: kết quả trên nền lai sau khi dò lại trên train]**

---

## Sinh câu trả lời

Cùng bộ đọc FLAN-T5-large, 5 đoạn đầu, chỉ đổi bộ truy xuất (dev):

| Ngữ cảnh | EM | F1 | Đủ 2 đoạn vàng |
|---|---|---|---|
| BM25 | 0,405 | 0,516 | 44% |
| Lai | 0,438 | 0,555 | 61% |
| Lai + xếp hạng lại | **0,490** | **0,610** | **75%** |
| 2 đoạn vàng (mức trần) | 0,649 | 0,790 | 100% |

Truy xuất tốt hơn → trả lời tốt hơn; còn cách mức trần 18 điểm F1.

---

## Thời gian chạy

Cùng một máy, 500 câu dev, mỗi câu 100 kết quả:

| | ms / câu |
|---|---|
| BM25 tinh chỉnh | 15,4 |
| BM25 + champion list | **7,0** |
| Dày BGE-small | 12,3 |
| Lai (RRF) | 29,9 |
| Lai + xếp hạng lại (GPU) | 246,9 |

Xếp hạng lại chiếm gần 90% thời gian của cấu hình tốt nhất.

---

## Phân tích lỗi và demo

**[CẦN BỔ SUNG – Vinh: các loại lỗi kèm ví dụ; ảnh chụp demo]**

---

## Kết luận

- Truy xuất thưa tự cài đặt là mốc mạnh, nhưng thiếu từ khoá thì không cứu được
- Lai + xếp hạng lại: R@100 0,910 → 0,943; nDCG@10 0,721 → 0,882
- **[CẦN BỔ SUNG – Cường, Vinh: đóng góp của đa bước, kết luận cuối]**

Hạn chế: kho nhỏ hơn Wikipedia đầy đủ; nhãn hop 2 suy ra bằng quy tắc; bộ đọc không huấn luyện thêm.
