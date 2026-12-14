<!-- Sinh tự động bởi scripts/run_ablation.py report — không sửa tay -->
# Bảng kết quả ablation (dev)

## Trục 1 — Theo phương pháp truy xuất

| Cấu hình | P@5 | R@10 | R@100 | MAP | nDCG@10 | MRR | Đủ 2 đoạn vàng @10 | p50 (ms) | p95 (ms) | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF lnc.ltc | 0.2672 | 0.7689 | 0.9086 | 0.5893 | 0.6825 | 0.8041 | 0.5668 | 37.0 | 116.4 | ok |
| BM25 (k1=0.9, b=1.0) | 0.2782 | 0.7858 | 0.9099 | 0.6339 | 0.7214 | 0.8568 | 0.5941 | 37.0 | 117.2 | ok |
| Dense BGE-small | 0.3027 | 0.8069 | 0.9122 | 0.7096 | 0.7763 | 0.9019 | 0.6419 | 18.5 | 22.6 | ok |
| Lai BM25 + dense (RRF) | 0.3179 | 0.8527 | 0.9425 | 0.7340 | 0.8049 | 0.9161 | 0.7159 | 60.7 | 125.0 | ok |
| Lai + rerank, 1 hop | 0.3481 | 0.9028 | 0.9425 | 0.8372 | 0.8824 | 0.9644 | 0.8112 | 1095.0 | 1229.8 | ok |
| Lai, 2 hop | – | – | – | – | – | – | – | – | – | chưa có (M4) |
| Lai, 2 hop + rerank | – | – | – | – | – | – | – | – | – | chưa có (M4) |

So sánh cặp với cấu hình đứng trước (bootstrap theo câu hỏi, p từ kiểm định hoán vị; bỏ các cặp trùng hệt):

| Cấu hình | So với | Nhóm | Độ đo | Trước | Sau | Hiệu | KTC 95% | p |
|---|---|---|---|---|---|---|---|---|
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | all | nDCG@10 | 0.6825 | 0.7214 | +0.0389 | [+0.0362, +0.0416] | < 0.001 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | all | R@100 | 0.9086 | 0.9099 | +0.0013 | [-0.0007, +0.0033] | 0.236 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | all | AllGold@10 | 0.5668 | 0.5941 | +0.0273 | [+0.0212, +0.0334] | < 0.001 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | all | nDCG@10 | 0.7214 | 0.7763 | +0.0549 | [+0.0489, +0.0610] | < 0.001 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | all | R@100 | 0.9099 | 0.9122 | +0.0023 | [-0.0024, +0.0069] | 0.357 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | all | AllGold@10 | 0.5941 | 0.6419 | +0.0478 | [+0.0365, +0.0596] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | all | nDCG@10 | 0.7763 | 0.8049 | +0.0285 | [+0.0256, +0.0315] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | all | R@100 | 0.9122 | 0.9425 | +0.0303 | [+0.0272, +0.0334] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | all | AllGold@10 | 0.6419 | 0.7159 | +0.0740 | [+0.0671, +0.0809] | < 0.001 |
| Lai + rerank, 1 hop | Lai BM25 + dense (RRF) | all | nDCG@10 | 0.8049 | 0.8824 | +0.0775 | [+0.0735, +0.0816] | < 0.001 |
| Lai + rerank, 1 hop | Lai BM25 + dense (RRF) | all | AllGold@10 | 0.7159 | 0.8112 | +0.0953 | [+0.0867, +0.1037] | < 0.001 |

## Trục 2 — Theo loại câu hỏi

| Cấu hình | Loại câu | n | R@10 | R@100 | nDCG@10 | Đủ 2 đoạn vàng @10 |
|---|---|---|---|---|---|---|
| TF-IDF lnc.ltc | bridge | 5918 | 0.7440 | 0.8886 | 0.6753 | 0.5198 |
| TF-IDF lnc.ltc | comparison | 1487 | 0.8682 | 0.9879 | 0.7112 | 0.7539 |
| BM25 (k1=0.9, b=1.0) | bridge | 5918 | 0.7575 | 0.8900 | 0.7123 | 0.5397 |
| BM25 (k1=0.9, b=1.0) | comparison | 1487 | 0.8985 | 0.9889 | 0.7579 | 0.8104 |
| Dense BGE-small | bridge | 5918 | 0.7598 | 0.8903 | 0.7271 | 0.5547 |
| Dense BGE-small | comparison | 1487 | 0.9943 | 0.9993 | 0.9722 | 0.9886 |
| Lai BM25 + dense (RRF) | bridge | 5918 | 0.8170 | 0.9283 | 0.7707 | 0.6470 |
| Lai BM25 + dense (RRF) | comparison | 1487 | 0.9950 | 0.9990 | 0.9411 | 0.9899 |
| Lai + rerank, 1 hop | bridge | 5918 | 0.8787 | 0.9283 | 0.8545 | 0.7644 |
| Lai + rerank, 1 hop | comparison | 1487 | 0.9987 | 0.9990 | 0.9935 | 0.9973 |

Độ phủ từng hop, chỉ tính câu bridge xác định được hop 2:

| Cấu hình | Hop 1 @10 | Hop 2 @10 | Hop 1 @100 | Hop 2 @100 |
|---|---|---|---|---|
| TF-IDF lnc.ltc | 0.8867 | 0.5914 | 0.9627 | 0.8064 |
| BM25 (k1=0.9, b=1.0) | 0.8949 | 0.6088 | 0.9647 | 0.8078 |
| Dense BGE-small | 0.8954 | 0.6171 | 0.9568 | 0.8176 |
| Lai BM25 + dense (RRF) | 0.9336 | 0.6919 | 0.9792 | 0.8723 |
| Lai + rerank, 1 hop | 0.9551 | 0.7952 | 0.9792 | 0.8723 |

| Cấu hình | So với | Nhóm | Độ đo | Trước | Sau | Hiệu | KTC 95% | p |
|---|---|---|---|---|---|---|---|---|
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | bridge | nDCG@10 | 0.6753 | 0.7123 | +0.0370 | [+0.0342, +0.0399] | < 0.001 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | bridge | R@100 | 0.8886 | 0.8900 | +0.0014 | [-0.0010, +0.0038] | 0.304 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | bridge | AllGold@10 | 0.5198 | 0.5397 | +0.0199 | [+0.0135, +0.0264] | < 0.001 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | comparison | nDCG@10 | 0.7112 | 0.7579 | +0.0467 | [+0.0393, +0.0540] | < 0.001 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | comparison | R@100 | 0.9879 | 0.9889 | +0.0010 | [-0.0017, +0.0037] | 0.607 |
| BM25 (k1=0.9, b=1.0) | TF-IDF lnc.ltc | comparison | AllGold@10 | 0.7539 | 0.8104 | +0.0565 | [+0.0397, +0.0726] | < 0.001 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | bridge | nDCG@10 | 0.7123 | 0.7271 | +0.0148 | [+0.0084, +0.0214] | < 0.001 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | bridge | R@100 | 0.8900 | 0.8903 | +0.0003 | [-0.0055, +0.0059] | 0.953 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | bridge | AllGold@10 | 0.5397 | 0.5547 | +0.0150 | [+0.0017, +0.0282] | 0.028 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | comparison | nDCG@10 | 0.7579 | 0.9722 | +0.2143 | [+0.2023, +0.2263] | < 0.001 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | comparison | R@100 | 0.9889 | 0.9993 | +0.0104 | [+0.0067, +0.0145] | < 0.001 |
| Dense BGE-small | BM25 (k1=0.9, b=1.0) | comparison | AllGold@10 | 0.8104 | 0.9886 | +0.1782 | [+0.1587, +0.1984] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | bridge | nDCG@10 | 0.7271 | 0.7707 | +0.0435 | [+0.0401, +0.0470] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | bridge | R@100 | 0.8903 | 0.9283 | +0.0380 | [+0.0340, +0.0418] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | bridge | AllGold@10 | 0.5547 | 0.6470 | +0.0923 | [+0.0840, +0.1005] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | comparison | nDCG@10 | 0.9722 | 0.9411 | -0.0311 | [-0.0359, -0.0265] | < 0.001 |
| Lai BM25 + dense (RRF) | Dense BGE-small | comparison | R@100 | 0.9993 | 0.9990 | -0.0003 | [-0.0013, +0.0007] | 1.000 |
| Lai BM25 + dense (RRF) | Dense BGE-small | comparison | AllGold@10 | 0.9886 | 0.9899 | +0.0013 | [-0.0034, +0.0061] | 0.793 |
| Lai + rerank, 1 hop | Lai BM25 + dense (RRF) | bridge | nDCG@10 | 0.7707 | 0.8545 | +0.0838 | [+0.0790, +0.0888] | < 0.001 |
| Lai + rerank, 1 hop | Lai BM25 + dense (RRF) | bridge | AllGold@10 | 0.6470 | 0.7644 | +0.1174 | [+0.1073, +0.1277] | < 0.001 |
| Lai + rerank, 1 hop | Lai BM25 + dense (RRF) | comparison | nDCG@10 | 0.9411 | 0.9935 | +0.0524 | [+0.0473, +0.0577] | < 0.001 |
| Lai + rerank, 1 hop | Lai BM25 + dense (RRF) | comparison | AllGold@10 | 0.9899 | 0.9973 | +0.0074 | [+0.0027, +0.0128] | 0.003 |

Trần của bước hop 2: trong các câu bridge bị trượt hop 2, bao nhiêu câu đã có đoạn hop 1 trong top-k và đoạn đó nhắc đúng tên đoạn hop 2 (tỉ lệ tính trên mọi câu bridge xác định được hop 2, trừ cột cuối).

| Cấu hình | k | Trượt hop 2 | Có thể cứu | Phần cứu được / trượt |
|---|---|---|---|---|
| TF-IDF lnc.ltc | 10 | 0.4086 | 0.3259 | 0.7975 |
| TF-IDF lnc.ltc | 100 | 0.1936 | 0.1653 | 0.8541 |
| BM25 (k1=0.9, b=1.0) | 10 | 0.3912 | 0.3154 | 0.8062 |
| BM25 (k1=0.9, b=1.0) | 100 | 0.1922 | 0.1623 | 0.8447 |
| Dense BGE-small | 10 | 0.3829 | 0.3023 | 0.7894 |
| Dense BGE-small | 100 | 0.1824 | 0.1538 | 0.8432 |
| Lai BM25 + dense (RRF) | 10 | 0.3081 | 0.2552 | 0.8282 |
| Lai BM25 + dense (RRF) | 100 | 0.1277 | 0.1094 | 0.8567 |
| Lai + rerank, 1 hop | 10 | 0.2048 | 0.1687 | 0.8239 |
| Lai + rerank, 1 hop | 100 | 0.1277 | 0.1094 | 0.8567 |

## Trục 3 — Hiệu quả và hiệu năng của chỉ mục thưa

Postings = doc_id + tf (+ champion list / tầng), không tính vị trí từ và overhead của Python.

| Cấu hình | Postings (MB) | Dựng chỉ mục (s) | Dựng thêm (s) | R@100 | nDCG@10 | p50 (ms) | p95 (ms) | Trạng thái |
|---|---|---|---|---|---|---|---|---|
| BM25 (k1=0.9, b=1.0) | 34.53 | 14.71 | 0.45 | 0.9099 | 0.7214 | 37.0 | 117.2 | ok |
| Nén delta + VByte | – | – | – | – | – | – | – | chưa có (M1) |
| Champion list r=100 | 44.66 | 14.71 | 6.47 | 0.8460 | 0.7036 | 5.8 | 14.8 | ok |
| Champion r=500, không skip | 52.71 | 14.71 | 7.72 | 0.9047 | 0.7207 | 13.3 | 39.8 | ok |
| Champion r=500, skip √P | 52.71 | 14.71 | 7.02 | 0.9047 | 0.7207 | 14.3 | 41.7 | ok |
| Champion r=500, skip 8 | 52.71 | 14.71 | 6.44 | 0.9047 | 0.7207 | 13.9 | 41.3 | ok |
| Chỉ mục phân tầng | 69.06 | 14.71 | 8.66 | 0.6865 | 0.6098 | 11.8 | 42.5 | ok |

| Cấu hình | So với | Nhóm | Độ đo | Trước | Sau | Hiệu | KTC 95% | p |
|---|---|---|---|---|---|---|---|---|
| Champion list r=100 | BM25 (k1=0.9, b=1.0) | all | nDCG@10 | 0.7214 | 0.7036 | -0.0178 | [-0.0201, -0.0156] | < 0.001 |
| Champion list r=100 | BM25 (k1=0.9, b=1.0) | all | R@100 | 0.9099 | 0.8460 | -0.0638 | [-0.0683, -0.0592] | < 0.001 |
| Champion list r=100 | BM25 (k1=0.9, b=1.0) | all | AllGold@10 | 0.5941 | 0.5523 | -0.0417 | [-0.0474, -0.0362] | < 0.001 |
| Champion r=500, không skip | BM25 (k1=0.9, b=1.0) | all | nDCG@10 | 0.7214 | 0.7207 | -0.0007 | [-0.0012, -0.0002] | 0.004 |
| Champion r=500, không skip | BM25 (k1=0.9, b=1.0) | all | R@100 | 0.9099 | 0.9047 | -0.0052 | [-0.0070, -0.0035] | < 0.001 |
| Champion r=500, không skip | BM25 (k1=0.9, b=1.0) | all | AllGold@10 | 0.5941 | 0.5926 | -0.0015 | [-0.0031, +0.0000] | 0.079 |
| Chỉ mục phân tầng | BM25 (k1=0.9, b=1.0) | all | nDCG@10 | 0.7214 | 0.6098 | -0.1116 | [-0.1169, -0.1064] | < 0.001 |
| Chỉ mục phân tầng | BM25 (k1=0.9, b=1.0) | all | R@100 | 0.9099 | 0.6865 | -0.2234 | [-0.2306, -0.2163] | < 0.001 |
| Chỉ mục phân tầng | BM25 (k1=0.9, b=1.0) | all | AllGold@10 | 0.5941 | 0.3791 | -0.2150 | [-0.2258, -0.2043] | < 0.001 |
