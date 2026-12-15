# Việc còn lại trước khi nộp

> Cập nhật 15/12/2026. Mọi việc kỹ thuật của Nguyên, Cường, Vinh đã làm xong (mục 1). Còn lại là những việc cần người thật
> (mục 2). Quy tắc chung: [HUONG_DAN_THANH_VIEN.md](HUONG_DAN_THANH_VIEN.md).

## 1. Đã xong

**Nguyên.**

- Gộp tên cấu hình: giữ `bm25_tuned_vbyte` (`index.yaml`), bỏ `bm25_vbyte` trong `eval.yaml`.
- Viết mục 4.1 của báo cáo; điền dòng "Nén delta + VByte" ở mục 5.3.
- Kết quả: postings 34,5 → 10,3 MB, kết quả trùng hệt, BM25 chậm hơn 32% ở trung vị.

**Cường.**

- Thêm điều kiện dừng `stop_titles`: bỏ hop 2 nếu title của các đoạn đầu hop 1 đều có trong câu hỏi.
- Thêm rerank sau khi gộp hop (`rerank_model`, `rerank_depth` trong `multihop.yaml`).
- Thêm độ đo theo loại câu vào `multihop_experiments.py`.
- Dò lại trên train với nền `hybrid_rrf`. Lưới gồm `beam` 1–5 và `stop_titles` 0/2, tổng 168 cấu hình
  (`runs/multihop/tune_hybrid_rrf.csv`). Tốt nhất là `entity_only` với `beam = 1`, `max_entities = 5`, `stop_titles = 0`:
  tăng `beam` không giúp, và `stop_titles` không cải thiện mục tiêu.
- Chốt `hybrid_2hop` và `hybrid_2hop_rerank`, trùng tên với `ablation.systems`.
- Cập nhật `docs/MULTIHOP.md` và mục 4.4 của báo cáo.

**Vinh.**

- Chạy lại `run_ablation.py run` cho cả 13 cấu hình trên cùng một máy (RTX 5070 Ti, toàn bộ dev), rồi chạy `index-cost`,
  `report`, `evaluate_answers.py evidence` và `plot_results.py`.
- Thêm `ablation.extra_pairs` để so sánh "2 hop + rerank" với "lai + rerank, 1 hop".
- Thêm dòng FLAN-T5 cho hai cấu hình 2 hop (`runs/answer/dev.csv`).
- Điền bảng 5.1–5.3, kiểm chứng giả thuyết ở 5.2, bổ sung 5.5 và viết lại kết luận.
- Cập nhật `docs/SLIDE.md` theo số cuối.

Kết quả chính (dev, 7405 câu):

| | R@100 | nDCG@10 | AllGold@10 | F1 (FLAN-T5) | ms / câu |
|---|---|---|---|---|---|
| Lai + rerank, 1 hop | 0,943 | 0,882 | 0,811 | 0,610 | 231 |
| **Lai, 2 hop + rerank** | **0,973** | **0,892** | **0,843** | **0,621** | 248 |

## 2. Còn lại: cần người thật

- [ ] **Soát lại nhãn 50 câu lỗi** (`runs/eval/loi_50.csv`, cột `nhan_tay`). Nhãn do Claude gán. Nếu đổi nhãn, sửa bảng ở mục
      5.5 của `BAO_CAO.md` và slide "Phân tích lỗi và demo".
- [ ] **Điền họ tên, mã số sinh viên, giảng viên hướng dẫn** vào `BAO_CAO.md` và slide đầu của `docs/SLIDE.md`.
- [ ] **Chốt slide và phân công người trình bày** từng phần. Thêm ảnh chụp demo vào slide (chạy demo: `docs/DANH_GIA.md`).
      Xuất PDF bằng extension Marp.
- [ ] Nếu sửa code hoặc config sau này: chạy lại `run_ablation.py run`, `report` và `plot_results.py` (`docs/DANH_GIA.md`).
