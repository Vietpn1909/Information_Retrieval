# Việc còn lại trước khi nộp

> Cập nhật 15/12/2026, sau khi merge PR #4–#7 (`main` tại `96644ce`). Quy tắc chung: [HUONG_DAN_THANH_VIEN.md](HUONG_DAN_THANH_VIEN.md).
> Mọi số "kiểm chứng" dưới đây được chạy lại trên toàn bộ 7405 câu dev khi review.

| Người | Trạng thái | Việc chính còn lại | Ưu tiên |
|---|---|---|---|
| **Cường** | Đã merge bản chạy trên BM25 | Chuyển sang nền lai, điều kiện dừng cho câu comparison | Cao nhất: Vinh và báo cáo chờ phần này |
| **Vinh** | Đã merge harness, demo, nháp báo cáo | Chạy lại số trên một máy, soát nhãn lỗi, ghép báo cáo | Sau Cường |
| **Nguyên** | Đã merge, kết quả kiểm chứng đúng | Gộp tên cấu hình, viết mục 4.1 của báo cáo | Nhỏ |

## 1. Cường: hoàn thiện truy xuất đa bước

**Đã kiểm chứng:** chạy lại `multihop_entity_only` ra đúng số trong PR (R@100 0,9419, nDCG@10 0,7202).

**Chạy thử trên nền lai** (tham số đang dùng là tham số dò cho BM25; số dưới đây đo trên dev nên **chỉ để định hướng**,
không được dùng để chọn cấu hình):

| Dev | R@100 | nDCG@10 | nDCG@10 comparison |
|---|---|---|---|
| `hybrid_rrf` một lượt (mốc) | 0,9425 | 0,8049 | 0,9411 |
| `multihop_entity` trên nền lai | 0,9603 | **0,8157** | 0,9357 |
| `multihop_entity_only` trên nền lai | **0,9679** | 0,7987 | 0,8728 |
| `multihop_entity_only` trên nền BM25 (bản đã merge) | 0,9419 | 0,7202 | 0,6990 |

- [ ] **Đổi `multihop.base` sang `hybrid_rrf`** và chạy lại `multihop_experiments.py tune --base hybrid_rrf` trên train.
      Cần dựng vectơ dense trước (`build_dense.py`, khoảng 1,5 phút trên GPU).
- [ ] **Điều kiện dừng cho câu comparison.** `entity_only` kéo nDCG@10 của câu comparison từ 0,941 xuống 0,873 vì câu này đã có
      đủ hai thực thể trong câu hỏi. Điều kiện dừng hiện tại không có tác dụng: với `max_hops: 2`, vòng lặp chỉ chạy một lần, và
      phép kiểm "không thêm đoạn mới" nằm sau khi đã truy xuất hop 2. Gợi ý: bỏ hop 2 khi hai đoạn đầu của hop 1 đều có title
      xuất hiện trong câu hỏi, hoặc khi không trích được thực thể mới từ đoạn đầu. Không được dùng nhãn `type` của dữ liệu.
- [ ] **Chốt tên cấu hình với Vinh.** `ablation.systems` trong `config/parts/eval.yaml` đang chờ `hybrid_2hop` và
      `hybrid_2hop_rerank`. Hoặc đặt đúng hai tên này, hoặc báo Vinh sửa hai dòng đó.
- [ ] Thêm cấu hình 2 hop + rerank: `type: rerank`, `base: <cấu hình 2 hop>` (không cần code mới).
- [ ] Trích thực thể mới đúng title hop 2 ở 36,8% số câu (`entity_only`): đây là điểm nghẽn. Thử tăng `beam` trên nền lai,
      vì đoạn hop 1 thường đã ở top-5 (trong 719 câu `hybrid_rrf` trượt hop 2, 680 câu có hop 1 trong top-5).
- [ ] Cập nhật `docs/MULTIHOP.md`, viết mục 4.4 của `BAO_CAO.md`.

**Xong khi:** có cấu hình đa bước trên nền lai, dò trên train, vượt `hybrid_rrf` ở R@100 mà không làm giảm rõ câu comparison.

## 2. Vinh: chốt số liệu và báo cáo

- [ ] **Chạy lại `run_ablation.py run` trên một máy không giảm xung**, để mọi dòng độ trễ trong mục 5.3 cùng điều kiện
      (số hiện có đo trên laptop 89 °C: rerank 1,1 s; máy bàn RTX 5070 Ti đo được 0,25 s, `runs/latency/latency.csv`).
- [ ] **Soát lại nhãn 50 câu lỗi** (`runs/eval/loi_50.csv`) do Claude gán, trước khi đưa vào báo cáo nộp.
- [ ] Sau khi Cường xong: thêm dòng 2 hop vào bảng 5.1, chạy lại phân tích lỗi để có nhóm "trích sai thực thể cầu nối",
      vẽ lại đồ thị.
- [ ] Thêm dòng FLAN-T5 cho cấu hình 2 hop vào bảng ở mục 5.4: `scripts/answer_questions.py --run runs/<cấu hình>.txt --device cuda`.
- [ ] Ghép mục 4.1 (Nguyên) và 4.4 (Cường), viết lại kết luận, rồi cập nhật `docs/SLIDE.md` theo số cuối.

## 3. Nguyên: dọn nhỏ

**Đã kiểm chứng:** run `bm25_tuned_vbyte` trùng từng byte với `bm25_tuned` (trừ cột tên run); kích thước 17,0 MB đúng.

- [ ] **Gộp tên cấu hình:** `bm25_tuned_vbyte` (`index.yaml`) và `bm25_vbyte` (`eval.yaml` của Vinh) là cùng một thứ.
      Thống nhất với Vinh giữ một tên.
- [ ] **Viết mục 4.1 của `BAO_CAO.md`** từ phần "Tóm tắt cho báo cáo chung" cuối `docs/INDEX.md`, và điền dòng
      "Nén delta + VByte" ở mục 5.3 (chạy `run_ablation.py run` sau khi gộp tên).

## 4. Cả nhóm

- [ ] Điền họ tên, mã số sinh viên, giảng viên hướng dẫn vào báo cáo.
- [ ] Chốt slide (`docs/SLIDE.md`, xuất PDF bằng extension Marp) và phân công người trình bày từng phần.
