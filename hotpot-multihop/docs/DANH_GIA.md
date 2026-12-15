# Đánh giá & demo [M5 – Vinh]

> Tổng quan dự án: [README](../README.md). Quy ước chung: [HUONG_DAN_THANH_VIEN.md](HUONG_DAN_THANH_VIEN.md).
> Bản nháp báo cáo: [BAO_CAO.md](BAO_CAO.md).

Một harness duy nhất chấm mọi cấu hình: truy xuất → chỉ số IR → dẫn chứng → câu trả lời → phân tích lỗi → đồ thị.
Mọi bảng trong `runs/eval/` đều sinh từ script, không gõ tay.

## Chạy

```bash
uv sync --extra dense --extra plot

uv run python scripts/run_ablation.py run --device cuda     # mọi cấu hình trên 7405 câu dev; bỏ qua cấu hình đã chạy đủ
uv run python scripts/run_ablation.py index-cost            # kích thước, thời gian dựng chỉ mục (trục 3)
uv run python scripts/run_ablation.py report                # bảng kết quả + so sánh cặp
uv run python scripts/evaluate_answers.py tune-evidence     # dò cách chọn câu dẫn chứng trên train
uv run python scripts/evaluate_answers.py evidence          # Supporting-Fact F1 trên toàn dev
uv run python scripts/plot_results.py                       # đồ thị -> docs/hinh/

uv run python scripts/demo.py                               # trang demo: http://127.0.0.1:8000
```

`--device cuda` chỉ áp cho bước dense và rerank, không cần sửa `dense.yaml`. Không có GPU thì bỏ cờ này đi,
nhưng rerank trên CPU sẽ mất nhiều giờ. Thử nhanh: thêm `--limit 100 --out-dir <thư mục tạm>`.

### Chấm câu trả lời (EM, F1)

```bash
uv run python scripts/evaluate_answers.py export --work-dir lo --manifest lo.json   # ghi prompt, KHÔNG có đáp án
# đưa từng file lo/*.prompt.txt cho một LLM, lưu câu trả lời vào lo/*.answer.tsv
uv run python scripts/evaluate_answers.py score  --work-dir lo --manifest lo.json
uv run python scripts/error_analysis.py sample      # lấy 50 câu sai, gán nhãn tự động
uv run python scripts/error_analysis.py summarize   # sau khi đọc tay, điền cột nhan_tay trong loi_50.csv
```

## Cắm phần của Cường (M4) và Nguyên (M1) vào

Không phải sửa code. Cấu hình chưa có được giữ trong bảng với trạng thái "chưa có".

- **M4.** Merge xong, nếu tên cấu hình khác `hybrid_2hop` / `hybrid_2hop_rerank` thì sửa hai dòng đó trong
  `ablation.systems` (`config/parts/eval.yaml`), rồi chạy lại `run` và `report`. Điền `HopTrace.bridge_entities`
  thì phân tích lỗi mới tách được nhóm "trích sai thực thể cầu nối", và demo mới hiện được bảng từng hop.
- **M1.** Khai báo chỉ mục `stem_vbyte` trong `config/parts/index.yaml`, dựng chỉ mục, rồi chạy `run`, `index-cost`,
  `report`. Bảng dùng cấu hình `bm25_tuned_vbyte` của M1 (`config/parts/index.yaml`).

## Các độ đo

| Độ đo | Ý nghĩa |
|---|---|
| P@5, R@10, R@100, MAP, nDCG@10, MRR | Tính bằng `pytrec_eval` ở mức đoạn. Câu thiếu trong run tính 0 điểm. |
| AllGold@k | Tỉ lệ câu có **đủ cả 2** đoạn vàng trong top-k. R@k = 0.5 trông như "được một nửa", nhưng thiếu một đoạn thì câu hỏi đa bước vẫn không trả lời được. |
| Hop1@k, Hop2@k | Đoạn hop 1 / hop 2 có trong top-k không. Chỉ tính 5631 câu bridge xác định được hop 2 (`identify_hop2`). |
| SP-F1 | F1 trên tập (title, số thứ tự câu) so với `supporting_facts`. |
| EM, F1, Joint-F1 | Đúng quy tắc của script chấm chính thức HotpotQA (`src/hmr/eval/answer.py`). |
| Độ trễ p50, p95 | Đo từng câu một, sau 20 câu chạy nháp. |

So sánh cặp: hiệu trung bình theo từng câu hỏi, khoảng tin cậy 95% bằng bootstrap 10 000 lần, p-value bằng kiểm định
hoán vị đổi dấu. Kết quả ở `runs/eval/so_sanh.csv`. Mỗi cấu hình được so với cấu hình `vs` đứng trước; muốn so thêm một
cặp ngoài chuỗi đó, khai báo `[trước, sau]` trong `ablation.extra_pairs` (hiện có: lai + rerank 1 hop so với 2 hop + rerank).

## File

| File | Nội dung |
|---|---|
| `src/hmr/eval/` | `metrics.py` (thêm `all_gold_at_k`), `hops.py`, `answer.py`, `evidence.py`, `reader.py`, `significance.py`, `efficiency.py`, `errors.py`, `ablation.py`, `demo.py` + `demo.html` |
| `scripts/` | `run_ablation.py`, `evaluate_answers.py`, `error_analysis.py`, `plot_results.py`, `demo.py` |
| `config/parts/eval.yaml` | Danh sách cấu hình ablation, tham số chọn dẫn chứng, mẫu câu hỏi, demo |
| `runs/eval/bang_ket_qua.md` | Mọi bảng của ba trục, dán được vào báo cáo |
| `runs/eval/ket_qua.csv`, `so_sanh.csv`, `do_phu_theo_k.csv`, `chi_phi_chi_muc.csv` | Số liệu gốc |
| `runs/eval/tran_da_buoc.csv` | Dư địa cho M4: số lần trượt hop 2 mà đoạn hop 1 đã lấy được và có nhắc tên đoạn cần tìm |
| `runs/eval/dan_chung*.csv`, `tra_loi.csv`, `cau_tra_loi.csv` | Dẫn chứng, câu trả lời (tổng hợp và từng câu) |
| `runs/eval/loi_50.csv`, `loi_50_ho_so.md`, `loi_tong_hop.csv` | Phân tích lỗi |
| `runs/eval/moi_truong.json` | Máy, thiết bị, tham số của từng lần chạy |

## Demo

Trang một ô nhập, có danh sách chọn cấu hình. Kết quả gồm danh sách đoạn văn kèm điểm, từ khớp được tô nền
(so sau khi rút gốc từ), câu dẫn chứng gạch chân, và bảng từng hop. Câu hỏi có trong tập dev thì trang đánh dấu đoạn
vàng và báo đoạn vàng nào không lấy được. Đổi cấu hình với cùng câu hỏi thì mỗi đoạn hiện thêm thứ hạng ở cấu hình
trước.

Phần câu trả lời mặc định tắt. Muốn bật, đặt `reader.base_url` và `reader.model` trong `eval.yaml` trỏ tới một endpoint
kiểu OpenAI (vd. Ollama ở `http://localhost:11434/v1`). Khoá API để trong biến môi trường, khai báo **tên** biến ở
`reader.api_key_env`.

## Lưu ý khi đọc số liệu

- **Độ trễ chỉ so được trong cùng một bảng.** Máy đo ở đây chậm hơn máy của Việt và Khiêm, nên số tuyệt đối khác
  `CHI_TIET.md` và `DENSE.md`; các độ đo chất lượng thì trùng khớp (lệch tối đa 0.0001 ở rerank do số thực trên GPU). Dense và
  rerank chạy trên GPU, BM25 chạy trên CPU. GPU laptop chạm 89 °C khi chạy rerank nên độ trễ rerank cao hơn bình thường.
- **Số liệu dense, lai, rerank chạy trên code M3 ở commit `de1d8e7`**, đúng bản đã merge vào `main` (PR #3).
- **Nhãn 50 câu lỗi do Claude gán, Hoàng Đức Cường soát lại** (cột `nhan_tay`, `ghi_chu` trong `loi_50.csv`). Mẫu chỉ có 50
  câu nên các tỉ lệ chỉ mang tính chỉ báo.
- **EM/F1 chỉ chấm trên mẫu 200 câu dev** (seed 42, dùng chung cho mọi cấu hình), vì chấm cả 7405 câu quá tốn. Khoảng tin
  cậy vì vậy rộng hơn các độ đo truy xuất.
- **LLM trả lời là Claude Haiku, chạy qua sub-agent của Claude Code**, mỗi lô 50 câu, chỉ được đọc file prompt. Đây không
  phải mỗi câu một lời gọi API riêng, nên chạy lại có thể lệch vài câu. Câu trả lời gốc lưu ở `cau_tra_loi.csv` nên bước
  chấm luôn lặp lại được.
- **EM chấm quá chặt**: ngay cả khi được đưa đúng 2 đoạn vàng, EM chỉ đạt 0.60 trong khi F1 đạt 0.77, phần lớn do khác cách
  viết ("40" so với "40 members"). Nên đọc F1.
