# AGENT_PROMPTS — prompt giao việc cho coding-agent (Claude Code / Cursor / Codex) để hoàn thiện & nâng cấp DataMate

Cách dùng: dán **PROMPT 0 (master)** làm system/memory của agent một lần, sau đó giao từng prompt 1–10 (mỗi lần một cái, theo thứ tự ưu tiên).
Mỗi prompt có: bối cảnh → việc cần làm → ràng buộc → **tiêu chí nghiệm thu đo được** → lệnh kiểm tra. Agent KHÔNG được báo "xong" nếu chưa chạy các lệnh kiểm tra.

---
## PROMPT 0 — Master (dán một lần)
```
Bạn là kỹ sư ML/agent senior. Repo `datamate/` giải bài ZALO AI Challenge 2026 "DataMate": hỏi-đáp tiếng Việt trên dữ liệu bảng (xlsx/csv/sqlite)
của tiệm nhỏ. Đầu vào: gói dữ liệu 1 doanh nghiệp + câu hỏi + as_of_date + rulebook.md + calendar.csv. Đầu ra: submission.jsonl.
CHẤM ĐIỂM: đúng +1, sai −1, abstain/thiếu 0. Mọi câu trả lời cho câu unanswerable đều sai. => Ưu tiên PRECISION; chỉ trả lời khi P(đúng) > 0.5.
Kiểu đáp án & khớp: number (tiền nguyên VND; khác làm tròn 2 số lẻ), percent (12.4, không %), string (chuẩn hoá NFC/lower/bỏ ký tự đặc biệt, GIỮ dấu; chấp nhận mọi cách viết trong dữ liệu + mã),
date (YYYY-MM-DD hoặc YYYY-MM), boolean, list (có thứ tự), table ({"columns","rows"}), unanswerable, abstain.

RÀNG BUỘC CỨNG (vi phạm = loại):
 R1 Suy luận OFFLINE trong Docker, không API ngoài, không tải mạng. R2 Tổng tham số mọi model ≤ 15B (MoE tính đủ), weights công bố trước 2026-10-01; khai báo trong README.
 R3 Không hard-code đáp án hay logic theo question_id/business_id. R4 Không dùng public/private test để huấn luyện, few-shot hay "thu thập đáp án".
 R5 Rulebook khác nhau giữa các split: LUÔN đọc rulebook của split đang chạy (xem rulebook public_test vs train: có luật mới như "khách trung thành", "giờ cao điểm", "nhà cung cấp chính").
 R6 Toàn bộ private test phải chạy ≤ 6h trên 2×RTX 5090 (gồm nạp model). R7 Tái lập: |PA(nộp) − PA(chạy lại)| ≤ 0.03 => tất định (seed, T=0 cho mẫu đầu).
 R8 Dữ liệu mount read-only; ghi tạm ra /tmp. R9 Log từng câu vào /result/logs/ (id, đáp án, thời gian, code/ứng viên).

KIẾN TRÚC (đọc README.md): ingest→Canon; (A) NLU luật→QueryPlan→executor tất định; (B) NLU LLM→QueryPlan; (C) LLM sinh pandas trên `dm` (qa/dm_env.py)
→ sandbox; bỏ phiếu → qa/confidence.py → đáp án|unanswerable|abstain. Prompt nằm TẬP TRUNG ở datamate/qa/prompts.py.
Dev loop: `python -m datamate predict --split <train> --biz <dev biz> --config <cfg> --eval`; log lỗi ở <out>/logs/questions.jsonl.
Doanh nghiệp GIỮ-OUT (dev) để đo tổng quát: biz_101, 105, 111, 118, 123, 124 (mỗi họ bố cục file một đại diện). KHÔNG huấn luyện/few-shot bằng chúng khi đo.

QUY TRÌNH LÀM VIỆC: (1) đọc KNOWN_FAILURES.md; (2) đo baseline trước khi sửa; (3) sửa nhỏ, có test; (4) đo lại, báo bảng trước/sau (PA, độ phủ, precision theo type);
(5) cập nhật KNOWN_FAILURES.md; (6) `python -m pytest -q` phải xanh. Không refactor ngoài phạm vi. Mọi quyết định "thêm luật" phải trích dẫn mục rulebook.
Khi không chắc một quy tắc nghiệp vụ: dựa vào rulebook + đáp án train (answers.jsonl) để suy ngược, KHÔNG đoán.
```

---
## PROMPT 1 — Củng cố ingest/Canon (nguồn sai số lớn nhất của tầng luật)
```
Mục tiêu: sửa các lỗi dữ liệu A1–A6 trong KNOWN_FAILURES.md để tầng luật đạt precision ≥ 95% trên các câu doanh thu/số đơn/trung bình/hủy/top-k.
Bối cảnh: datamate/ingest/{loaders,clean}.py, datamate/schema/{canon,tagger,status,readme}.py. Rulebook §8: ô trống ở dòng sau của cùng nhóm = giống dòng đầu nhóm (khách,
ghi chú, trạng thái áp cho mọi dòng của đơn); hai dòng GIỐNG MỌI Ô của cùng một đơn = lỗi xuất file (tính 1 lần); ngày không ghi năm lấy năm của sheet.
Việc làm:
 1. Viết `scripts/diag_canon.py`: với mỗi doanh nghiệp train, so sánh n_orders/doanh thu theo tháng của Canon với gold (suy từ các câu revenue/order_count trong answers.jsonl)
    và in bảng lệch. Bắt đầu với biz_102 (1794 vs 5204 đơn tháng 3/2025), biz_103 (ytd), biz_118 (lệch 0.1%).
 2. Sửa Canon: forward-fill nhóm đơn, khử trùng dòng theo (order_id + mọi ô), trạng thái trả hàng theo phiếu trả, `qty_base` từ bảng quy đổi README/§10.
 3. Mỗi lỗi sửa kèm 1 test hồi quy nhỏ (tạo fixture tổng hợp tái hiện lỗi trong tests/).
Nghiệm thu: scripts/diag_canon.py báo ≥ 95% (doanh nghiệp×tháng) khớp gold; `eval_rule_baseline.py` precision ≥ 0.95 trên 5 biz mẫu (hiện 0.78); pytest xanh.
Cấm: sửa theo business_id. Mọi quy tắc phải tổng quát theo cấu trúc bảng/README.
```

---
## PROMPT 2 — Vòng cải tiến prompt code-gen bằng phân tích lỗi (error-analysis loop)
```
Mục tiêu: tăng PA trên dev-biz bằng cách cải tiến datamate/qa/prompts.py (SYSTEM_CODEGEN, DM_API_DOC, cách đưa few-shot/rulebook/gợi ý thời gian).
Quy trình lặp (tối đa 5 vòng, mỗi vòng ghi lại bảng số):
 a. Chạy `python -m datamate predict --split <train> --biz biz_101 biz_105 biz_111 biz_118 biz_123 biz_124 --config configs/<cfg>.yaml --eval --limit 300`.
 b. Phân loại 40 câu sai/abstain đầu theo nguyên nhân: (1) hiểu sai câu hỏi/viết tắt, (2) sai kỳ thời gian, (3) sai rulebook (đơn hợp lệ, đơn vị cơ bản…), (4) sai cột/bảng,
    (5) lỗi cú pháp/API `dm`, (6) sai type/format đáp án, (7) lẽ ra unanswerable, (8) tie-break.
 c. Với nhóm lớn nhất: thêm quy tắc NGẮN vào SYSTEM_CODEGEN hoặc helper vào `dm` (ưu tiên helper — giảm token & lỗi hơn là thêm chữ vào prompt), hoặc cải thiện truy hồi few-shot.
 d. Đo lại; nếu PA không tăng hoặc nhóm khác xấu đi → hoàn tác.
Ràng buộc: giữ phần dùng chung theo doanh nghiệp (system + thẻ schema) ĐỨNG TRƯỚC để vLLM prefix-caching hiệu quả; prompt tổng ≤ 6k token; không nhét đáp án/ID cụ thể.
Nghiệm thu: bảng trước/sau + 5 ví dụ trước/sau; PA dev tăng ≥ +0.05 hoặc giải thích vì sao không thể.
```

---
## PROMPT 3 — `schema/llm_mapper.py`: LLM xác nhận ánh xạ cột & nhãn trạng thái cho doanh nghiệp lạ
```
Bối cảnh: tagger.py ánh xạ cột→trường chuẩn bằng từ khoá (≈77% doanh nghiệp đủ trường lõi). Private có loại hình mới (không có trong train/public) ⇒ cần LLM bổ sung.
Việc làm: tạo `datamate/schema/llm_mapper.py`: cho mỗi doanh nghiệp, với các bảng chưa gán đủ trường lõi (order_id, order_date, item_name, qty, line_amount, status, customer…)
đưa vào prompt: README + header + 5 dòng mẫu + các giá trị khác nhau của cột nghi là trạng thái; yêu cầu JSON (guided) {"field": "tên cột", ...} và {"nhãn": "completed|cancelled|returned|delivering"}.
Kiểm chứng tất định: mỗi ánh xạ LLM phải qua `_value_ok` (kiểu giá trị) trước khi nhận; xung đột với tagger → giữ tagger nếu điểm cao.
Cache kết quả theo (hash cấu trúc bảng) để chạy lại tái lập. Nối vào build_canon (cờ cấu hình `use_llm_mapper`).
Nghiệm thu: số doanh nghiệp train có đủ trường lõi tăng từ ~77% lên ≥ 95%; không làm giảm precision các doanh nghiệp đang đúng (so bảng trước/sau); test với LLM giả.
```

---
## PROMPT 4 — Mở rộng helper `dm` & intent tất định theo họ câu hỏi (theo rulebook)
```
Mục tiêu: giảm phụ thuộc code-gen tự do ở các họ câu hỏi lớn bằng helper đúng-rulebook. Làm lần lượt từng họ, mỗi họ xong mới sang họ sau.
Họ (kèm mục rulebook train/public_test): (1) công nợ & tuổi nợ §4; (2) kho/tồn/giá trị tồn/hết hàng/ế §5; (3) giá vốn–lãi gộp–lãi ròng §5; (4) nhập hàng, nhà cung cấp, giá nhập bình quân §5;
(5) khách hàng (xác định khách §3, nhóm khách §1, "khách trung thành/sộp/hay đổi ý" ở rulebook public_test); (6) nhà thuốc §6 (kê đơn, hoạt chất, lô hết hạn); (7) VLXD giao nhiều đợt;
(8) ca sáng/chiều, giờ cao điểm, ngày đắt khách, trung bình mỗi ngày thứ X; (9) so sánh/tăng giá §5.
Với mỗi họ: (a) lọc các câu train thuộc họ (grep question + answers.jsonl), (b) viết helper trong dm_env.py (vd `dm.debt_at(date)`, `dm.stock_at(date)`, `dm.cost_of(lines)`),
(c) cập nhật DM_API_DOC (ngắn!), (d) thêm vào INTENT_DOC/executor nếu câu hỏi đủ cố định, (e) đo độ chính xác họ đó bằng RFT/`--eval`.
Ràng buộc: helper phải đọc `dm.caps` và trả unanswerable khi thiếu thông tin (rulebook §7); làm đúng thứ tự tie-break (§9).
Nghiệm thu: mỗi họ có ≥ 8 test (fixture tổng hợp) + precision ≥ 90% trên các câu train của họ; báo bảng độ phủ/precision theo họ.
```

---
## PROMPT 5 — Confidence, abstain và tự-kiểm-chứng
```
Mục tiêu: tối đa hoá PA = (đúng − sai)/N bằng cách chọn đúng câu để bỏ trống.
Việc làm:
 1. Chạy training/calibrate.py trên dev-biz; vẽ đường PA theo ngưỡng; kiểm tra hiệu chỉnh (reliability: p dự đoán vs tỉ lệ đúng theo thùng 0.1).
 2. Thêm đặc trưng (đo giá trị từng cái bằng ablation): độ dài/độ phức tạp code, số bảng thô được dùng, log-prob trung bình của mẫu tham lam, có dùng dm.valid hay không,
    khoảng cách dữ liệu–kỳ (kỳ nằm sát biên dữ liệu), loại câu hỏi (regex họ), số lần repair.
 3. Self-verification: một lượt LLM nhận (câu hỏi, đáp án, code) và trả JSON {"consistent": bool, "issue": "..."}; dùng làm đặc trưng, KHÔNG làm nguồn đáp án.
 4. Nối `build_answerability_messages` (prompts.py) như nguồn phiếu cho unanswerable; đo precision/recall riêng cho unanswerable (≈2.3% câu).
 5. Ngưỡng theo type (vd list/table khó hơn number).
Ràng buộc: mọi đặc trưng phải có trong log; tránh rò rỉ (fit trên dev-biz, đo trên biz khác — dùng leave-biz-out CV).
Nghiệm thu: PA dev (leave-biz-out) ≥ PA ngưỡng cố định 0.6 + 0.02; Brier score giảm; báo cáo bảng ablation.
```

---
## PROMPT 6 — Vòng huấn luyện RFT → SFT lặp (Kaggle)
```
Mục tiêu: nâng tỉ lệ chương trình đúng trên doanh nghiệp CHƯA THẤY.
Quy trình: notebook 02 (RFT vòng 1, model gốc) → 03 (SFT lora_r1) → 02 vòng 2 chỉ trên câu chưa pass với `--lora lora_r1 --fewshot fewshot_r1.jsonl` → 03 (SFT lora_r2 trên verified r1+r2)
→ 04 (merge, calibrate, PA). Mỗi vòng ghi: số câu có ≥1 chương trình đúng theo type, eval_loss trên dev-biz, PA dev.
Việc agent cần làm: (a) cân bằng dữ liệu SFT (giới hạn ≤ 3 ví dụ/khuôn câu/doanh nghiệp, tăng trọng số khuôn hiếm, thêm ví dụ unanswerable từ câu gold=null có code `dm.unanswerable`),
(b) dọn: loại chương trình đúng "do ngẫu nhiên" (đáp án trùng nhưng logic sai) bằng kiểm tra chéo: chương trình phải đúng trên ≥ 1 câu cùng khuôn ở doanh nghiệp khác,
(c) thêm tăng cường: diễn đạt lại câu hỏi (viết tắt, không dấu, lỗi chính tả) bằng quy tắc tất định (không cần LLM) — giữ nguyên code đích,
(d) kiểm tra rò rỉ: dev-biz không xuất hiện trong verified/few-shot/SFT.
Ràng buộc tài nguyên Kaggle: T4 fp16 (không bf16), 29GB RAM, phiên ≤ 12h ⇒ script phải resume được (rft_sample đã có), lưu checkpoint theo epoch.
Nghiệm thu: PA dev vòng k+1 > vòng k; không giảm ở nhóm nào > 3 điểm; adapter + số liệu được ghi vào docs/EXPERIMENTS.md.
```

---
## PROMPT 7 — Đóng gói Docker, tốc độ & tái lập
```
Mục tiêu: image chạy offline trên 2×RTX 5090, ≤ 6h cho toàn bộ private test (số câu ước 1000–3000; doanh nghiệp tới ~300k dòng).
Việc làm: (1) đối chiếu Dockerfile với "Docker guideline" (base image, CUDA ≥ 12.8, torch/vLLM tương thích Blackwell) — sửa ARG BASE_IMAGE; (2) chạy `docker run --network none` trên public_test, đo thời gian theo doanh nghiệp
và ngoại suy cho private (kể cả nạp model); (3) tối ưu: batch toàn doanh nghiệp, prefix-caching (schema card đứng trước), data-parallel 2 GPU thay TP=2 nếu nhanh hơn, giảm n_samples cho câu dễ (khi rule+plan đồng thuận → bỏ code-gen),
cache Canon theo doanh nghiệp, đa tiến trình thực thi code; (4) kiểm tra tái lập: chạy 2 lần, |ΔPA| ≤ 0.03; (5) kiểm tra time_budget_s cắt đúng và submission ghi tăng dần; (6) /result/logs đủ trường (id, đáp án, thời gian, code, output).
Ràng buộc: không mạng; không ghi vào /data; kiểm `python -m datamate params models/datamate-sft` ≤ 15e9.
Nghiệm thu: báo cáo thời gian (p50/p95 mỗi câu, tổng), PA public lặp 2 lần, checksum image, hướng dẫn nộp trong docker/build_and_test.md.
```

---
## PROMPT 8 — Câu `unanswerable` (rulebook §7)
```
Mục tiêu: nhận diện chính xác ~2.3% câu cần trả unanswerable mà KHÔNG làm sai các câu trả lời được (trả lời một câu unanswerable = −1; unanswerable sai cho câu thường = −1).
Quy tắc: (a) thông tin không có trong file thì không suy từ cột khác (trừ khi rulebook ghi cách lấy); (b) KHÔNG có dữ liệu ≠ 0: kỳ nằm HOÀN TOÀN ngoài khoảng dữ liệu hoặc shop không ghi loại thông tin → unanswerable;
(c) kỳ chỉ một phần trong dữ liệu → tính phần có dữ liệu.
Việc làm: (1) thống kê 70 câu unanswerable của train theo nguyên nhân (thiếu giá vốn / thiếu cột / kỳ ngoài dữ liệu / nhóm không tồn tại…); (2) cải thiện `Canon.caps` và `dm.covered`; (3) thêm kiểm tra tất định trước LLM: kỳ ngoài dữ liệu, thông tin yêu cầu (giá vốn, nhân viên, kênh, khách…)
không có cột tương ứng; (4) nối answerability check vào pipeline làm phiếu có trọng số; (5) đo precision/recall.
Nghiệm thu: precision unanswerable ≥ 90%, recall ≥ 50% trên train leave-biz-out; không làm giảm PA các câu còn lại.
```

---
## PROMPT 9 — Khác biệt rulebook giữa train và public_test (và private)
```
Mục tiêu: pipeline "đọc và áp dụng rulebook của split đang chạy", không phụ thuộc bản train.
Việc làm: (1) `diff train/rulebook.md public_test/rulebook.md` → danh sách luật mới/sửa/bỏ (vd khách trung thành = nhiều NGÀY có mua nhất; khách sộp = TB đơn cao nhất, chỉ khách ≥ 3 đơn; giờ cao điểm = giờ bắt đầu khung 1 giờ, type number;
nhà cung cấp chính = nhiều PHIẾU nhập nhất; báo cáo tiền mặt theo ca tính theo giờ thu tiền, gồm cả trả nợ; đơn trả hàng sau kỳ vẫn bị loại khỏi doanh thu kỳ đặt; "trung bình mỗi ngày thứ X" chia cho số ngày thứ X trong kỳ);
(2) mỗi luật mới → helper `dm` + dòng trong DM_API_DOC có điều kiện (chỉ nhét luật xuất hiện trong rulebook split) hoặc để RulebookIndex truy hồi; (3) test: câu hỏi mẫu tổng hợp cho từng luật;
(4) cơ chế chung: parse rulebook thành các dòng luật có id ổn định, so sánh phiên bản để cảnh báo khi gặp luật chưa có helper (log WARNING, tăng ngưỡng abstain cho câu chạm luật đó).
Nghiệm thu: không dòng luật nào của rulebook public_test bị bỏ sót (bảng ánh xạ luật→helper/test); PA public_test (leaderboard) không thấp hơn dev train quá 0.05.
```

---
## PROMPT 10 — Harness hồi quy & báo cáo
```
Mục tiêu: mọi thay đổi đều đo được. Tạo `scripts/regress.py`: chạy pipeline (cấu hình nhỏ, n_samples=2) trên 150 câu cố định/dev-biz (seed cố định), xuất bảng PA/độ phủ/precision theo type & theo doanh nghiệp,
so với `docs/baseline.json`; thất bại (exit 1) nếu PA giảm > 0.02 hoặc xuất hiện câu sai mới ở nhóm đã đúng. Lưu mọi thí nghiệm vào docs/EXPERIMENTS.md (ngày, thay đổi, số trước/sau).
Nghiệm thu: chạy < 15 phút trên Colab T4; có trong CI (pytest + regress rules-only).
```
