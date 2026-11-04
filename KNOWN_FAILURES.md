# KNOWN_FAILURES — lỗi đã biết, bằng chứng, hướng sửa

Số đo đã chạy (tập train, 5 doanh nghiệp biz_101/102/103/118/124, **chỉ tầng luật**, trước các bản vá `rule_nlu` hôm nay):
phủ 219/514 câu (43%), **đúng 171 / sai 48 ⇒ chính xác 78%**, PA đóng góp 0.24. 295 câu `no_plan` (nhường LLM).
> Việc phải làm đầu tiên khi có GPU: chạy `notebooks/02` + `04` để có số đo cho các tầng LLM — **chưa có số nào cho LLM/SFT** vì môi trường dựng repo không có GPU/Internet tới HuggingFace. Các test dùng LLM giả (`ScriptedLLM`).

## A. Dữ liệu / Canon (nguồn sai số lớn nhất của tầng luật)
| # | Hiện tượng | Ví dụ (train) | Nguyên nhân nghi ngờ | Hướng sửa |
|---|---|---|---|---|
| A1 | Số đơn/doanh thu lệch nhiều | biz_102 "số đơn 3/2025": 1794 vs 5204; biz_102 doanh thu tháng 1/2026 trả 321M (gold là *trung bình* 178.911) | `order_id` bị tách/gộp sai khi file có ô trống nhóm-dòng (rulebook §8: ô trống = giống dòng đầu nhóm) hoặc dòng trùng xuất file | `schema/canon.py`: forward-fill theo nhóm đơn; kiểm tra `n_orders` so với README; thêm test trên biz_102 |
| A2 | Lệch nhỏ (≈0.1%) | biz_118 trung bình/đơn 1474524 vs 1473231; 3250 vs 3238 đơn | trùng dòng "cùng một đơn giống mọi ô" (§8) chưa khử hết; đơn trả hàng một phần | khử trùng theo (order_id + toàn bộ ô); kiểm trạng thái trả hàng theo phiếu trả |
| A3 | "Từ đầu năm" sai | biz_103 doanh thu năm nay 1,195M vs 775M/1,094M | `ytd` tính qua cả dữ liệu sau `as_of` hoặc gộp nhầm sheet năm | cắt `order_date <= as_of`; `__year` của sheet |
| A4 | cancel_rate=0 trong khi gold 1.81 | biz_118 | cột trạng thái không nhận ra (`status` toàn completed) vì nhãn trạng thái lạ | mở rộng `schema/status.py`; LLM-mapper cho nhãn lạ (chưa làm) |
| A5 | Top-k sai thứ tự/đơn vị | biz_102 top 5 hàng chạy nhất | `qty_base` thiếu → xếp theo `qty` (đơn vị lớn lẫn lẻ) | dựng `qty_base` từ bảng quy đổi README (§10) |
| A6 | `caps` chỉ ~77% doanh nghiệp có trường lõi | — | tagger theo từ khoá | `schema/llm_mapper.py` (TODO: LLM xác nhận ánh xạ cột; xem AGENT_PROMPTS §3) |

## B. NLU luật
* `OUT_OF_SCOPE` rất rộng (cố ý bảo thủ) ⇒ ~57% câu rơi xuống LLM. Đã vá hôm nay: avg/đơn (kể cả gõ sai "bình quaan mooix đơn"), ngưỡng số ("từ 170.000 đồng trở lên", "ít nhất 4 đơn") → nhường code-gen. Đo lại SAU vá trên 6 doanh nghiệp dev (biz_101/105/111/118/123/124, 631 câu, chỉ-luật, qua CLI `predict --eval`): **trả lời 152 câu, đúng 124 / sai 28 ⇒ precision 81.6%, PA = 0.152**; abstain 479. Theo type: number 65✓/16✗, percent 24✓/7✗, date 18✓/1✗, list 9✓/2✗, string 4✓/2✗, table 0 (chưa hỗ trợ), unanswerable 0/15 (chưa nhận diện). Đây là sàn của hệ thống; các tầng LLM phải nâng PA lên trên mức này.
* Chưa có intent: công nợ, tồn kho, giá vốn/lãi gộp, hết hạn (nhà thuốc), nhà cung cấp, ca sáng/chiều, kênh/thanh toán, khách hàng. Đây là các họ câu hỏi lớn nhất của train (xem phân bố: ~63% number, ~19% percent). Hiện chỉ code-gen xử lý ⇒ cần viết thêm helper trong `dm_env.py` + intent trong `engine/executor.py` (AGENT_PROMPTS §4).

## C. Code-gen / sandbox
* **fork + đa luồng**: `run_code` fork từ `ThreadPoolExecutor`; Python 3.12 cảnh báo (có thể deadlock hiếm). Giảm rủi ro bằng `workers` thấp hoặc chuyển sang pool tiến trình khởi tạo trước khi nạp vLLM. Chưa gặp deadlock trong test.
* **fork sau khi vLLM khởi tạo CUDA**: con không dùng CUDA nên thường ổn; nếu treo trên GPU Blackwell → dùng `forkserver` + nạp dữ liệu trong con (đổi `sandbox.py`).
* Sandbox chỉ allowlist import + gỡ `open/exec/eval`; KHÔNG phải sandbox bảo mật tuyệt đối (container offline + `/data` read-only là lớp chính).
* RAM: mỗi mẫu fork chia sẻ copy-on-write; doanh nghiệp 300k dòng × `workers=8` vẫn ổn trên 512GB; trên Kaggle (29GB) giảm `workers` ≤ 2.
* Prompt dài (schema card + rulebook + ví dụ ≈ 4–6k token); `max_model_len` 8192 trên T4. Few-shot dài bị cắt ở 900 ký tự code.

## D. Confidence / abstain
* Trọng số mặc định đặt tay (`DEFAULT_W`) — **chưa hiệu chỉnh**; chạy `training/calibrate.py` trước khi tin vào ngưỡng. Với chỉ-luật, mặc định cho p≈0.68 (≥0.6 ⇒ trả lời) tương ứng độ chính xác đo được 78%.
* Câu `unanswerable` (≈2.3% train): chỉ trả khi đồng thuận ≥ ~0.75; có thể bỏ lỡ một số câu đúng (mất 0, không mất điểm trừ).
* Ngưỡng tối ưu trên dev có thể không chuyển sang loại hình doanh nghiệp mới của private ⇒ đã cộng margin 0.03; cân nhắc thêm 0.05 nếu private khác phân phối.
* Hoà ở biên top-k: BTC đã loại các câu như vậy khỏi test; executor hiện `abstain` khi hoà (an toàn nhưng có thể mất điểm nếu dữ liệu thật hoà do làm tròn).

## E. Vận hành
* vLLM trên T4/P100: có thể không hỗ trợ (compute capability, bf16) → `colab_t4_hf.yaml`. Với 2×5090 cần CUDA ≥12.8; **Dockerfile dùng base image placeholder — phải đối chiếu với "Docker guideline" của BTC** và đã đánh dấu rõ.
* `models/` và `artifacts/` rỗng trong zip (chưa có trọng số/calibration) — Docker build sẽ lỗi cho tới khi hoàn tất notebook 04.
* rulebook khác nhau giữa các split (vd public_test có "Khách trung thành", "Giờ cao điểm", "Nhà cung cấp chính", báo cáo tiền mặt theo ca; bỏ "giá nhập bình quân"/"tồn theo đơn vị lớn"): `RulebookIndex` đọc lại theo split, nhưng **executor/dm_env chưa có helper riêng cho các luật mới này** → phụ thuộc code-gen.

## F. Giai đoạn 4: Chẩn đoán bản nộp R4 (_0.086) và Bản vá R5-Safe
1. **Lỗi Unanswerable suy đoán sai**: R4 phát sinh 68 unanswerable (trong đó 30 câu "không có thông tin nhóm hàng", 10 câu "nhóm khách", 10 câu "công nợ"). Bản vá: đưa chính sách unanswerable thận trọng S1 vào `dm_env.py` và `plausibility.py`, sửa few-shot mẫu, cắt giảm về đúng 14 câu (1.4%).
2. **Lỗi định dạng Table**: R4 có ô table chứa dictionary nội bộ `{"type":"number","value":0,"money":null}` ở câu `q_6172ede181a5`. Bản vá: sửa `_py_cell()` và `Answer.table()` unwrap primitive values 100%, bổ sung rule chặn trong `validate_submission.py`.
3. **Phương sai lớn ở Percent / String / List & Thời gian tuyệt đối**: 53% câu percent/string/list đổi đáp án giữa R3 và R4; 45% câu thời gian tuyệt đối đổi đáp án. Bản vá: chuẩn hoá biểu thức thời gian tất định F1 (`timeparse.py`, 100 test cases PASS 100%) và áp dụng Cổng đồng thuận cứng S2 (yêu cầu >= 3 nguồn hoặc >= 2 nguồn có tất định/code, nếu không đủ đồng thuận thì fallback `abstain`).

## H. Giai đoạn 5: Audit & Sửa Lỗi từ Log Kaggle (K1...K10)

| Mục | Mô tả lỗi | Trạng thái ban đầu | Bằng chứng từ Log | Bản vá đã thực hiện | Test hồi quy | Trạng thái hiện tại |
|---|---|---|---|---|---|---|
| **K1** | Sập ở `canon_key` với ứng viên table | PRESENT | Log A (2069s): `IndexError: list index out of range` ở `sorted(v["rows"], key=lambda r: str(r[0]))` khi `rows=[[]]` | 1. `canon_key` thành hàm toàn phần (total function), không bao giờ ném ngoại lệ.<br>2. `validate_answer` kiểm cấu trúc ứng viên ngay khi sinh ra.<br>3. Cô lập lỗi theo từng câu trong `pipeline.predict`, fallback `abstain` + `error:<Type>`, không dừng tiến trình. | `tests/test_canon_fix.py`, `tests/test_bad_candidate_fuzz.py` (1000 mẫu ngẫu nhiên dị thường) | **ABSENT (FIXED)** |
| **K2** | Notebook không fail-fast, đóng gói zip hỏng | PRESENT | Log A: Chỉ chạy 32/1000 dòng nhưng cell 7 vẫn tạo `submission.zip` 671 byte | 1. Cell 4B kiểm tra returncode của subprocess predict, fail ngay nếu != 0.<br>2. Cell 5 chạy `datamate check`, fail nếu không đạt 10 tiêu chuẩn.<br>3. Đổi tên thành `submission_INCOMPLETE.jsonl` nếu predict bị ngắt.<br>4. Cell 7 kiểm tra đúng 1000 dòng trước khi zip. | `tests/test_fail_fast_packaging.py` | **ABSENT (FIXED)** |
| **K3** | Sát trần 6h (19408s/19800s, dư 2%) và trôi thời gian | PRESENT | Log B: Chạy 19 408s, dư đúng 392s (2%), nguy cơ timeout cao | 1. Adaptive Budget Controller: nếu thời gian trôi >85% và còn >15% câu hỏi -> tự động hạ `n_samples=2, max_repair=0`.<br>2. Nếu >95% thời gian -> chuyển toàn bộ câu còn lại thành `abstain` (`timeout`).<br>3. Chuẩn hoá `abstain_reason` theo tập đóng.<br>4. Đảm bảo luôn đủ 100% câu hỏi (điền `not_run`). | `tests/test_fail_fast_packaging.py`, `tests/test_pipeline_mock.py` | **ABSENT (FIXED)** |
| **K4** | Chưa có cơ chế Replay offline không tốn LLM | PRESENT | Log A không thể replay lại các ứng viên trước khi crash | 1. `pipeline.predict` tự động xuất `cands.jsonl` độc lập.<br>2. CLI thêm lệnh `datamate replay --cands ...`.<br>3. Chạy lại `decide` trên 1000 câu trong < 2 giây, khớp byte 100%. | `tests/test_replay_determinism.py` | **ABSENT (FIXED)** |
| **K5** | SettingWithCopyWarning và rò rỉ trạng thái sandbox | PRESENT | Log A: Hàng trăm cảnh báo SettingWithCopyWarning từ `<llm-code>` | 1. Prompt codegen thêm Rule 11: dùng `.copy()`, không chained assignment.<br>2. Bắt cảnh báo và phạt xác suất trong calibrator.<br>3. DM nạp bản copy mới độc lập của DataFrame cho từng câu. | `tests/test_sandbox_isolation.py` | **ABSENT (FIXED)** |
| **K6** | Hồi quy type trên câu hỏi đếm (q_1341cdede99a) | PRESENT | R4 trả string 'Cà phê sữa (M)' cho câu hỏi đếm số mặt hàng | 1. `expected_types` nhận diện câu hỏi đếm (`co may`, `bao nhieu`, `dem`, `so luong`) -> ép chỉ thuộc `{"number"}`.<br>2. Plausibility Gate chặn ứng viên string/list trên câu hỏi đếm hoặc sửa thành ứng viên number đồng thuận. | `tests/test_type_guard_counting.py` | **ABSENT (FIXED)** |
| **K7** | CLI `check` chưa đồng bộ với `validate_submission.py` | PRESENT | `datamate check` chỉ kiểm tra sơ bộ, không đủ 10 tiêu chuẩn | Tích hợp trực tiếp `validate_submission` vào `cmd_check` của `cli.py`, trả exit code 0 nếu PASS và 1 nếu FAIL. | `scripts/smoke.py` (Bước 2) | **ABSENT (FIXED)** |
| **K8** | Thiếu metadata môi trường runtime | PRESENT | Log không ghi rõ thông số GPU, CUDA, vLLM | Ghi nhận `gpu_name`, `cuda_version`, `vllm_version`, `torch_version`, `dtype` vào `env_meta` của từng dòng log. | `datamate/llm/client.py` | **ABSENT (FIXED)** |
| **K9** | Cảnh báo làm loãng log Kaggle | PRESENT | Log A/B bị ngập bởi warning không cần thiết | Đặt `VLLM_LOGGING_LEVEL=ERROR`, `VLLM_USE_FLASHINFER_SAMPLER=0`. | `notebooks/00_kaggle_predict_submission.ipynb` | **ABSENT (FIXED)** |
| **K10**| Chưa có bảng theo dõi thí nghiệm và smoke test chuẩn | PRESENT | Không theo dõi tập trung các run R1-R4 và smoke test tự động | 1. Tạo `reports/runs.csv` ghi nhận đầy đủ tham số và kết quả các run.<br>2. Tạo `scripts/smoke.py` và `scripts/smoke.sh` chạy 7 bước tự động trong < 2 phút. | `scripts/smoke.py` (Toàn bộ 7 bước PASS trong 76.8s) | **ABSENT (FIXED)** |
| **K11**| Sập do đối tượng `Period` không serialize được JSON | PRESENT | Traceback dòng 229 `pipeline.py`: `TypeError: Object of type Period is not JSON serializable` khi ghi `cands.jsonl` | 1. Thêm `default=str` vào `json.dumps` tại dòng 229 `pipeline.py` và dòng 175, 181, 123 `cli.py`.<br>2. Bọc `cands_f.write` bằng try/except cô lập lỗi.<br>3. Bổ sung `_sanitize_log_val` trong `Candidate.log()` để chuyển mọi `Period`/`Timestamp` thành string trước khi log.<br>4. Thêm `__str__` vào `datamate.timeparse.Period` và hỗ trợ `Period` trong `_py`, `_py_cell`, `answer_from_obj`. | `tests/test_bad_candidate_fuzz.py::test_period_and_timestamp_json_serialization` | **ABSENT (FIXED)** |

