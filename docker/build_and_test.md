# Build & kiểm thử Docker

```bash
# 0) đặt model đã merge vào ./models/datamate-sft  và artifacts/{fewshot.jsonl,calibration.json}
python -m datamate params models/datamate-sft            # phải: ok=true, total <= 15e9
docker build -f docker/Dockerfile -t datamate:latest .
# 1) chạy thử OFFLINE trên public_test (giống BTC):
docker run --rm --gpus all --network none -v $PWD/public_test:/data:ro -v $PWD/out:/result datamate:latest
python -m datamate check --pred out/submission.jsonl --split public_test
# 2) Gửi: docker save datamate:latest | gzip > datamate.tar.gz ; sha256sum datamate.tar.gz
```
Kiểm tra bắt buộc trước khi nộp: (a) chạy với `--network none`; (b) thời gian < 6h trên 2×5090 (đo trên public_test × tỉ lệ kích thước);
(c) chạy 2 lần, chênh PA ≤ 0.03 (tính tái lập; vLLM đã seed=0, mẫu đầu T=0).
