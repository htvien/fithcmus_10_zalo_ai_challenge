test:
	python -m pytest -q
rules-eval:
	python -m datamate predict --split $(DM_DATA)/train --out out/rules --config configs/rules_only.yaml --biz biz_101 biz_105 biz_111 biz_118 biz_123 biz_124 --eval
notebooks:
	python scripts/make_notebooks.py
docker:
	docker build -f docker/Dockerfile -t datamate:latest .
