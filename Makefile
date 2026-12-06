.PHONY: test demo eval lint

test:
	PYTHONPATH=src python3 -m pytest

demo:
	PYTHONPATH=src python3 examples/demo.py

eval:
	PYTHONPATH=src python3 examples/eval_demo.py

lint:
	ruff check src tests examples
