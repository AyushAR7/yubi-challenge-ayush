.PHONY: run test all

run:
	PYTHONPATH=src python -m yubi_val.cli run --seed 42 --n 50000

test:
	PYTHONPATH=src pytest -q

all: test run
