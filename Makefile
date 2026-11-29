PYTHON ?= python3
DATA ?= data/benchmark.jsonl
OUT ?= work
TESTLIB ?= tools/testlib.h
TRAIN_CALLS ?= 16
TESTS ?= 32
SECONDS_PER_PAIR ?= 90
ROUNDS ?= 2

.PHONY: offline qwen check

offline:
	$(PYTHON) -m antitest pipeline "$(DATA)" --out "$(OUT)/offline" --tests 16 --shrink-steps 3 --testlib "$(TESTLIB)"

qwen:
	$(PYTHON) -m antitest pipeline "$(DATA)" --mode qwen --out "$(OUT)/qwen" --tests "$(TESTS)" --seconds "$(SECONDS_PER_PAIR)" --train-calls "$(TRAIN_CALLS)" --rounds "$(ROUNDS)" --testlib "$(TESTLIB)"

check:
	$(PYTHON) -m antitest doctor
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m unittest discover -s tools/cf-hacks -v

.PHONY: smoke unit
unit:
	$(PYTHON) -m unittest discover -s tests -p 'test_portfolio.py' -v

smoke:
	$(PYTHON) -m antitest solve examples/single/statement.md examples/single/wrong.py --reference examples/single/reference.py --domain examples/single/domain.json --comparison tokens --offline --trusted-only --out "$(OUT)/smoke"
