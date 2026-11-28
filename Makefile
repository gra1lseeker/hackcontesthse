PYTHON ?= python3
DATA ?= data/benchmark.jsonl
OUT ?= work
TESTLIB ?= tools/testlib.h
GEMINI_MODEL ?= gemini-4-carbon
GEMINI_CALLS ?= 16
TRAIN_CALLS ?= 16
TESTS ?= 32
SECONDS_PER_PAIR ?= 90
ROUNDS ?= 2

.PHONY: offline quality teacher qwen check

offline:
	$(PYTHON) -m antitest pipeline "$(DATA)" --out "$(OUT)/offline" --tests 16 --shrink-steps 3 --testlib "$(TESTLIB)"

teacher:
	$(PYTHON) -m antitest gemini-teacher "$(DATA)" --model "$(GEMINI_MODEL)" --max-calls "$(GEMINI_CALLS)" --out "$(OUT)/teacher.jsonl" --testlib "$(TESTLIB)"

qwen:
	$(PYTHON) -m antitest pipeline "$(DATA)" --mode qwen --out "$(OUT)/qwen" --tests "$(TESTS)" --seconds "$(SECONDS_PER_PAIR)" --train-calls "$(TRAIN_CALLS)" --rounds "$(ROUNDS)" --testlib "$(TESTLIB)"

quality:
	@$(PYTHON) -c "import os,sys; from antitest.hse import token; sys.exit(0 if token(None) and (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')) else 'Set TEAM_API_KEY (or HACK_TOKEN) and GEMINI_API_KEY first')"
	$(MAKE) teacher
	$(PYTHON) -m antitest pipeline "$(DATA)" --mode qwen --teacher "$(OUT)/teacher.jsonl" --out "$(OUT)/quality" --tests "$(TESTS)" --seconds "$(SECONDS_PER_PAIR)" --train-calls "$(TRAIN_CALLS)" --rounds "$(ROUNDS)" --testlib "$(TESTLIB)"

check:
	$(PYTHON) -m antitest doctor
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m unittest discover -s tools/cf-hacks -v

.PHONY: smoke unit
unit:
	$(PYTHON) -m unittest discover -s tests -p 'test_portfolio.py' -v

smoke:
	$(PYTHON) -m antitest solve examples/single/statement.md examples/single/wrong.py --reference examples/single/reference.py --domain examples/single/domain.json --comparison tokens --offline --trusted-only --out "$(OUT)/smoke"
