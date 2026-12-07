PY ?= python
EPISODES ?= 300
CKPT ?= outputs/smolvla_sim/final
export MUJOCO_GL ?= egl

.PHONY: install test lint record train evaluate plot report all

install:
	$(PY) -m pip install -e ".[policy,plots,dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

record:      # ~10 min: scripted demonstrations into a LeRobotDataset
	$(PY) -m so101_lsim.record --episodes $(EPISODES)

train:       # ~65 min on an RTX 5090
	$(PY) -m so101_lsim.train --out outputs/smolvla_sim

evaluate:    # closed-loop success for every strategy and delay, seven processes on one GPU
	PY=$(PY) scripts/evaluate_parallel.sh $(CKPT)

plot:
	$(PY) -m so101_lsim.plots

report:
	$(PY) -m so101_lsim.report --write-readme

all: record train evaluate plot report
