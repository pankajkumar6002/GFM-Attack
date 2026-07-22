# Convenience targets. Model reproduction runs in per-model conda envs (see docs/REPRODUCE.md).
# The paper source is not part of this release, so there are no LaTeX targets here.
PY ?= python

.PHONY: test tables demo clean help

help:
	@echo "make test    - run attack/causal/defense unit tests (base env)"
	@echo "make tables  - regenerate {matrix,baselines}.tex from results/results.json"
	@echo "make demo    - run the end-to-end reference-GFM pipeline demo"

test:
	@for t in tests/test_*.py; do echo "== $$t"; $(PY) $$t || exit 1; done

tables:
	$(PY) scripts/build_matrix.py

demo:
	$(PY) scripts/demo_reference_pipeline.py

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
