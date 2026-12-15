PYTHON ?= python3
SPIDER_OUTPUT ?= outputs/spider1-sql-v2

.PHONY: check test demo doctor sql-demo spider-extract spider-prepare spider
check:
	$(PYTHON) -m compileall -q src tests
	$(PYTHON) -m unittest discover -s tests -v

test:
	$(PYTHON) -m unittest discover -s tests -v

demo:
	PYTHONPATH=src $(PYTHON) -m domain_slm --config configs/sample.toml --output outputs/sample

doctor:
	PYTHONPATH=src $(PYTHON) -m domain_slm doctor

sql-demo:
	PYTHONPATH=src $(PYTHON) -m domain_slm prepare-sql --config configs/text2sql_sample.toml --output outputs/text2sql-sample

spider-extract:
	PYTHONPATH=src $(PYTHON) -m domain_slm extract-spider --config configs/spider1.toml

spider-prepare:
	PYTHONPATH=src $(PYTHON) -m domain_slm prepare-sql --config configs/spider1.toml --output $(SPIDER_OUTPUT)

spider:
	$(MAKE) spider-extract PYTHON="$(PYTHON)"
	$(MAKE) spider-prepare PYTHON="$(PYTHON)"
