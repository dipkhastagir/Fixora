PYTHON ?= python3

.PHONY: all build data experiments tables figures clean

all: data experiments tables figures

build:
	mkdir -p build
	g++ -O2 -std=c++17 src/fixora.cpp -o build/fixora

data:
	$(PYTHON) scripts/export_data.py

experiments:
	$(PYTHON) scripts/run_experiments.py

tables:
	$(PYTHON) scripts/make_tables.py

figures:
	$(PYTHON) scripts/make_figures.py

clean:
	rm -rf build
