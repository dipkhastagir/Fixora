# Fixora

**Integer-Only On-Device Neural Network Training in C++ with Occupancy-Guided Shift Control**

Fixora is a dependency free C++ trainer for microcontrollers without a floating point unit. The forward pass, backpropagation and weight updates all run on integers, and every weight is stored in 8 bits. On top of stochastic shift rounding, Fixora adds an **Occupancy-Guided Shift Controller (OGSC)** that watches how many attempted updates actually move a weight and tunes each layer's learning rate shift by itself, using only counters, comparisons and shifts.

Presented as an extended abstract at the IEEE CS BDC Symposium 2026, IEEE Computer Society Bangladesh Chapter.

![Fixora training loop](results/figures/fig1_fixora_pipeline.png)

## Highlights

- Integer only training loop: int8 weights, int32 accumulators, base two softmax with a 256 entry lookup table, Q15 error terms
- OGSC removes learning rate tuning: usable at 11 of 12 shifts on Digits and 12 of 12 on Breast Cancer, against 7 and 8 for float32 SGD
- Update occupancy acts as a cheap early warning of stalled learning
- Fourfold smaller model memory than float32 (2410 versus 9640 bytes on Digits), with no gradient buffer

## Datasets

All three datasets are public benchmarks from the **UCI Machine Learning Repository**. They ship with **scikit-learn**, so nothing has to be downloaded by hand.

| Dataset | Original Source | Samples | Features | Classes | Loader |
|---|---|---|---|---|---|
| Digits | Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998) | 1797 | 64 (8 × 8 pixels) | 10 | `load_digits()` |
| Breast Cancer | Breast Cancer Wisconsin (Diagnostic), Wolberg, Street and Mangasarian (1995) | 569 | 30 | 2 | `load_breast_cancer()` |
| Wine | Wine, Aeberhard and Forina (1991) | 178 | 13 | 3 | `load_wine()` |

Every feature is rescaled to a whole number from 0 to 127 so that it looks like an 8 bit sensor reading. The converted files are stored in `data/`.

## How It Works

![How Fixora works](results/figures/fig0_fixora_workflow.png)

### The Full Pipeline, A to Z

**Step 1 · Load the data**
UCI datasets → loaded through scikit-learn → Digits, Breast Cancer and Wine

**Step 2 · Convert to sensor codes**
Raw features → min-max scaling → whole numbers from 0 to 127 → saved as CSV in `data/`

**Step 3 · Compile the trainer**
`src/fixora.cpp` → `g++ -O2 -std=c++17` → `build/fixora`

**Step 4 · Split the data**
Each dataset → stratified 80/20 split → repeated with five fixed seeds

**Step 5 · Train with integers only** (30 epochs, one sample at a time)
Read one sample → forward pass → softmax → backprop → rounded update → next sample

**Step 6 · Test the model**
Trained model → predict every test sample → count the mistakes

**Step 7 · Run the full sweep**
3 datasets × 5 methods × 12 learning rate shifts → 180 runs of steps 4 to 6

**Step 8 · Save raw results**
Program output → `results/tables/sweep_raw.csv` and `curves_digits_L11.csv`

**Step 9 · Build the tables**
Raw results → Table 1 (errors), Table 2 (accuracy per shift), Table 3 (model memory)

**Step 10 · Draw the figures**
Tables → pipeline diagram, workflow diagram and result plots in `results/figures/`

### Inside One Training Step

**1. Sensor codes in**
One sample → 8 bit values from 0 to 127

**2. Integer forward pass**
Inputs × int8 weights → added up in 32 bit integers → ReLU

**3. Block shift**
Hidden values → shifted right until they fit in 7 bits → works like a shared exponent

**4. Base two softmax**
Output scores → 256 entry lookup table → class probabilities in Q15 format, no `exp` needed

**5. Integer backprop**
Probability minus true label → error for every weight → kept in 64 bit integers

**6. Stochastic shift**
Error → add small random noise from xorshift32 → shift right by L bits → small updates survive instead of rounding to zero

**7. Weight update**
Old weight − rounded step → clamped to the int8 range → ready for the next sample

**8. Occupancy monitor**
Count attempted updates → count updates that really changed a weight → occupancy in parts per thousand

**9. OGSC controller** (every 256 samples)
Occupancy too high → shift + 1 (smaller steps)
Occupancy below 10 per mille → shift − 1 (bigger steps)
Upper limit halves after each third of training → steps calm down as the model settles

**10. Repeat**
Back to step 1 with the next sample → 30 passes over the training data

### The Five Methods Compared

| Method | Training | Weights | Rounding | Learning Rate |
|---|---|---|---|---|
| `float` | float32 SGD | 32 bit | none | fixed |
| `ptq` | float32, then quantized after training | 8 bit (inference only) | none | fixed |
| `rtn` | integer only | 8 bit | round to nearest | fixed |
| `sr` | integer only | 8 bit | stochastic | fixed |
| `fixora` | integer only | 8 bit | stochastic | OGSC, self tuning |

## Results

Test errors pooled over five stratified 80/20 splits (1775, 565 and 170 test samples). *Tuned* uses the best learning rate shift for each method, *Default* uses L = 6, and *Usable* counts shifts out of 12 within two points of tuned float accuracy.

| Method | Weights | Digits Tuned / Default | Cancer Tuned / Default | Wine Tuned / Default | Usable D / C / W |
|---|---|---|---|---|---|
| Float32 SGD | 32 bit | 47 / 55 | 14 / 14 | 4 / 6 | 7 / 8 / 7 |
| Int8 RTN | 8 bit | 56 / 920 | 13 / 51 | 3 / 36 | 2 / 4 / 4 |
| Int8 SR | 8 bit | 34 / 62 | 14 / 15 | 3 / 5 | 6 / 7 / 6 |
| **Fixora** | **8 bit** | **51 / 69** | **13 / 18** | **4 / 5** | **11 / 12 / 7** |

![Fixora results](results/figures/fig2_fixora_results.png)

## Repository Structure

```
Fixora/
├── src/
│   └── fixora.cpp                  C++ trainer (float, ptq, rtn, sr, fixora)
├── scripts/
│   ├── export_data.py              datasets to 8 bit sensor codes
│   ├── run_experiments.py          learning rate sweep and training curves
│   ├── make_tables.py              result tables
│   └── make_figures.py             diagrams and result figures
├── notebooks/
│   └── Fixora.ipynb                full pipeline with saved outputs
├── data/                           digits.csv, cancer.csv, wine.csv
├── results/
│   ├── figures/                    workflow, pipeline and result figures
│   └── tables/                     sweep, curves and summary tables (CSV)
├── docs/                           editable draw.io diagrams
├── paper/                          extended abstract (PDF and DOCX)
├── Makefile
├── requirements.txt
└── LICENSE
```

## Quick Start

Requirements: `g++` with C++17 support and Python 3.9 or newer. On Windows, install `g++` through MinGW or WSL.

```bash
pip install -r requirements.txt
make all
```

Or run each step yourself:

```bash
python scripts/export_data.py
python scripts/run_experiments.py
python scripts/make_tables.py
python scripts/make_figures.py
```

Or open `notebooks/Fixora.ipynb` and run all cells. The notebook already contains the outputs used in the paper. A full run takes about 2 to 4 minutes.

## Command Line Usage

```bash
mkdir -p build
g++ -O2 -std=c++17 src/fixora.cpp -o build/fixora
./build/fixora data/digits.csv fixora -L 6
./build/fixora data/digits.csv fixora -L 11 -s 1 -curve 1
```

The last line of every run looks like `err=69 n=1775`, meaning 69 mistakes out of 1775 test samples.

| Option | Meaning | Default |
|---|---|---|
| mode | `float`, `ptq`, `rtn`, `sr` or `fixora` | required |
| `-L` | learning rate shift (rate is 2^-L) | 5 |
| `-h` | hidden units | 32 |
| `-e` | epochs | 30 |
| `-s` | number of stratified splits | 5 |
| `-curve` | print per epoch accuracy and occupancy | 0 |

## Editable Diagrams

The files in `docs/` open directly in [draw.io](https://app.diagrams.net) (File → Open From → Device). The PNG versions are created by `scripts/make_figures.py` from the same layout.

## Reproducibility

All randomness comes from fixed xorshift32 seeds, so every run reproduces the numbers in `results/tables` exactly. Training times in `sweep_raw.csv` depend on the machine.

## Citation

```bibtex
@inproceedings{khastagir2026fixora,
  title     = {Fixora: Integer-Only On-Device Neural Network Training in C++ with Occupancy-Guided Shift Control},
  author    = {Khastagir, Dip and Kundu, Basudeb},
  booktitle = {IEEE CS BDC Symposium 2026, IEEE Computer Society Bangladesh Chapter},
  year      = {2026}
}
```

## Authors

- Dip Khastagir, American International University-Bangladesh
- Basudeb Kundu, American International University-Bangladesh

## License

Released under the MIT License. See [LICENSE](LICENSE).
