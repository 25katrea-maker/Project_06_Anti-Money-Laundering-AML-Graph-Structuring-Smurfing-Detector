# Assignment 06: Anti-Money Laundering (AML) Graph Structuring & Smurfing Detector

Ramdeobaba University, Nagpur
Artificial Intelligence & Machine Learning Honors • Department of Computer Science & Engineering
Course: Advanced Python for Machine Learning (25CS03HT0301)
Student Name: Aryaman Katre | Roll No: 03 | Email: aryamankatre07@gmail.com

## About This Project
Banks must spot criminals who hide illegal money in the financial system. This project detects three common laundering patterns in wire transfers by solving five connected engineering challenges:

1. **Reading wires and resolving accounts:** Wires arrive as JSONL and CSV streams. Accounts that share an identifier are merged into one entity, and funds that return to their origin raise a `CircularFlowDetectedError`.
2. **Explaining what is suspicious:** Cross-border corridors and burst frequency ratios feed a rare-event logistic regression, then an IsolationForest + GradientBoosting ensemble.
3. **Computing graph metrics at speed:** Adjacency matrices, transfer velocities and centrality use vectorised NumPy and compiled Numba kernels instead of slow Python loops.
4. **Storing 50M wires and finding cycles:** Wires are stored in a structured `np.memmap` and traversed out of core. A Numba `@njit` kernel finds circular flows.
5. **Scaling out and catching unseen patterns:** PySpark finds connected components, the rule-audit engine is packaged as a `.whl`, and a PyTorch autoencoder + FastAI classifier flag patterns the supervised models never saw.

The data is synthetic, with planted fan-out, fan-in and circular patterns. This project brings all five stages together into one reproducible pipeline aligned with Units I to V.

## End-to-End Architecture
```
+------------------------------------------------------------------------------------+
|                 ASSIGNMENT 06: 5-UNIT INTEGRATED ARCHITECTURE                      |
+------------------------------------------------------------------------------------+
  [Unit I]   OOP & Wrangling      --> WireTransfer (frozen dataclass), EntityResolver
                                      (union-find), AccountNetwork, custom exceptions,
                                      JSONL + CSV streaming, Pandas fan-in/out chains
          |
          v
  [Unit II]  Stats & ML Modeling  --> Patsy corridor interactions, rare-event logit
                                      (statsmodels), IsolationForest + GradientBoosting,
                                      leak-free sklearn Pipeline + TimeSeriesSplit
          |
          v
  [Unit III] NumPy & Numba        --> ufunc.outer matrices, strided windows,
                                      np.block / np.vsplit, reduceat / accumulate,
                                      C vs. Fortran order, @vectorize, @guvectorize
          |
          v
  [Unit IV]  Storage & Viz        --> 50M-record structured np.memmap, HDF5, @njit
                                      cycle kernel, @njit(parallel=True), Seaborn
                                      jointplot, burst heatmap, 4-panel diagnostics
          |
          v
  [Unit V]   PySpark & Deep ML    --> Iterative-join connected components, Catalyst
                                      plan audit, .whl build, PyTorch autoencoder,
                                      FastAI classifier
```

## Syllabus Unit Mapping & Implementation
| Unit | Core Deliverables | Implemented Modules & Key Symbols |
|---|---|---|
| Part A: Unit I | OOP model, ABCs and factory, custom exceptions, JSONL/CSV streams, Pandas chains, joins, GroupBy, pivot, melt | `unit1.py`: `AMLError`, `InvalidWireRecordError`, `CircularFlowDetectedError`, `WireTransfer`, `EntityResolver`, `AccountNetwork`, `readFile()`, `streamWireFiles()`, `detectFanBursts()`<br>`rules.py`: `AuditRule` (ABC), `AmountBandRule`, `FlagRule`, `RuleFactory`, `RuleAuditEngine`<br>`advanced.py`: `accountSummary()` |
| Part B: Unit II | Patsy interactions, rare-event logit, IsolationForest + GradientBoosting, leak-free Pipeline | `unit2.py`: `buildFeatures()`, `timeSplit()`, `fitRareEventLogit()`, `fitEnsemble()`<br>`advanced.py`: `sklearnPipeline()`, `logitDiagnostics()` |
| Part C: Unit III | `ufunc.outer`, strided windows, `np.block`/`np.vsplit`, `reduceat`, `accumulate`, C vs. Fortran, Numba `@vectorize` and `@guvectorize` | `unit3.py`: `adjacencyMatrix()`, `pairwiseVelocity()`, `rollingBurstWindows()`, `blockDiagonalSubgraphs()`, `pagerankGufunc` (`@guvectorize`)<br>`advanced.py`: `thresholdProximity` (`@vectorize`), `numpyDemos()` |
| Part D: Unit IV | Structured dtype, `np.memmap` out-of-core I/O, HDF5, `@njit` kernels, multi-panel plots | `unit4_memmap_njit_viz.py`: `WIRE_DTYPE`, `createWireStore()`, `outOfCoreSubgraph()`, `cycleKernel` (`@njit`), `detectCycles()`, `saveHdf5()`, `generatePlots()`<br>`advanced.py`: `nearThresholdCounts` (`@njit(parallel=True)`), `diagnosticPanel()`, `benchmarkCycles()` |
| Part E: Unit V | PySpark connected components, Catalyst plan, `.whl`, PyTorch autoencoder, FastAI | `unit5.py`: `sparkConnectedComponents()` (`explain()`), `Autoencoder`, `autoencoderErrors()`, `fastaiClassifier()`<br>`pyproject.toml`, `aml_engine-0.2.0-py3-none-any.whl` |

## Key Results
Results use the default seed. Model scores reflect easily separable synthetic data, not real-world accuracy.

| Module | Summary of Output |
|---|---|
| Unit I: OOP & Wrangling | 6,389 wires merged from JSONL and CSV streams; 1 corrupt record rejected; 28 circular flows caught; 75 fan-out and 76 fan-in burst wires flagged; 838 entities after union-find. |
| Unit II: Stats & ML | Rare-event logit ROC-AUC 0.993, PR-AUC 0.837; IsolationForest + GradientBoosting ensemble ROC-AUC 0.999, PR-AUC 0.985 (time-based test set); Pipeline CV PR-AUC 0.967; AIC 362.3, pseudo-R² 0.807, max VIF 1.06. |
| Unit III: NumPy & Numba | 839 x 839 adjacency matrix; 499 chained wire pairs in the velocity matrix; 75 strided burst windows; `reduceat` over 664 senders; `@guvectorize` PageRank. |
| Unit IV: Storage & Viz | 50,000,000 records in a structured `np.memmap`; 6,389-edge subgraph extracted; 28 cycles found; Numba kernel about 150x faster than plain Python; 3 plots saved. |
| Unit V: PySpark & Deep ML | 76 connected components, converged in 4 iterations; Catalyst plan printed; zero-day recall 1.00 at a 0.032 false-alarm rate; 672 wires flagged in the audit report. |
| Automated Tests | 8 / 8 tests passed (`python -m pytest`). |

## Repository Structure
```
Assignment-06-AML-Detector/
├── pyproject.toml              # Build metadata and dependencies
├── README.md                   # Project documentation and usage guide
├── run_pipeline.py             # Single-command master pipeline (Units I-V)
├── src/
│   └── aml_engine/             # Distributable Python package
│       ├── __init__.py
│       ├── data.py             # Synthetic wire generator with planted patterns
│       ├── unit1.py            # Unit I: network, exceptions, streaming, Pandas
│       ├── unit2.py            # Unit II: Patsy, rare-event logit, ensemble
│       ├── unit3.py            # Unit III: NumPy vectorisation, Numba gufunc
│       ├── unit4_memmap_njit_viz.py  # Unit IV: memmap, cycles, HDF5, plots
│       ├── unit5.py            # Unit V: PySpark, autoencoder, FastAI
│       ├── rules.py            # Rule-audit engine (ABC + factory)
│       ├── advanced.py         # Extra rubric items and benchmark
│       └── pipeline.py         # Runs everything end to end
├── tests/
│   └── test_engine.py          # 8 automated tests
├── dist/
│   └── aml_engine-0.2.0-py3-none-any.whl   # Built wheel
└── artifacts_run/
    ├── audit_report.csv        # Flagged wires with the rules each one hit
    ├── components.csv          # Connected-component labels
    ├── account_summary.csv     # Per-account totals
    ├── subgraph.h5             # Compressed HDF5 subgraph and cycle ids
    ├── streams/                # Generated JSONL and CSV input files
    └── plots/
        ├── jointplot.png
        ├── burst_heatmap.png
        └── diagnostics.png     # 4-panel diagnostics
```
`artifacts_run/wires.dat` (about 1.5 GB for 50M records) is created during a run and should be deleted afterwards.

## Quick Start & Reproduction
**Prerequisites:** Python 3.10 or newer, and Java 17 or newer for PySpark. About 2 GB of free disk space is needed for the 50M-record run.

### 1. Set Up the Environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[spark]" build pytest
```

### 2. Run the Full End-to-End Pipeline (Units I-V)
```powershell
python run_pipeline.py                        # 1,000,000 records
python run_pipeline.py --records 50000000     # full 50M run
```

### 3. Run the Automated Test Suite
```powershell
python -m pytest
```

### 4. Build the Distributable Wheel (.whl)
```powershell
python -m build --wheel
# Output: dist\aml_engine-0.2.0-py3-none-any.whl
# Command-line entry point after install: aml-audit
```

## Method
- Data is synthetic: normal wires plus planted fan-out, fan-in and circular patterns, each with ground-truth labels.
- The train/test split is by time, not random.
- Circular flows are held out of supervised training, so detecting them tests "zero-day" behaviour.
- The autoencoder is trained on normal wires only; high reconstruction error flags an anomaly.

## Limitations
- The high scores come from synthetic, easily separable data and do not show real-world accuracy.
- Only about 6,400 of the 50M records carry laundering patterns; the rest are random background wires.
- The pairwise velocity matrix is dense, so it uses only the first 2,000 wires.
- The Spark plan printed covers the first propagation join only.
- On Windows, warnings about `winutils`, the Spark Python path and `torch.jit` are harmless.