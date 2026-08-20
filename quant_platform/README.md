# Quant Platform — Backtesting & Validation Framework

A quantitative trading **backtesting and verification platform** built around four tightly-scoped milestones. The goal is not just to produce a PnL curve, but to **prove the PnL is real**: free of look-ahead bias, survivorship bias, hidden transaction costs, and overfitting.

## Why this exists

Most retail backtests fail one or more of these:

| Failure mode | What it does to results | Defended by |
|---|---|---|
| Look-ahead bias | Inflates returns by trading on unseen data | Milestone 1 |
| Survivorship bias | Drops delisted losers, overstates live performance | Milestone 1 |
| Optimistic cost model | Ignores slippage, commissions, taxes | Milestone 1 + 4 |
| Multiple-testing bias | Best-of-N looks great, real-world looks flat | Milestone 2 |
| Untracked experiments | No reproducibility, no discipline | Milestone 3 |
| Capacity blindness | Strategy works at $1M, collapses at $20M | Milestone 4 |

## Architecture

```
quant_platform/
├── milestone1.py   # Clean data + vectorized backtest engine
├── milestone2.py   # Statistical suite (PSR / DSR / PBO via CSCV)
├── milestone3.py   # SQLite experiment registry & reproducibility ledger
├── milestone4.py   # Event-driven engine + ADV-cap + market impact
└── qa_gates.py     # Unified QA runner (4 gates → validation_report.json)
```

### Milestone 1 — Clean Data & Backtesting Engine (MVP)
- **Zero look-ahead bias:** decisions at `t` close, execution at `t+1` open.
- **Survivorship-bias free:** delisted stocks are force-liquidated at last known price.
- **Conservative cost model:** slippage (0.2%) + commission (0.1425%) + tax (0.3%).
- Golden test on synthetic upward / downward / delisted series.

### Milestone 2 — Validation Metrics & Statistics Suite
- **PSR** (Probabilistic Sharpe Ratio) — confidence the Sharpe beats a benchmark.
- **DSR** (Deflated Sharpe Ratio) — Prado's correction for multiple testing.
- **PBO via CSCV** — Combinatorially Symmetric Cross-Validation.
- **Information Coefficient** — Spearman rank correlation between signal and next-day return.
- Gross-to-net return waterfall.

### Milestone 3 — Process Infrastructure & Audit Logging
- **SQLite experiment registry** with strict pre-registration.
- **Hash triplet** locks down `code_commit` + `data_snapshot` + `config_dict`.
- Sequential peek (`look_count`) is tracked so you cannot quietly iterate to significance.

### Milestone 4 — Event-Driven Simulation & Capacity Verification
- High-fidelity event loop with order sizing.
- **ADV participation cap** (default 10% of average daily volume).
- **Square-root market impact** cost model.
- **Capacity decay curve** — runs the same strategy at 1×, 5×, 20× scale to expose how Sharpe degrades with capital.

## Quick start

```bash
pip install -r requirements.txt

# Run all QA gates
python qa_gates.py

# Report written to:
#   results/validation_report.json
```

Example gate output (synthetic series):

```json
{
  "all_passed": true,
  "gates": [
    { "gate_name": "M1_Engineering_Correctness",        "passed": true, ... },
    { "gate_name": "M2_Overfitting_Controls",            "passed": true, ... },
    { "gate_name": "M3_Ledger_And_Reproducibility",      "passed": true, ... },
    { "gate_name": "M4_Event_Driven_And_Capacity",       "passed": true, ... }
  ]
}
```

## Running your own strategy

```python
from milestone1 import DataModule, BacktestingEngine
from milestone2 import StatisticalSuite
from milestone3 import ExperimentRegistry
from milestone4 import EventDrivenEngine, CapacityValidator

# 1. Pre-register BEFORE running any test code
reg = ExperimentRegistry(db_path="./experiments.db")
reg.register_experiment(
    exp_id="EXP-2026-001",
    hypothesis="Momentum anomaly in liquid assets",
    edge_source="Behavioral: underreaction to earnings",
    counterparty="Liquidity providers / slow retail",
)

# 2. Generate or load data
dm = DataModule(data_path="./data")
data = dm.generate_synthetic_data()  # replace with real loader

# 3. Build signals (1 = long, 0 = flat)
signals = {ticker: ... for ticker in data}

# 4. Backtest
engine = BacktestingEngine(initial_capital=1_000_000)
result = engine.run(data, signals)

# 5. Stats & overfitting checks
sharpe = StatisticalSuite.calculate_psr(observed_sharpe, skew, kurt, n, 0.0)
dsr    = StatisticalSuite.calculate_dsr(observed_sharpe, trial_n, avg_corr, skew, kurt, n)

# 6. Capacity
capacity = CapacityValidator.analyze_capacity(event_engine, data, signals,
                                              scales=[1.0, 5.0, 20.0])
```

## Design principles

1. **Conservative by default.** When in doubt, assume more cost, less edge.
2. **Pre-register, then run.** No silent iterations.
3. **Hash the inputs.** If the config / data / code changes, the experiment changes.
4. **Vectorized vs event-driven must agree.** Consistency > realism, but both matter.
5. **Capacity is a first-class metric.** A 20× Sharpe decay ratio of 0.05 means you cannot scale.

## License

MIT.