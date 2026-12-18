# Trading Bot

A Python algorithmic-trading project combining market data, technical analysis, portfolio analysis, risk checks, and a decision agent. The current integration targets the **Trading 212 demo API** and uses a local **Ollama** instance for language-model inference.

> **Safety:** The current bot configuration is deliberately fail-safe: `DRY_RUN = True` and `DEMO_ORDERS_ENABLED = False`. Do not change these settings as part of routine testing. This project is not financial advice and has not been validated for unattended or live-money trading.

## Architecture

| Area | Responsibility |
|---|---|
| `client/` | Trading 212 API client, positions, history, and API exceptions |
| `trading212/` | Trading 212 API-related modules |
| `services/` | Market data, technical indicators, portfolio metrics, and stop-loss verification |
| `agents/` | Technical, risk, portfolio, and orchestration agents; Ollama client |
| `strategy/` | Trading decision and deterministic risk-management logic |
| `execution/` | Order execution safeguards and persistent execution state |
| `models/` | Market-data and position models |
| `bot/` | Main bot orchestration |
| `computing/` | Optional local task scheduler, resource manager, CPU process pool, and LLM adapter |
| `test/` | Automated unit and safety tests |

### Processing flow

1. Retrieve account, position, instrument, and market data.
2. Calculate technical indicators and portfolio metrics.
3. Run the analysis agents through the orchestrator.
4. Produce a trading decision.
5. Apply deterministic risk limits and stop-loss checks.
6. Keep execution in dry-run mode.

Language-model output is advisory. Deterministic validation in the strategy and execution layers must remain authoritative.

## Local Computing Core

The computing core is an optional subsystem. The trading engine does not start it automatically and remains independent of it.

- CPU-bound tasks use `ProcessPoolExecutor`; handlers must be module-level, pickleable callables.
- `AI_ANALYSIS` tasks use an injected asynchronous Ollama client. The core does not create or close that client; its owner controls its lifecycle.
- The orchestrator registers no handlers on its own. Constructing a
  `BacktestService` registers the module-level, process-safe handlers in
  `backtesting.task_handler` for `BACKTEST`, `STRATEGY_OPTIMIZATION` and
  `WALK_FORWARD_OPTIMIZATION` (all reserve the 2 GiB heavy-task budget). Other
  CPU task handlers are registered explicitly with `register_cpu_handler`,
  which rejects handlers that cannot be pickled (for example lambdas or
  nested functions) with `TypeError`.
- Workers receive task payloads only. They do not receive a Trading 212 client or an order executor.
- Running process-pool work cannot be forcibly stopped safely. Cancellation is immediate for queued tasks and best-effort for running tasks: a cancelled running task keeps its slot until its process finishes (or its timeout expires).
- If a worker process dies (crash, out-of-memory kill, `os._exit`), the affected tasks fail with `WorkerCrashedError` and the process pool is rebuilt, so later tasks run normally.
- CPU tasks can have an execution timeout: task metadata `timeout_seconds` (positive, finite) or the global `CPU_TASK_TIMEOUT` setting; there is no timeout by default. A task that exceeds it fails with `TaskTimeoutError`. Because a running callable cannot be interrupted inside its process, the worker processes of the current pool are terminated and the pool is rebuilt; any other CPU task running at that moment fails with `WorkerCrashedError` and must be resubmitted.

Default resource limits can be overridden through environment variables:

| Variable | Default |
|---|---:|
| `MAX_CPU_WORKERS` | `2` |
| `MAX_LLM_PARALLEL` | `2` |
| `MAX_TOTAL_TASKS` | `4` |
| `MAX_MEMORY_USAGE_PERCENT` | `80` |
| `MAX_CPU_USAGE_PERCENT` | `95` |
| `DEFAULT_CPU_TASK_MEMORY_MB` | `256` |
| `HEAVY_CPU_TASK_MEMORY_MB` | `2048` |
| `LLM_TASK_MEMORY_MB` | `512` |
| `CPU_TASK_TIMEOUT` | unset (no limit) |
| `OLLAMA_TIMEOUT` | `300` |
| `OLLAMA_RETRIES` | `1` |

The memory ceiling leaves at least 20% of physical memory outside the core's admission budget for macOS and other processes. Backtests and strategy optimizations reserve 2 GiB each by default; smaller CPU analyses reserve 256 MiB and LLM requests 512 MiB. Active reservations are deducted before another task is admitted. Override an individual estimate with task metadata `estimated_memory_mb`. Resource checks run before each dispatch.

Example setup:

```python
from agents.ollama_client import OllamaClient
from backtesting.models import BacktestConfig, StrategyConfig
from backtesting.service import BacktestService
from computing import ComputingOrchestrator, TaskType
from config.settings import SETTINGS

ollama = OllamaClient(
    base_url=SETTINGS.ollama_base_url,
    model=SETTINGS.ollama_model,
    timeout=SETTINGS.ollama_timeout,
    max_concurrent=2,
)
core = ComputingOrchestrator(llm_client=ollama)
backtests = BacktestService(core)

# Backtests use the built-in process-safe handler:
# task = await backtests.submit(
#     bars=historical_bars,
#     strategy_config=StrategyConfig(
#         sma_fast_period=10,
#         sma_slow_period=20,
#         rsi_period=7,
#     ),
#     backtest_config=BacktestConfig(),
# )
# result = await backtests.wait_for_result(task.task_id)
#
# task = await core.submit_task(TaskType.AI_ANALYSIS, {"prompt": "..."})
# await core.shutdown()
# await ollama.close()  # The caller closes the injected Ollama client.
```

Do not submit trading execution functions as CPU handlers. The computing core is analysis-only.

### Reproducible historical snapshots

Backtests should receive a locally stored snapshot rather than a fresh provider
download. `backtesting.snapshots` stores bars with ticker, source, interval,
adjustment status, capture time, and a SHA-256 integrity checksum. JSON is a
self-contained snapshot; CSV uses a matching `.csv.metadata.json` sidecar.

```python
from backtesting.snapshots import load_json_snapshot

snapshot = load_json_snapshot("data/backtests/aapl-1d.json")
task = await backtests.submit_snapshot(snapshot)
result = await backtests.wait_for_result(task.task_id)
```

Persist the completed result with the same snapshot and configurations to make
later comparisons auditable:

```python
from backtesting.reporting import save_backtest_report

save_backtest_report(
    "reports/aapl-1d.json",
    snapshot=snapshot,
    result=result,
    strategy_config=StrategyConfig(),
    backtest_config=BacktestConfig(),
)
```

To create a snapshot, download adjusted data from Yahoo Finance once and store
it locally (`.json`, or `.csv` with a metadata sidecar). Existing files are only
replaced with `--overwrite`:

```bash
.venv/bin/python -m backtesting.cli capture \
  --ticker AAPL --interval 1d --start 2024-01-01 --end 2025-01-01 \
  --out data/backtests/aapl-1d.json
```

The snapshot records `source="yahoo_finance"`, `prices_adjusted=true` and the
UTC capture time. Price adjustment rescales each Yahoo column separately, so
High/Low can land a float rounding error (around 1e-16) inside the candle
body; such noise (relative tolerance 1e-9) is snapped to the body, larger
inconsistencies are still rejected. Captured data is local input, not source
code: do not commit it.

Some exchange listings (e.g. Xetra) contain broken rows such as an open of 0
or a High below the close. `--repair-ohlc` drops rows with missing or
non-positive prices, moves a High/Low that lies at most 1 % inside the candle
body onto it, and drops rows with larger errors. It also drops isolated
one-bar spikes: a close more than 5 % away from both neighbours while those
agree within 2 % (Yahoo's `EURUSD=X` has five such ticks in 2008). The
snapshot's `source` then records the counts, e.g. `yahoo_finance (repaired:
15 bars dropped, 1 high/low clamped)`. Without the flag such data is
rejected. Capture after the market has closed: during trading hours the last
bar is incomplete.

To test USD-priced ETFs from a euro investor's view, convert them with an FX
snapshot:

```bash
.venv/bin/python -m backtesting.cli capture --ticker EURUSD=X \
  --start 2003-01-01 --end 2026-12-10 --repair-ohlc \
  --out data/backtests/fx/eurusd-1d.json
.venv/bin/python -m backtesting.cli convert-currency \
  --snapshot data/backtests/long/spy-1d.json \
  --fx-snapshot data/backtests/fx/eurusd-1d.json --currency EUR \
  --out data/backtests/eur/spy-eur-1d.json
```

Every price is divided by the FX close of the same date, or of the latest
earlier date when the FX series has a gap; `--operation multiply` multiplies
instead. Bars before the first FX bar are dropped. The result is named e.g.
`SPY-EUR`, and its `source` records the FX snapshot's ticker and checksum.

For a complete offline run from a snapshot to a verified report, use:

```bash
.venv/bin/python -m backtesting.cli \
  --snapshot data/backtests/aapl-1d.json \
  --report reports/aapl-1d.json
```

The command does not create a broker client, load credentials, or submit an
order. Strategy and execution assumptions can be overridden with the documented
CLI options (`--help`). `--timeout` (default 300 seconds) bounds the backtest
itself: it is passed to the CPU task as `timeout_seconds`, so a backtest that
runs too long fails with `TaskTimeoutError` instead of blocking shutdown.

### Strategies

Two deterministic long-only strategies are available:

- `StrategyConfig` (`sma_rsi`, default): enters on an RSI cross above the
  entry level while the fast SMA is above the slow SMA; exits on a bearish
  trend or an RSI cross above the exit level.
- `TrendStrategyConfig` (`sma_crossover`): holds a position while the fast
  SMA (default 50) is above the slow SMA (default 200) and exits when it
  falls below. After a stop-loss exit it re-enters on the next bar if the
  trend is still up.

Strategies are registered once in `backtesting.strategies.STRATEGIES`
(name, description, config type, grid type, signal class). The engine,
optimizers, task handlers, reports and CLI look strategies up there, so a new
strategy needs its config, grid and signal class plus one `StrategySpec`.
`strategy_config_to_dict` / `strategy_config_from_dict` and the matching grid
functions convert configurations to and from report JSON; a configuration
without a `"strategy"` key is read as `sma_rsi`, as written by older reports.

```bash
.venv/bin/python -m backtesting.cli strategies   # list strategies and defaults
```

Optimization and walk-forward take a `ParameterGrid` (SMA/RSI) or a
`TrendParameterGrid` (`fast_periods`, `slow_periods`); reports record the
strategy name. On the command line, pass `--strategy sma_crossover` with
`--trend-fast-period` / `--trend-slow-period` (backtest) or
`--trend-fast-periods` / `--trend-slow-periods` (optimize, walk-forward).

In walk-forward results, a position still open at a window's end is held
into the next window; only closed trades count towards `total_trades`.

#### Comparing strategies

`compare` walk-forwards several strategies on the same snapshot with
identical windows, costs and limits, prints a table next to buy-and-hold and
writes a verified comparison report ranked by the out-of-sample objective:

```bash
.venv/bin/python -m backtesting.cli compare \
  --snapshot data/backtests/spy-1d.json \
  --report reports/spy-compare.json \
  --strategies sma_rsi,sma_crossover \
  --sma-fast-periods 5,10,20 --sma-slow-periods 30,50,100 --rsi-periods 7,14 \
  --trend-fast-periods 10,20,50 --trend-slow-periods 50,100,200 \
  --train-bars 504 --test-bars 63 --stop-loss-pct 0.05
```

#### Reusing a configuration from a report

`--strategy-from-report` runs a plain backtest with the configuration a
verified report recommends: the backtested one, an optimization's best one,
a walk-forward's latest choice (`--report-selection most_common` for the
most frequent one) or a comparison's top-ranked strategy
(`--report-strategy` to pick another). In Python, use
`load_report` and `strategy_config_from_report`.

```bash
.venv/bin/python -m backtesting.cli \
  --snapshot data/backtests/spy-1d.json --report reports/spy-best.json \
  --strategy-from-report reports/spy-compare.json
```

#### Waiting for resources

Optimization, walk-forward and comparison tasks reserve the heavy-task
budget (2 GiB by default) before they start. On a busy machine the scheduler
keeps them queued; after 10 seconds the CLI says so on stderr instead of
waiting silently until `--timeout`. Grid searches on daily data need far
less memory (about 90 MiB was measured for a 72-candidate walk-forward on
five years of bars), so `--estimated-memory-mb 256` lets them start without
changing the global limits.

### Live-like risk limits

By default a backtest invests all available capital on each entry and uses
no stop-loss. To evaluate what the bot would actually do, `BacktestConfig`
accepts optional limits that mirror the live risk checks:

- `max_order_value` / `max_position_value` cap the entry notional (price x
  quantity, fees excluded, as in `RiskManager`); the rest stays cash.
- `stop_loss_pct` places a stop below the entry fill (the live executor uses
  5%). When a bar's low reaches the stop, the position is sold at the stop
  price, or at the open if the bar gaps below it, minus slippage and the
  exit fee. Such trades have `exit_reason="stop_loss"`. A position entered at
  a bar's open is already protected for the rest of that bar.

The limits apply to backtests, optimization, walk-forward windows and the
buy-and-hold benchmark (which never uses a stop). All backtesting CLI
commands accept `--max-order-value`, `--max-position-value` and
`--stop-loss-pct`; `--live-risk-limits` reads missing order and position
limits from `config.risk_limits.RISK_LIMITS` without changing them:

```bash
.venv/bin/python -m backtesting.cli walk-forward \
  --snapshot data/backtests/aapl-1d.json \
  --report reports/aapl-1d-walk-forward-live.json \
  --initial-capital 1000 --live-risk-limits --stop-loss-pct 0.05
```

Reports record the limits and each trade's exit reason.

#### Interest on cash

Uninvested cash earns nothing by default, which understates strategies that
spend long periods out of the market. `cash_rate` (`--cash-rate`, e.g.
`0.015` for 1.5 % p.a.) compounds cash over the calendar time between bars,
in backtests, walk-forward windows and the buy-and-hold benchmark alike. It
is a constant rate, an approximation of money-market yields that in reality
varied between about 0 % and 5 %. The Sharpe ratio is computed without a
risk-free rate, so interest also raises the Sharpe ratio of cash periods.

### Strategy optimization

`backtesting.optimization` runs a grid search over `StrategyConfig`
parameters. Bars are split chronologically (`train_fraction`, default 0.7):
every candidate is ranked on the training segment only, by Sharpe ratio or
total return, and only the best candidate is backtested once on the later,
unseen test segment. The test data never influences the choice, so the
out-of-sample result is free of look-ahead bias. Candidates with fewer than
`min_train_trades` training trades are ranked last and are never selected; a
position still open at the end of training counts as a trade, so a trend
follower that stays invested through a whole uptrend remains eligible.
Grids are limited to 5,000 candidates.

`BacktestService` registers the process-safe
`run_strategy_optimization_task` handler for `STRATEGY_OPTIMIZATION`, so a
grid search runs as one CPU task with the 2 GiB heavy-task reservation:

```python
from backtesting.optimization import OptimizationConfig, ParameterGrid

task = await backtests.submit_snapshot_optimization(
    snapshot,
    ParameterGrid(
        sma_fast_periods=(5, 10, 20),
        sma_slow_periods=(30, 50),
        rsi_periods=(7, 14),
    ),
    optimization_config=OptimizationConfig(train_fraction=0.7),
)
result = await backtests.wait_for_optimization_result(task.task_id)
result.best_config            # None if no candidate was eligible
result.out_of_sample_result   # BacktestResult on the test segment
```

From the command line, run a grid search on a local snapshot and write a
verified JSON report (snapshot checksum, grid, ranking of all candidates,
best configuration and out-of-sample result). Lists are comma-separated;
`--help` lists all options. `--timeout` defaults to 900 seconds:

```bash
.venv/bin/python -m backtesting.cli optimize \
  --snapshot data/backtests/aapl-1d.json \
  --report reports/aapl-1d-optimization.json \
  --sma-fast-periods 5,10,20 --sma-slow-periods 30,50 \
  --rsi-periods 7,14 --objective sharpe_ratio --train-fraction 0.7
```

Load it with `backtesting.reporting.load_optimization_report`, which rejects
altered files and reports of another type.

Out-of-sample backtests are warmed up with the preceding training bars
(`BacktestEngine.run(bars, warmup_bars=...)`): these bars only feed the
indicators and are neither traded nor counted, so even an indicator window
longer than the test segment can trade from its first bar. The signal of the
last warm-up bar is executed at the first test bar's open, as the live bot
would act on the previous candle. An optimized configuration
is a research result, not a trading signal; it does not change the live bot's
settings.

### Walk-forward optimization

A single train/test split depends heavily on one test period.
`backtesting.walk_forward` repeats the optimization over consecutive
windows: the grid is ranked on `train_bars` bars, the best candidate is
backtested on the following `test_bars` bars, and the window advances by
`test_bars`. Test windows never overlap and always follow their training
data. With `anchored`, the training window grows from the first bar instead
of rolling.

The test windows are chained into one out-of-sample equity curve; each
window starts with the previous window's ending capital. A position still
open at a window's end is handed to the next window
(`BacktestEngine.run(..., initial_position=result.open_position)`) and kept
until that window's strategy exits it, so the boundary costs no extra fees
or slippage; with a single candidate the chained result equals one
uninterrupted backtest. Until it is closed, the position is marked at its
liquidation value (close minus slippage and exit fee). Windows without an
eligible candidate stay in cash; a position handed to such a window is
valued at its liquidation value and treated as sold. Each test backtest is warmed up with its
window's training bars (see above), and each training segment with up to
`lookback_bars` (the grid's longest indicator) of the bars before it, so long
indicators are scored on the whole training segment. The result also reports:

- a **buy-and-hold benchmark** over the same out-of-sample range, with the
  same fees and slippage (`excess_return_pct` is the difference in points);
  it buys at the first test bar's open, one bar earlier than the strategy
  can act;
- **parameter stability**: how many windows chose a configuration, how many
  distinct configurations were chosen and how often the most common one was.

```bash
.venv/bin/python -m backtesting.cli walk-forward \
  --snapshot data/backtests/aapl-1d.json \
  --report reports/aapl-1d-walk-forward.json \
  --sma-fast-periods 5,10,20 --sma-slow-periods 30,50 --rsi-periods 7,14 \
  --train-bars 252 --test-bars 63
```

The verified report (`load_walk_forward_report`) contains every window with
its dates, chosen configuration, training and test metrics, plus both
equity curves. In Python, use `BacktestService.submit_snapshot_walk_forward`
and `wait_for_walk_forward_result`. `--timeout` defaults to 1,800 seconds.

### Portfolio backtests

`backtesting.portfolio.run_portfolio_backtest` applies one strategy to
several assets with a shared cash account. Each asset has a target weight
of the equity (equal by default, `--weights SPY=0.4,TLT=0.3` otherwise; the
rest of 1 stays cash). While an asset's signal is invested it is held at its
target weight; otherwise its share stays in cash, earning `cash_rate`, and
is not redistributed. Held positions are traded back to their weights every
`--rebalance-bars` bars (default 21, `0` never), skipping trades below
`--rebalance-tolerance` of the equity.

Execution matches the single-asset engine: signals fill at the next open
with slippage and fees, bars are marked at liquidation value, sells run
before buys and buys are scaled down rather than borrowing. Bars are aligned
to the timestamps all assets share, and the first `--warmup-bars` (default:
the strategy's `lookback_bars`) only feed the indicators. Order and position
limits apply per asset. `--stop-loss-pct` places a stop below each entry
fill and executes it as the engine does (stop price, or the open on a gap,
minus slippage and fees); rebalancing buys do not move it, and after a stop
an asset is only bought again on a new BUY signal. A one-asset portfolio
with weight 1 and no rebalancing reproduces `BacktestEngine` (with or
without a stop) and `run_buy_and_hold` exactly.

Signals can come from another series than the traded one:
`--signal-snapshots IUSA.DE=data/backtests/long/spy-1d.json` computes the
signals of the UCITS ETF IUSA.DE from SPY and trades IUSA.DE at its own
prices. Each traded bar uses the proxy's state on the latest proxy bar of the
same date or earlier, which is causal when the proxy closes before the traded
asset's next open (US closes precede the next European open). Proxy signals
act as states, so after a stop the asset re-enters while the proxy is still
invested. Reports record the proxy snapshots.

The benchmark is the same portfolio always invested, with the same weights,
rebalancing and costs, so the difference is the effect of the signals:

```bash
.venv/bin/python -m backtesting.cli portfolio \
  --snapshots data/backtests/spy-1d.json,data/backtests/tlt-1d.json,data/backtests/gld-1d.json \
  --report reports/portfolio.json \
  --strategy sma_crossover --cash-rate 0.015
```

The command runs as a `PORTFOLIO_ANALYSIS` CPU task and writes a verified
`portfolio_backtest` report with both runs' metrics, fills, equity and
exposure curves; `--strategy-from-report` accepts it as well.

### German capital gains tax (model)

`portfolio --tax` withholds a simplified German capital gains tax in the
strategy and its benchmark alike, as a broker would on a private account:
26.375 % (no church tax) on every sale with a gain and on cash interest,
FIFO lots, a partial exemption per asset (`--tax-exemptions
SPY-EUR=0.3,TLT-EUR=0`, default `--tax-exemption 0`), a yearly allowance
(`--tax-allowance`, default 1000) and a loss pot that refunds tax withheld
earlier in the same year and carries the rest forward. The tax leaves the
cash account when it is withheld, so the equity curve, drawdown and Sharpe
ratio are after tax. The output adds the tax a sale of everything at the
last close would cost and the annual return after it, so tax deferral by
holding is visible. On the first trading day of each year the
Vorabpauschale for the year before is charged on fund positions (base
rates 2018–2025, 70 %, prorated for in-year purchases, capped at the
year's price gain, added to the cost basis); `--tax-non-funds GLD-EUR`
exempts assets that are not funds, `--tax-no-vorabpauschale` switches it
off. It is debited from cash even if that briefly leaves the cash account
negative. Not modelled: tax on distributions, church tax and special cases
such as the one-year rule for gold ETCs; fund costs are already in fund
prices. This is a model for comparing strategies, not tax advice.

For tax-aware rebalancing, `--rebalance-bars 1 --rebalance-tolerance 0.05`
checks daily but only trades an asset whose target differs from its
holding by more than 5 % of the equity (a band), and `--rebalance-bars 252
--rebalance-tolerance 0.03` rebalances yearly and skips small deviations.

### Is the difference real? Block bootstrap

One backtest gives one number per metric. `bootstrap` resamples the daily
returns of a verified portfolio report and gives confidence intervals for
annual return, Sharpe ratio and maximum drawdown of the strategy, its
always-invested benchmark and their difference:

```bash
.venv/bin/python -m backtesting.cli bootstrap \
  --portfolio-report reports/portfolio.json \
  --report reports/portfolio-bootstrap.json
```

Strategy and benchmark are resampled with the same days (paired), in
contiguous blocks of `--block-bars` days (default 63) so trends and the
strategy's long cash phases stay intact; `--samples` (default 2000),
`--confidence` (default 0.95) and `--seed` (default 0) make the result
reproducible. A `*` marks a difference whose interval excludes zero; the
last column is the share of samples in which the strategy was better (a
lower drawdown counts as better). Annual return here uses 252 bars per
year. The bootstrap can only reshuffle the history it is given: it does not
invent crises that history lacks.

### Momentum rotation (research only)

`momentum` tests a monthly rotation (roadmap Stage 4): at the close of each
month's first bar, rank the assets by their trailing return over
`--lookback-months` (21 bars each), hold the best `--top-n` with equal
weights, and leave a slot in cash if its asset did not beat cash
(`--absolute-filter cash|zero|none`). Trades fill at the next open. The
static portfolio (`--static-rebalance-bars 252 --static-band 0.03`) and
buy-and-hold run over the same bars with the same costs (`--costs-from
portfolio.json`) and tax model; the output adds pre-tax returns, turnover,
taxes, both halves and, with `--bootstrap-samples`, intervals against the
static portfolio. The module is not used by the bot or any execution path.

### Savings plan in the portfolio backtest

`portfolio --contribution 500 --contribution-bars 21` adds 500 every 21 bars
after the warm-up; on those bars the cash buys the underweight held assets.
`--no-rebalance-sells` never sells to rebalance, so only deposits steer the
weights. With contributions the report adds the money-weighted (internal)
rate of return after the final sale's tax; compare runs by it, because the
time-based figures include the inflows.

### Protective stops on the always-invested portfolio

`portfolio --always-invested --stop-loss-pct 0.2` uses the always-invested
portfolio with a stop as the strategy and compares it with the same
portfolio without a stop. `--trailing-stop` lets the stop follow the highest
close since entry (raised after each close, so it acts from the next bar
on); `--stop-cooldown-bars N` waits N bars after a stop before buying the
asset again. Both options also apply to strategy runs with a stop.

### Rebalancing plan (read-only)

`rebalance` applies the rule the backtests favour (rebalance once a year,
and then only assets that drifted out of a band) to holdings typed into a
JSON file:

```json
{
  "cash": 2000,
  "last_rebalance": "2025-12-15",
  "allowance_used": 0,
  "loss_pot": 0,
  "taxed_income": 0,
  "lots": {
    "SPY-EUR": [{"quantity": 30, "unit_cost": 380.0, "bought": "2023-03-01"}]
  }
}
```

```bash
.venv/bin/python -m backtesting.cli rebalance \
  --snapshots data/backtests/eur/spy-eur-1d.json,data/backtests/eur/tlt-eur-1d.json \
  --holdings-file my-holdings.json --tax --tax-exemptions SPY-EUR=0.3 \
  --report reports/rebalance.json
```

The plan is due after `--every-days` (default 365) since `last_rebalance`;
then every asset that deviates from its target by more than `--band`
(default 0.03 of the equity) is traded back to it, sales first. With
`--tax` each sale shows its estimated tax (FIFO over the lots, partial
exemption, the allowance left after `allowance_used`, the loss pot).
`--no-sells` only spends cash on the most underweight assets. Orders are
estimated at the last common close including fees and slippage, and buys
are scaled to the money available. Nothing is sent to a broker and no
credentials are read; keep the holdings file out of Git.

### Portfolio file and daily refresh (read-only)

A portfolio file names the assets, target weights, partial exemptions,
rebalancing rule, costs and tax options once, so the plan needs one command.
`examples/portfolio.ucits.json` is a template for six UCITS ETFs on Xetra (with
their Trading 212 tickers, all traded in EUR; emerging markets use IBC3, the
iShares Core MSCI EM IMI (Dist), because IQQE has no EUR line at Trading 212) and
`examples/holdings.example.json` a template for the holdings. Copy them to
`portfolio.json` and `holdings.json` in the repository root (both are
ignored by Git) and enter your real lots:

```bash
.venv/bin/python -m backtesting.cli refresh --portfolio portfolio.json
```

`refresh` downloads the last `history` (default `2y`) of daily bars for each
asset with OHLC repair into `data_dir`, builds the rebalancing plan for
`holdings_file` and writes it to `report_dir/rebalance-<last close>.json`.
`--no-capture` reuses the snapshots already in `data_dir`. Weights left out
are split equally; `"fund": false` marks a non-fund such as a gold ETC (no
partial exemption, no Vorabpauschale); without a `"tax"` object no tax is
estimated. Run it after the close, otherwise the last bar is incomplete.
Whether Trading 212 offers each instrument is not checked.

Savings plan: `--contribution 500` adds a deposit to the cash; it buys the
underweight assets in proportion to their shortfall even when the yearly
rebalancing is not due. With `"invest_cash": true` in the rule (or
`--invest-cash`) the cash already in the holdings file is invested the same
way on every run. Both options exist for `rebalance` and `refresh`
(`--deposit` is an alias of `--contribution`).

Deposits in the daily bot: a `"deposit"` object in the portfolio file is a
savings plan the bot assumes, `{"amount": 500, "every": "monthly", "day": 1}`
on its first run on or after that day of each month, or
`{"amount": 1000, "every": "once", "on": "2026-12-15"}` once.
`main.py --once --deposit 250` adds a one-off deposit to that run (only with
`--once`). The deposit is added to the plan's cash and buys the underweight
assets even when the rebalancing is not due. With `"buys": "most_underweight"`
in the rule the money fills the largest shortfall first (until it matches the
next one, then both), instead of every shortfall in proportion; with
`"min_order": 25` smaller orders are skipped and their cash stays; an order
that the risk limits cut below `min_order` is blocked the same way. The UCITS
template sets both but no deposit, because the amount is personal. Orders then
pass the portfolio risk limits as usual. In the dry run nothing moves: the
holdings stay read-only, and the journal's `"deposit"` block (`amount`,
`scheduled`, `one_off`, `"assumed": true` and a note) marks the money as
assumed. `report_dir/deposit-ledger.json` records each day a deposit was
assumed and decides whether this month's deposit was already assumed; unlike
the journals, which are named after the date of the prices, a day without new
prices (an exchange holiday) cannot overwrite it. An unreadable ledger assumes
no deposit. Before assuming the scheduled deposit the bot compares the
holdings' cash with the cash of the latest journal from an earlier day: if it
rose by at least the deposit, the real money has arrived and is not assumed
again (`"arrived"` in the journal's deposit block, `"arrived": true` in the
ledger, which still counts it as this month's deposit). Without an earlier
journal it is assumed as before. Another inflow of that size (a manual sale)
also counts as arrived; the plan then spends only the cash that is there.

Tax-aware rebalancing (opt-in): `"hard_band": 0.05` in the rule of the
portfolio file (the UCITS template sets it) changes what happens when the
rebalancing is due. The cash and any deposit first buy the underweight
assets; only an asset that still deviates more than the hard band afterwards
causes a sale. An asset above it is sold back to its target; one below it is
funded by selling the overweight assets with the lowest taxable gain per euro
first (a loss first, then small gains). Lots cannot be picked: German brokers
sell FIFO, so the ranking is per asset using the oldest lots. Without
`hard_band` the plan is exactly the plain band rule. The hard band must be at
least `band`; 5 points is a judgement call between the 3 and 10 points of the
Stage 9 backtest (0.07 points p.a. apart), not an optimised value.

Every sale shows its taxable gain (FIFO, after the partial exemption,
`"exemption": 0.3` per equity fund, 0 by default) and its estimated tax; the
plan and the dry-run journal show the total, the tax per order (scaled to the
quantity left after the risk limits) and the allowance used before and left
after the plan. The allowance (`"tax": {"allowance": 1000}`, 2000 for a joint
account) used so far this year comes from `allowance_used` in the holdings
file; with `"tax_year": 2026` there, a later year starts again at 0. It is
not taken from the dry-run journals, because their orders were never
executed: adding them up would count the same planned sale every day. Keep
`allowance_used` in line with the broker's tax report by hand.

Holdings from Trading 212 (read-only): with `"holdings_source": "trading212"`
and a `"trading212": "IUSAd_EQ"` ticker for every asset, `main.py` reads the
positions and available cash through `bot/t212_holdings.py`, a wrapper that
exposes only the two reading calls. Each position becomes one lot at its
average price, so the tax estimate is approximate; the allowance used, the
loss pot and the last rebalance still come from the holdings file. The
existing client only talks to the Trading 212 demo API, so this reads the
demo account.

Daily run on macOS: `scripts/rebalance_launchd.sh --print` shows a launchd
job that runs `main.py --once` on weekdays at 22:30 (`--time HH:MM`),
`--install` installs it for the current user and `--uninstall` removes it.
The script refuses a checkout without the rebalancing bot, `portfolio.json`
or `.venv`. Output goes to `reports/launchd-rebalance.log`.

Network outages: if a run fails because the network is down (no WLAN,
Trading 212 or Yahoo unreachable, an empty price download), the bot waits
and tries again, by default twice after 15 minutes each (`--retries N`,
`--retry-delay MINUTES`). Other errors, above all the DRY_RUN safety check,
fail at once; DRY_RUN is checked again before every attempt. Every run
writes `<report_dir>/run-status-<date>.json` (attempts, errors, journal,
`orders_submitted: false`). After a final failure the bot shows a local macOS
notification (`osascript`, nothing leaves the Mac; a no-op elsewhere) and
`main.py --once` exits with code 1. `--notify-on-success` also notifies after a
good run. The launchd job needs no change: the retries happen inside the one
process it starts. If the Mac sleeps at 22:30, launchd starts the run when it
wakes up; if it is switched off, that day's run is skipped.

Missed runs: `main.py --check-health` reads the `run-status-<date>.json`
files of the portfolio's report directory and nothing else (no network, no
credentials, no bot run):

```bash
.venv/bin/python main.py --check-health --portfolio portfolio.json
```

It prints a short German summary (last successful run, weekdays of the last
7 days without a succeeded run) and exits with code 1 if the run is
overdue, otherwise 0; when overdue it also logs a WARNING and shows a local
macOS notification. Rules (`backtesting/run_health.py`): every weekday is
expected to have a run (holidays are not known, so they count as missed);
today only counts once `--run-at` plus the retry window
(`--retries` x `--retry-delay`) plus 15 minutes has passed, by default
23:15; days before the first status file are not counted; an unreadable
status file counts as not succeeded. Overdue means more than two expected
runs have passed since the last success, or no status file shows a success
at all. Each normal run does the same check before it starts (today
excluded): missed weekdays are logged as a WARNING, and if the runs right
before it were missed it shows one notification. The check never blocks or
fails the run. The weekly `summary` lists the run-status outcomes and missed
weekdays of its period when status files exist.

### Weekly summary (read-only)

`summary` condenses the verified `rebalance-<date>.json` plans in a report
directory from the last `--days` days (default 7, ending today) into a short
German Markdown page; `--out` also writes it to a file:

```bash
.venv/bin/python -m backtesting.cli summary --report-dir reports/rebalance \
  --days 7 --out reports/rebalance/summary.md
```

The page lists each run (equity, due, number of orders, estimated tax,
stale data and, where a `dry-run-<date>.json` journal exists, its
OK/LIMITED/BLOCKED order counts), each asset's latest weight, target,
deviation and its trend over the period, the largest deviation against the
band and the next due date (`last_rebalance` plus `every_days`). Reports that
fail verification are skipped and counted under the warnings, as are stale
data and assets outside the band. It only reads files: no broker is
contacted and no order is submitted.

A `{date}` in the `--out` path becomes the last day of the period
(`YYYY-MM-DD`), so `--out reports/rebalance/weekly-summary-{date}.md` keeps
one file per week instead of overwriting the previous one.

Weekly run on macOS (not installed by default): `scripts/summary_launchd.sh`
is a launchd template like `scripts/rebalance_launchd.sh`. It runs the
summary above with `--days 7` and
`--out reports/rebalance/weekly-summary-{date}.md` on Fridays at 23:00,
after the daily 22:30 run (`--time HH:MM` changes it). When `portfolio.json`
exists (`--portfolio FILE` names another one, `--no-reconcile` leaves it
out), the job adds `--reconcile portfolio.json`: the same seven days are
reconciled (see below), the result is added to the summary as a section
"Abgleich", and the details go to `reports/rebalance/reconcile-{date}.md`.
A failed reconciliation still writes the summary, but exits with 1:

```bash
scripts/summary_launchd.sh --print      # show the plist, change nothing
scripts/summary_launchd.sh --install    # install com.tradingbot.weekly-summary
scripts/summary_launchd.sh --uninstall  # remove it again
```

`--install` writes `~/Library/LaunchAgents/com.tradingbot.weekly-summary.plist`
for the current user; nothing is installed until you run it. The script
refuses a checkout without the summary command or `.venv`, and only notes a
missing `reports/rebalance`. Console output goes to
`reports/launchd-weekly-summary.log`. The job is read-only like `summary`.

### Reconciling journals with the plans (read-only)

`reconcile` checks the dry-run operation: for every plan report of the last
days it recomputes the plan and compares it, and the risk limits, with the
dry-run journal of the same price date.

```bash
.venv/bin/python -m backtesting.cli reconcile --portfolio portfolio.json --days 30 \
    --out reports/rebalance/reconcile-{date}.md
```

- **Evidence:** the plan report's checksum, and a journal with the same
  price date that is marked `dry_run`, submitted no order and names this
  plan.
- **Plan:** `build_rebalance_plan` again from the report's own holdings,
  weights, rule, costs and tax settings, on prices up to the price date
  only (no look-ahead). The prices come from the snapshot archive that
  every refresh writes to `report_dir/snapshots/<price date>/`; when their
  checksum matches the report, the recomputation is exact. Without a
  matching archive it falls back to the current snapshots cut at the price
  date: an approximation, since adjusted prices change afterwards
  (dividends). Its differences are reported but do not fail the check.
- **Limits:** the limits recorded in the journal applied to the report's
  plan again, compared with the journal's orders and statuses. Journals
  from before the limit type was recorded are skipped with a note.

A difference above 1 EUR or 0.5 % (the larger) in an exact recomputation or
in the limits, or a problem with the evidence, makes the exit code 1.
`summary --reconcile portfolio.json` runs the same check for the summary's
days and adds its result to the summary (the weekly job does this). The
command reads files only: no network, no credentials, no order. Settings the
report does not record (Vorabpauschale, base rates, non-funds, and
`invest_cash` in reports before 2026-12-18) come from the portfolio file.
The archive takes about 0.5 MB per run.

### Signal report (read-only)

`signals` evaluates the portfolio backtest's decision rule at the last bar
the snapshots share: for each asset, whether it should be invested at the
next open, since when, its latest indicator values and its target weight.
With current quantities typed in by hand (`--holdings SPY=3,TLT=10`) and
`--cash`, it also estimates the orders that would reach the targets, priced
at the last close (exits, entries, and rebalancing beyond
`--rebalance-tolerance`, capped by the order and position limits). Sells are
listed before buys, as the backtest executes them.

```bash
.venv/bin/python -m backtesting.cli capture --ticker SPY --period 2y \
  --out data/backtests/live/spy-1d.json --overwrite
.venv/bin/python -m backtesting.cli signals \
  --snapshots data/backtests/live/spy-1d.json,data/backtests/live/tlt-1d.json \
  --report reports/signals/today.json
```

The report never contacts a broker, reads credentials or submits an order;
the verified `portfolio_signals` report records `"orders_submitted": false`.
It warns when the data is more than five days old or the snapshots end on
different dates, and marks a start date with `<` when the state already
held at the first bar with enough history. Tests check that the report
predicts exactly the position the portfolio backtest takes at the next bar.

`--signal-snapshots` works as in the portfolio backtest; such assets are
marked with `*`, and their state, start date and indicators are the
proxy's, while prices and order sizes are the traded asset's.

With `--stop-loss-pct`, entry orders show the stop the backtest would place
(estimated from the last close plus slippage). The report cannot see whether
a holding was stopped out; the holdings typed in are taken as the truth. An
asset that the signal keeps invested but that is not held gets an entry only
on a fresh BUY signal, as the backtest re-enters after a stop; otherwise it
is listed as waiting for one.

## Requirements

- Python 3.14 (the development version currently in use)
- Git
- Ollama running locally with the configured model, currently `qwen3:8b`
- Trading 212 demo API credentials for account-connected runs

## Setup

### 1. Clone

```bash
git clone https://github.com/vstayz1243-blip/trading_bot.git
cd trading_bot
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure credentials locally

Create `credentials.json` in the repository root:

```json
{
  "key": "YOUR_TRADING212_DEMO_API_KEY",
  "secret": "YOUR_TRADING212_DEMO_API_SECRET"
}
```

This file is ignored by Git. Never commit real API credentials, account data, tokens, or secrets. Use demo credentials only.

### 5. Start Ollama

```bash
ollama pull qwen3:8b
ollama list
```

The current agent configuration connects to `http://localhost:11434`.

## Run

Start the bot from the repository root:

```bash
python main.py --portfolio portfolio.json
```

By default `main.py` starts the daily rebalancing bot (`bot/rebalance_bot.py`):
on weekdays at `--run-at` (default 22:30 local time, after the Xetra close) it
runs `refresh` for the portfolio file, cuts every planned order to the
portfolio limits `PORTFOLIO_RISK_LIMITS` (`config/risk_limits.py`: at most
20 % of the depot value per order, capped at 2,500 EUR, and no buy above the
target weight + 5 points of the depot value, capped at 5,000 EUR; with stale
prices or an unusable depot value every order is `BLOCKED`; cut orders are
marked `LIMITED` or `BLOCKED`, and the journal records the limits that
applied) and writes a dry-run journal
`<report_dir>/dry-run-<date>.json`. Cash the plan meant to spend but the
limits left over buys the underweight assets that had no planned order,
largest shortfall first, up to their target value and within the same caps,
`min_order` and costs; these orders follow the planned ones with
`planned_quantity` 0 and the reason `added: cash left after limits`. A plan
without a buy adds nothing. The journal holds `cash_after` (after the planned
orders) and `cash_after_checked` (after the orders as checked, including fee
and tax), both rounded to cents, and each order's `fee`. A run before 18:00
Frankfurt time on the day of the last price (for example a manual `--once`
during trading hours) may plan with today's unfinished bar: it logs a warning
and sets `"provisional_prices": true`. Once the fixed position cap
(5,000 EUR) lies below an asset's target plus the band of the depot value
(for six equal weights from about 25,400 EUR), the run logs a warning and
the journal's `"position_cap_warning"` names the assets and the depot value
from which they can no longer reach their target (about 30,000 EUR); the
weekly summary repeats it. It only warns: the limits stay as they are until
a deliberate, approved change. It refuses to run unless `DRY_RUN` is
True, imports neither the broker client nor the order executor, reads no
credentials and sends no order. `--once` runs it a single time now; a run
that fails on a network outage is retried (see the launchd notes above). The
single-stock limits `RISK_LIMITS` (500 / 1,000 EUR) stay unchanged for the LLM
mode, order sizing, the execution layer and `--live-risk-limits`.

`python main.py --mode llm` starts the previous LLM-agent bot for one ticker
(`--ticker`, default `AAPL_US_EQ`; `--interval`, default 300 seconds), also
DRY_RUN only. This mode is **experimental**: the backtests found no support for
intraday single-stock decisions or the 5 % stop it uses (see
`docs/LIVE_BOT_REVIEW.md`), and it logs a warning on start. Its code is kept
unchanged for reference.

Do not run account-connected scripts unless you understand which API endpoints they call. Distinguish read-only diagnostics from scripts that can place or modify orders.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Default pytest discovery is scoped to `test/`. This deliberately excludes root-level and Ollama-local scripts that may require a running service, credentials, or external API access.

Unit tests should mock external services. CI must never require Trading 212 credentials, connect to a real account, or submit orders.

## Safety invariants

- Keep the API base URL restricted to the Trading 212 demo environment.
- Keep dry-run enabled by default.
- Keep demo order execution disabled by default.
- Never let an LLM response bypass deterministic risk validation.
- Do not automatically retry a write request when its execution status may be unknown.
- Preserve persistent execution locks when an order outcome is ambiguous.
- Require explicit reconciliation and manual review before clearing an uncertain execution state.
- Never store credentials or runtime execution state in Git.

## Development workflow

Use short-lived branches and pull requests:

- `feature/<short-description>` — new functionality
- `fix/<short-description>` — bug fixes
- `test/<short-description>` — tests
- `docs/<short-description>` — documentation
- `chore/<short-description>` — maintenance

Use Conventional Commits, for example:

- `feat: add portfolio exposure limit`
- `fix: reject stale market data`
- `test: cover stop-loss reconciliation`
- `docs: describe local setup`
- `chore: update CI dependencies`

See [CONTRIBUTING.md](CONTRIBUTING.md).
