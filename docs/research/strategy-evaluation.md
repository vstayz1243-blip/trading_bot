# Forschungsstand: Einzeltitel-Strategien (Branch `feat/strategy-optimization`)

Stand: 14.12.2026. Dieses Dokument hält fest, was der Branch
`feat/strategy-optimization` untersucht hat und warum er **nicht** in den
Live-Pfad übernommen wird.

## Was auf dem Branch liegt

| Commit | Inhalt |
|---|---|
| `b602a08` | Parameter-Grid (`optimize`): jede Kombination als eigener BACKTEST-Task, Ranking mit `min_trades`, Report als `in_sample_only` markiert |
| `a8f1e1f` | Walk-Forward (`walkforward`), Strategie-Registry (`--strategy`), Donchian-Breakout |
| `d9af78f` | Live-nahe Limits und Stop-Loss im Backtest (`--live-risk-limits` liest `RISK_LIMITS`, ändert sie nicht) |

Der Branch zweigt vor dem heutigen `main` ab; `main` hat inzwischen ein
eigenes `backtesting/walk_forward.py` für das Portfolio. Breakout,
Registry und Einzeltitel-Grid sind nicht auf `main`.

## Daten und Vorgehen

- Tageskerzen AAPL, MSFT, SPY, JNJ, 08.12.2021 bis 07.12.2026 (je 1254
  Kerzen, Yahoo, angepasste Kurse). Die unfertige Kerze des Abrufs wurde
  verworfen.
- Kosten: 0,1 % Gebühr und 0,05 % Slippage je Seite, Ausführung zur
  Eröffnung der nächsten Kerze.
- Walk-Forward: Grid nur auf dem Trainingsfenster, die beste Kombination
  (Sharpe, mindestens 5 Trades) wird auf dem folgenden Testjahr gehandelt.
  Warm-up ohne Handel, offene Position am Fensterende zum
  Liquidationswert geschlossen.
- SMA/RSI: 36 Kombinationen (fast 5/10/20 × slow 50/100 × RSI 7/14 ×
  Entry 30/40/50). Donchian-Breakout: 24 Kombinationen (Entry 10/20/40/55
  × Exit 10/20 × Trendfilter 0/100/200).

## Ergebnisse out-of-sample

Rendite (Sharpe) im Testzeitraum; Buy & Hold ohne Kosten ab der ersten
möglichen Ausführung.

**3 Jahre Training / 1 Jahr Test** (2 Fenster, Test 12/2024 bis 12/2026):

| Ticker | Breakout | SMA/RSI | Buy & Hold |
|---|---:|---:|---:|
| AAPL | +11,1 % (0,47) | +3,4 % (0,21) | +42,7 % (0,76) |
| MSFT | −19,3 % (−0,67) | +3,4 % (0,24) | +3,7 % (0,21) |
| SPY | +11,1 % (0,60) | −5,7 % (−0,31) | +21,6 % (0,66) |
| JNJ | +27,8 % (1,04) | +5,7 % (0,34) | +91,5 % (1,72) |

**2 Jahre Training / 1 Jahr Test** (3 Fenster, Test 12/2023 bis 12/2026):

| Ticker | Breakout | SMA/RSI | Buy & Hold |
|---|---:|---:|---:|
| AAPL | +2,3 % (0,13) | +16,2 % (0,47) | +83,3 % (0,88) |
| MSFT | −5,7 % (−0,02) | +6,7 % (0,27) | +26,5 % (0,42) |
| SPY | +17,6 % (0,65) | +1,6 % (0,11) | +62,0 % (1,08) |
| JNJ | +44,8 % (0,99) | +3,5 % (0,19) | +87,7 % (1,22) |

Weitere Befunde:

- **SMA/RSI ist überangepasst:** Der Sharpe out-of-sample lag meist bei 15
  bis 50 % des In-sample-Werts, zweimal unter null. Die Parameter wechselten
  fast in jedem Fenster.
- **Breakout hält besser:** Das Verhältnis OOS zu IS lag bei SPY bei 0,5 bis
  0,6, bei JNJ über 1. Bei MSFT (seitwärts) brachte es Fehlausbrüche und
  −19 %.
- **Gegen Buy & Hold verlieren beide** überall bei der Rendite. Beim Sharpe
  sind sie höchstens gleichauf. Vorteil ist nur ein kleinerer Drawdown, weil
  die Strategien oft nicht investiert sind.
- **Die Basis ist dünn:** 2 bis 3 Testfenster und 4 bis 18 Trades pro
  Ticker. Das sind Tendenzen, keine belastbaren Belege.

## Entscheidung

- Breakout, Registry und Einzeltitel-Grid gehen **nicht** in den Live-Pfad.
  Der Live-Bot bleibt beim statischen Rebalancing (Roadmap Stage 5/10).
- Der Branch existiert nur noch lokal auf dem Mac (`feat/strategy-optimization`
  und die Sicherung `backup/feat/strategy-optimization`), nicht mehr auf
  GitHub. Er bleibt als Forschungsstand liegen und wird nicht gemergt.
- Für Stage 4 (Momentum-Rotation) wird die Registry nicht gebraucht: Die
  Rotation vergibt Gewichte über das ganze Portfolio und baut auf dem
  Portfolio-Backtest von `main` auf, nicht auf Einzeltitel-Signalen.
- Wieder aufnehmen nur mit deutlich mehr Daten (10+ Jahre, mehr Ticker, 5+
  Testfenster) und einer vorher festgelegten Hypothese.
