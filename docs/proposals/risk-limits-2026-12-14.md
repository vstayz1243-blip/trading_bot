# Vorschlag: Risikolimits für das Rebalancing-Portfolio

Stand: 2026-12-14, Code-Stand `94a3ff1`. Reiner Vorschlag: **An
`DRY_RUN`, `MIN_CONFIDENCE`, `MAX_ORDER_VALUE`, `MAX_POSITION_VALUE` und an
der Ausführung wurde nichts geändert.** Eine Änderung der Limits braucht
Daniels ausdrückliche Entscheidung. `credentials.json` und `.env` wurden
nicht gelesen, keine Broker-API wurde kontaktiert, `main.py` lief nicht.

## Problem

Die zentralen `RISK_LIMITS` (`config/risk_limits.py`) wurden für den
LLM-Modus mit einer Einzelaktie gemacht: höchstens 500 € pro Order und
1.000 € pro Position. Der Rebalancing-Bot (`bot/rebalance_bot.py`) nutzt
dieselben Limits für ein Portfolio aus sechs UCITS-ETFs. Jede geplante
Kauforder wird dadurch gekürzt (`LIMITED`).

Weil der Bot im Dry-Run nichts ausführt, ändert sich der Bestand nicht,
und das Journal zeigt jeden Tag dieselbe Kürzung (identisch am 2026-12-11
und 2026-12-14). Die Frage ist daher: Wie viele Läufe bräuchte das
Rebalancing, **wenn** die gekürzten Orders ausgeführt würden?

## Ausgangslage laut Journal vom 2026-12-14

Quelle: `reports/rebalance/rebalance-2026-12-14.json` und
`dry-run-2026-12-14.json` (Kurse vom Schluss 2026-12-14, nicht veraltet).

| Größe | Wert |
|---|---|
| Depotwert (Equity) | 4.940,92 € |
| davon Cash | 4.940,92 € (100 %) |
| Positionen | keine |
| letztes Rebalancing | keines bekannt, Plan daher fällig |
| Regel | Band 3 %, jährlich, Verkäufe erlaubt, `invest_cash` |
| Kosten | Gebühr 0 %, Slippage 0,1 % |

| ETF | Ziel | Ziel in € | geplant | nach Limits | Status |
|---|---|---|---|---|---|
| IUSA.DE | 16,67 % | 823,65 | 823,65 | 500,00 | LIMITED (`max_order_value 500`) |
| EXSA.DE | 16,67 % | 823,65 | 823,65 | 500,00 | LIMITED |
| IBC3.DE | 16,67 % | 823,65 | 823,65 | 500,00 | LIMITED |
| IBCL.DE | 16,67 % | 823,65 | 823,65 | 500,00 | LIMITED |
| 4GLD.DE | 16,66 % | 823,16 | 823,16 | 500,00 | LIMITED |
| EXH1.DE | 16,66 % | 823,16 | 823,16 | 500,00 | LIMITED |
| **Summe** | | | **4.940,92** | **3.000,00** | 1.940,92 € bleiben liegen |

## Methode

Neues Hilfsmodul `backtesting/limit_analysis.py` (`runs_to_complete`):
Jeder Lauf plant wie `backtesting/rebalance.py` (Verkäufe über dem Band
zurück aufs Ziel, Cash kauft die untergewichteten ETFs), kürzt wie
`apply_risk_limits` (Verkäufe zuerst, Kauf höchstens bis zum
Positionslimit, Käufe auf das vorhandene Cash skaliert) und unterstellt,
dass die gekürzten Orders zum Kurs des Laufs gefüllt werden. Gezählt wird
bis zum ersten Lauf, den die Limits nicht mehr kürzen. „nie“ heißt: Ein
Lauf führt nichts mehr aus, weil das Positionslimit unter dem Zielwert
liegt.

Vereinfachungen: Kurse bleiben zwischen den Läufen gleich, Steuern sind
nicht berücksichtigt (sie verringern nur den Erlös von Verkäufen), der
Plan gilt in jedem Lauf als fällig. Das Modul ist rein rechnend, wird von
`bot/`, `main.py` und `execution/` nicht importiert (per Test geprüft) und
ändert an den Limits nichts.

Szenarien: heute (4.940,92 € Cash), Aufbau aus Cash bei 10.000 / 25.000 /
50.000 €, sowie ein investiertes Depot, in dem Gold auf 25 % gelaufen ist
und die übrigen fünf ETFs bei je 15 % liegen.

## Läufe bis zum vollständigen Rebalancing

| Design | heute 4.941 € | Aufbau 10.000 € | Aufbau 25.000 € | Aufbau 50.000 € | Drift 10.000 € | Drift 25.000 € |
|---|---|---|---|---|---|---|
| **Ist:** 500 € / 1.000 € | **2** | nie | nie | nie | nie | nie |
| (a) fest 1.000 € / 2.000 € | 1 | 2 | nie | nie | 1 | nie |
| (a') fest 2.500 € / 5.000 € | 1 | 1 | 2 | nie | 1 | 1 |
| (b) 20 % je Order / Ziel + 5 pp je Position | 1 | 1 | 1 | 1 | 1 | 1 |
| (b') 10 % je Order / Ziel + 5 pp je Position | 2 | 2 | 2 | 2 | 1 | 1 |
| (c) wie (b), gedeckelt auf 2.500 € / 5.000 € | 1 | 1 | 2 | nie | 1 | 1 |

Faustregeln, bei sechs gleichen Zielen von 16,67 %:

- Ein fester Positionsdeckel `P` blockiert das Rebalancing dauerhaft, sobald
  der Depotwert `P / 0,1667` übersteigt: heute ab **rund 6.000 €**, bei
  2.000 € ab 12.000 €, bei 5.000 € ab 30.000 €. Bei Drift ist es früher,
  weil schon Positionen unter dem Ziel über dem Deckel liegen können.
- Ein Orderdeckel `O` schafft den Aufbau aus Cash in einem Lauf bis zu
  einem Depotwert von `O / 0,1667`: heute bis 3.000 €.
- Prozentlimits hängen nicht vom Depotwert ab. Ein Orderlimit über dem
  größten Zielgewicht (hier 20 % > 16,67 %) braucht immer einen Lauf.

Das heutige Depot würde also mit den aktuellen Limits in **zwei Läufen**
fertig. Das eigentliche Problem kommt mit dem Wachstum: Ab etwa 6.000 €
Depotwert (Sparplan, Kursgewinne) erreicht keine Position mehr ihr Ziel.

## Optionen

### 0. Limits beibehalten

- **Pro:** Keine Änderung an Sicherheitscode, kleinster möglicher Schaden
  pro Tag.
- **Contra:** Heute 2 Läufe, ab rund 6.000 € Depotwert nie fertig. Der Bot
  hält dann dauerhaft Cash und weicht von der getesteten Regel ab; die
  Backtests („immer investiert“) gelten nicht mehr.

### (a) Höhere feste EUR-Limits

Beispiel 1.000 € / 2.000 € oder 2.500 € / 5.000 €.

- **Pro:** Minimale Änderung (zwei Zahlen), leicht zu verstehen, absoluter
  Schaden pro Order klar begrenzt.
- **Contra:** Muss mit dem Depot mitwachsen, sonst tritt dasselbe Problem
  später wieder auf. Wirkt zugleich auf den LLM-Modus
  (`bot/runtime.py`, `bot/trading_bot.py`, `services/order_sizing.py`) und
  auf `--live-risk-limits` der Backtest-CLI; dort würde eine Einzelaktie
  dann bis 2.000 € oder 5.000 € erlaubt. `test/test_config.py` prüft die
  alten Werte ausdrücklich.

### (b) Limits in Prozent des Depotwerts

Order höchstens 20 % des Depotwerts, Position höchstens Zielgewicht + 5
Prozentpunkte (Band 3 pp + 2 pp Reserve).

- **Pro:** Skaliert mit dem Depot, passt zur Regel (Zielgewicht + Band),
  heute und in allen Szenarien ein Lauf. Eine Position über Ziel + Band
  ist ohnehin ein Fehler der Planung und wird weiter gekürzt.
- **Contra:** Die Limits hängen am berechneten Depotwert. Ein Datenfehler
  (falscher Bestand, Kursspitze) bläht den Depotwert und damit die Limits
  auf; genau gegen solche Fehler sollen Limits schützen. Kein absoluter
  Deckel mehr.

### (c) Eigene Portfolio-Limits für den Rebalancing-Bot: Prozent mit absolutem Deckel

Wie (b), aber jede Grenze zusätzlich mit einem festen Deckel (Vorschlag
2.500 € pro Order, 5.000 € pro Position). Neue, getrennte Konstante
`PORTFOLIO_RISK_LIMITS`; die bestehenden `RISK_LIMITS` (500 € / 1.000 €)
bleiben für den LLM-Modus unverändert.

- **Pro:** Heute ein Lauf, bis 15.000 € Depotwert ein Lauf, bis 30.000 €
  höchstens zwei. Ein aufgeblähter Depotwert kann höchstens 2.500 € pro
  Order auslösen. Der LLM-Modus und seine Tests bleiben unberührt.
  Die Kürzung bleibt im Journal sichtbar (`LIMITED`).
- **Contra:** Zwei Limit-Sätze statt einem. Die Deckel müssen bewusst
  angehoben werden, wenn das Depot über rund 30.000 € wächst (dann
  meldet das Journal wieder `LIMITED`/`BLOCKED`, was hier gewollt ist: ein
  Signal für eine menschliche Entscheidung). Mehr Code im
  sicherheitsrelevanten Teil des Bots.

### Weitere geprüfte Variante: kleineres Prozentlimit (b')

10 % pro Order verteilt den Aufbau auf zwei Läufe (Kursrisiko eines
einzelnen Tages halbiert), braucht für reine Drift-Korrekturen aber auch
nur einen Lauf. Sinnvoll, falls ein gestaffelter Einstieg gewünscht ist.

## Empfehlung

**Option (c)**: getrennte Portfolio-Limits für den Rebalancing-Bot, 20 %
des Depotwerts pro Order und Zielgewicht + 5 pp pro Position, gedeckelt
auf 2.500 € pro Order und 5.000 € pro Position. `RISK_LIMITS`,
`MIN_CONFIDENCE` und `DRY_RUN` bleiben unverändert.

Begründung: Sie löst das Wachstumsproblem bis rund 30.000 € Depotwert,
schützt gegen falsch berechnete Depotwerte durch feste Deckel und trennt
die Limits nach Strategie, statt die Einzelaktien-Limits des LLM-Modus
mit anzuheben. Die Käufe sind zusätzlich schon durch das vorhandene Cash
begrenzt (der Plan leiht nie), Verkäufe durch den Bestand.

**Umgesetzt nach Daniels Freigabe vom 14.12.2026** („Ja, als eigener PR“),
mit genau diesen Werten (20 %, 5 pp, 2.500 €, 5.000 €). Zusätzlich blockiert
der Bot bei veralteten Kursen oder unbrauchbarem Depotwert jede Order, und
das Journal hält die wirksamen Grenzen pro Order fest.

## Diff, der für Option (c) nötig wäre (ursprünglicher Entwurf)

```diff
--- a/config/risk_limits.py
+++ b/config/risk_limits.py
@@
 RISK_LIMITS = RiskLimits()
+
+
+@dataclass(frozen=True, slots=True)
+class PortfolioRiskLimits:
+    """Limits of the rebalancing bot: a share of the depot value, capped.
+
+    An order may not exceed ``max_order_pct`` of the depot value, a buy may
+    not lift a position above its target weight plus
+    ``max_position_over_target``; the fixed EUR values cap both, so a wrong
+    depot value cannot inflate the limits.
+    """
+
+    max_order_pct: float = 0.20
+    max_position_over_target: float = 0.05
+    max_order_value: float = 2500.0
+    max_position_value: float = 5000.0
+    quantity_precision: int = 6
+
+    def __post_init__(self) -> None:
+        for name in (
+            "max_order_pct",
+            "max_position_over_target",
+            "max_order_value",
+            "max_position_value",
+        ):
+            value = getattr(self, name)
+            if (
+                isinstance(value, bool)
+                or not isinstance(value, (int, float))
+                or not math.isfinite(value)
+                or value <= 0
+            ):
+                raise ValueError(f"{name} must be a positive finite number.")
+        if self.max_order_pct > 1 or self.max_position_over_target > 1:
+            raise ValueError("percent limits must be at most 1.")
+        if (
+            isinstance(self.quantity_precision, bool)
+            or not isinstance(self.quantity_precision, int)
+            or self.quantity_precision < 0
+        ):
+            raise ValueError("quantity_precision must be a non-negative integer.")
+
+    def order_cap(self, equity: float) -> float:
+        return min(self.max_order_value, self.max_order_pct * max(equity, 0.0))
+
+    def position_cap(self, equity: float, target_weight: float) -> float:
+        return min(
+            self.max_position_value,
+            (target_weight + self.max_position_over_target) * max(equity, 0.0),
+        )
+
+
+PORTFOLIO_RISK_LIMITS = PortfolioRiskLimits()
--- a/bot/rebalance_bot.py
+++ b/bot/rebalance_bot.py
@@
-from config.risk_limits import RISK_LIMITS, RiskLimits
+from config.risk_limits import (
+    PORTFOLIO_RISK_LIMITS,
+    RISK_LIMITS,
+    PortfolioRiskLimits,
+    RiskLimits,
+)
@@
+def _caps(plan: RebalancePlan, limits) -> tuple[float, dict[str, float]]:
+    """Order cap and position caps of ``limits`` for this plan."""
+    if isinstance(limits, PortfolioRiskLimits):
+        return limits.order_cap(plan.equity), {
+            row.asset: limits.position_cap(plan.equity, row.target_weight)
+            for row in plan.rows
+        }
+    return limits.max_order_value, {
+        row.asset: limits.max_position_value for row in plan.rows
+    }
+
+
 def apply_risk_limits(
-    plan: RebalancePlan, limits: RiskLimits = RISK_LIMITS
+    plan: RebalancePlan,
+    limits: RiskLimits | PortfolioRiskLimits = PORTFOLIO_RISK_LIMITS,
 ) -> tuple[CheckedOrder, ...]:
@@
     values = {row.asset: row.value for row in plan.rows}
+    order_cap, position_caps = _caps(plan, limits)
     step = 10 ** -limits.quantity_precision
@@ (sales)
-        notional = min(order.notional, limits.max_order_value)
+        notional = min(order.notional, order_cap)
         if notional < order.notional:
-            reasons.append(f"max_order_value {limits.max_order_value:g}")
+            reasons.append(f"max_order_value {order_cap:.2f}")
@@ (buys)
-        notional = min(order.notional, limits.max_order_value)
+        notional = min(order.notional, order_cap)
         if notional < order.notional:
-            reasons.append(f"max_order_value {limits.max_order_value:g}")
-        room = max(limits.max_position_value - values.get(order.asset, 0.0), 0.0)
+            reasons.append(f"max_order_value {order_cap:.2f}")
+        cap = position_caps.get(order.asset, 0.0)
+        room = max(cap - values.get(order.asset, 0.0), 0.0)
         if notional > room:
             notional = room
-            reasons.append(f"max_position_value {limits.max_position_value:g}")
+            reasons.append(f"max_position_value {cap:.2f}")
@@ class RebalanceBot.__init__
-        limits: RiskLimits = RISK_LIMITS,
+        limits: RiskLimits | PortfolioRiskLimits = PORTFOLIO_RISK_LIMITS,
@@ RebalanceBot.run_once (journal)
-            "risk_limits": {
-                "max_order_value": self.limits.max_order_value,
-                "max_position_value": self.limits.max_position_value,
-            },
+            "risk_limits": _limits_journal(plan, self.limits),
```

Dazu (ebenfalls nicht umgesetzt):

- `_limits_journal` schreibt die Konfiguration und die für diesen Plan
  wirksamen Grenzen ins Journal (`order_cap`, `position_caps` je ETF), damit
  jede Kürzung nachvollziehbar bleibt.
- Tests: `test/test_config.py` prüft die Defaults und die Validierung von
  `PortfolioRiskLimits` und weiterhin `RISK_LIMITS` = 500 € / 1.000 €;
  `test/test_rebalance_bot.py` übergibt bei den bestehenden Tests weiter
  explizit `RiskLimits(500, 1000)` und bekommt neue Fälle für Prozent-Cap,
  Deckel und das heutige Szenario (6 × 823 € → alles `OK`).
- `bot/runtime.py`, `bot/trading_bot.py`, `services/order_sizing.py`,
  `execution/` und `backtesting/cli.py --live-risk-limits` bleiben
  unverändert und nutzen weiter `RISK_LIMITS`.
- Der Rebalancing-Bot bleibt im Dry-Run; `_check_dry_run` und
  `orders_submitted: false` werden nicht angefasst.

## Nachrechnen

```python
from backtesting.limit_analysis import LimitDesign, runs_to_complete

weights = {"IUSA.DE": 0.1667, "EXSA.DE": 0.1667, "IBC3.DE": 0.1667,
           "IBCL.DE": 0.1667, "4GLD.DE": 0.1666, "EXH1.DE": 0.1666}
empty = {asset: 0.0 for asset in weights}
option_c = LimitDesign(2500, 5000, max_order_pct=0.20, max_position_over_target=0.05)
runs_to_complete(empty, 4940.92, weights, LimitDesign(500, 1000),
                 slippage_rate=0.001).runs_needed   # 2
runs_to_complete(empty, 4940.92, weights, option_c,
                 slippage_rate=0.001).runs_needed   # 1
```
