# Abgleich: Live-Bot gegen Backtest-Befunde

Stand: 2026-12-10, Code auf `main` (`5668dfd`). Reine Leseanalyse: Am Bot,
an `DRY_RUN`, an den Limits und an der Ausführung wurde nichts geändert.
`credentials.json` und `.env` wurden nicht gelesen.

## Was der Bot heute tut

| Baustein | Umsetzung | Fundstelle |
|---|---|---|
| Instrument | eine Einzelaktie, `AAPL_US_EQ` | `main.py`, `config/settings.py` |
| Takt | alle 300 Sekunden | `main.py` |
| Daten | 3 Monate Tageskerzen und 5-Minuten-Kurse von Yahoo, nicht bereinigt (`auto_adjust=False`) | `services/market_data.py` |
| Indikatoren | SMA20, SMA50, EMA20, RSI14, ATR14 | `services/technical_indicators.py` |
| Entscheidung | drei LLM-Agenten (Ollama `qwen3:8b`, Temperatur 0,1): Technik, Portfolio, Risiko | `agents/`, `strategy/decision.py` |
| Regel | Kauf oder Verkauf nur, wenn Technik und Portfolio dasselbe sagen, der Risiko-Agent freigibt und die Konfidenz mindestens 0,65 beträgt | `strategy/decision.py` |
| Ordergröße | höchstens 500 € pro Order, 1.000 € pro Position | `config/risk_limits.py` |
| Stop | 5 % unter dem durchschnittlichen Einstand | `execution/order_executor.py` |
| Sicherheit | `DRY_RUN` fest auf `True`, Demo-Orders fest aus; weiterer Kauf nur mit nachweislich aktivem Stop | `config/settings.py`, `bot/trading_bot.py` |

## Abgleich

| Thema | Backtest-Befund | Live-Bot | Bewertung |
|---|---|---|---|
| Streuung | Vorteile zeigten sich nur auf Portfolio-Ebene über Anlageklassen; bei Einzeltiteln lag 50/200 in 19 von 25 Fällen bei der Rendite hinten | eine Einzelaktie | **widerspricht** |
| Entscheidungsregel | getestet wurden feste Regeln (50/200, SMA/RSI) mit Walk-Forward, Bootstrap und Steuern | LLM interpretiert Indikatoren | **nicht prüfbar**, siehe unten |
| Trendfilter überhaupt | nach Steuern kein Sharpe-Vorteil; „immer investiert“ vorn | Bot ist ein aktiver Ein- und Ausstiegs-Ansatz | **nicht gestützt** |
| Stop 5 % | verschlechterte jedes getestete Portfolio (Whipsaw, sofortiger Wiedereinstieg), senkte den Drawdown nie | 5 % unter Einstand | **widerspricht** |
| Takt | Backtests handeln einmal täglich zur nächsten Eröffnung | alle 5 Minuten auf Tagesindikatoren | **nicht gestützt**: rund 78 Entscheidungen pro Handelstag auf fast gleichen Daten |
| Steuern | jeder Verkauf mit Gewinn kostet sofort Steuer, Aufschub ist ein messbarer Vorteil | häufige Signalwechsel möglich | **Nachteil** |
| Datenbasis | bereinigte Kurse, geprüfte Snapshots | unbereinigte Kurse | **abweichend**: Splits verzerren die SMAs kurzzeitig |
| Sicherheitsmechanismen | nicht Gegenstand der Backtests | Dry-Run gesperrt, Limits, Stop-Prüfung vor Nachkauf | **gut, beibehalten** |

### Warum die LLM-Entscheidung nicht backtestbar ist

- **Nicht reproduzierbar:** Auch bei Temperatur 0,1 kann dieselbe Eingabe
  unterschiedliche Antworten liefern. Ein Backtest bräuchte für jeden Tag
  eine feste Antwort.
- **Blick in die Zukunft:** Das Modell kennt Kursverläufe aus seinen
  Trainingsdaten. Ein historischer Test mit ihm wäre verzerrt; nur ein
  Vorwärtstest ab heute wäre sauber.
- **Aufwand:** Drei Modellaufrufe pro Entscheidung über 20 Jahre
  Tagesdaten sind lokal kaum machbar.

Damit ist keine Aussage darüber möglich, ob die heutige Entscheidungslogik
etwas taugt. Die Backtests stützen sie nicht, sie können sie aber auch
nicht widerlegen.

## Vorschläge

Stand 2026-12-10: Vorschläge 1 bis 4 sind mit Stage 8 der Roadmap
umgesetzt. `main.py` startet standardmäßig den Rebalancing-Bot
(`bot/rebalance_bot.py`): feste Regel, einmal werktags nach Börsenschluss,
kein automatischer Stop, bereinigte Kurse aus den Snapshots, nur Dry-Run.
Der LLM-Bot bleibt mit `--mode llm` erhalten und ist unverändert; er gilt als experimentell und warnt beim Start.

Keiner davon ist umgesetzt. Alles, was Strategie, Stops oder Ausführung
betrifft, braucht deine ausdrückliche Freigabe.

1. **Entscheidung deterministisch machen:** Die Order-Absicht käme aus einer
   getesteten Regel, etwa dem vorhandenen Signal-Report. Nach den Befunden
   wäre das ein gestreutes ETF-Portfolio, immer investiert, mit seltenem
   Rebalancing. Das LLM könnte die Entscheidung erklären oder auf
   Plausibilität prüfen, aber nicht mehr selbst treffen.
2. **Takt auf einmal täglich** nach Börsenschluss, passend zu den
   Tagesindikatoren und zum Backtest.
3. **Stop-Regel überdenken:** Ein 5-%-Stop schadete in jedem Test. Stage 6
   der Roadmap hat auch weite Not-Stops getestet: Trailing-Stops von 5 bis
   25 % kosteten 0,5 bis 6 Prozentpunkte pro Jahr. Für ein gestreutes,
   immer investiertes Portfolio lautet die Empfehlung daher: kein
   automatischer Stop. Für die heutige Einzelaktie gilt das nicht
   automatisch, sie ist aber ohnehin nicht die empfohlene Anlage.
4. **Bereinigte Kurse** für die Indikatoren, wie im Backtest.
5. **Unverändert lassen:** `DRY_RUN`-Sperre, `MAX_ORDER_VALUE`,
   `MAX_POSITION_VALUE` und die Stop-Prüfung vor Nachkäufen.
