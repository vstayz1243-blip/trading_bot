# Roadmap: Backtesting

Stand: 2026-12-09, nach dem Merge von PR #3 (`9d07708` auf `main`).

## Ausgangslage

- **Werkzeuge:** Backtest, Optimierung, Walk-Forward, Portfolio-Backtest mit
  gemeinsamem Konto, Zinsen auf Cash, Stops, read-only Signal-Report.
  UCITS-Instrumente lassen sich mit Signalen aus US-ETFs handeln.
- **Befund 2007–2026, US-ETFs in USD:** 50/200 halbiert den Drawdown und hat
  in allen vier Portfolios einen Sharpe-Wert mindestens so hoch wie
  „immer investiert“, bringt aber weniger Rendite.
- **Befund 2011–2026, UCITS in EUR:** Hier liegt „immer investiert“ vorn
  (8,6 % p. a., Sharpe 0,78 gegen 5,7 % und 0,75 mit US-Signalen). Der
  Vorteil des Trendfilters hing an der Finanzkrise 2008, die in den
  UCITS-Daten fehlt.
- **Stops:** Ein 5-%-Stop verschlechtert jedes getestete Portfolio.

## Vorbereitung

- [ ] Neuen Branch von `main` anlegen. Der Branch
  `claude/next-stage-during-tests-87c77c` hat durch den Rebase-Merge andere
  Commit-SHAs als `main` und taugt nicht mehr als Basis.
- [ ] CI-Lauf auf `main` für `9d07708` prüfen.

## Stage 1: Aufräumen (klein)

- [ ] Eingecheckte `__pycache__`/`.pyc`-Dateien aus Git entfernen
  (zum Beispiel `services/strategy/__pycache__/`) und in `.gitignore`
  aufnehmen. Sie ändern sich bei jedem Testlauf.

## Stage 2: US-ETFs in Euro umrechnen (empfohlen als Nächstes)

**Ziel:** Das Portfolio aus Sicht eines Euro-Anlegers über 2007–2026
testen, Finanzkrise inklusive.

- [ ] EUR/USD-Kurs als Snapshot laden (Yahoo `EURUSD=X`).
- [ ] Funktion „Snapshot × Wechselkurs = Euro-Snapshot“: kein Blick in die
  Zukunft, an Tagen ohne Wechselkurs gilt der letzte bekannte Kurs. Die
  Herkunft wird im Snapshot festgehalten.
- [ ] Tests: konstanter Kurs ändert nur das Preisniveau, Lücken und
  Feiertage, keine Zukunftsdaten.
- [ ] Auswertung: 50/200 gegen „immer investiert“ in EUR, 2007–2026, mit
  Signalen aus USD- und aus EUR-Kursen.

**Frage, die beantwortet werden soll:** Lohnt sich die Absicherung in Euro
über einen vollen Zyklus?

## Stage 3: Ist der Unterschied echt oder Zufall?

- [ ] Block-Bootstrap über die täglichen Renditen. Es werden zusammenhängende
  Abschnitte gezogen, damit Zusammenhänge zwischen aufeinanderfolgenden
  Tagen erhalten bleiben.
- [ ] Konfidenzintervalle für Sharpe-Differenz, Rendite und Drawdown,
  Strategie gegen Benchmark.
- [ ] Eigener CLI-Befehl und Report; reproduzierbar über einen festen Seed.

**Frage:** Ist „Trendfilter ja oder nein“ eine Datenfrage oder
Geschmackssache?

## Stage 4: Momentum-Rotation (erst nach Stage 2 und 3)

- [ ] Portfolio-Strategie, die Gewichte über Titel hinweg vergibt: monatlich
  die stärksten Anlageklassen der letzten 6–12 Monate, mit absolutem Filter
  (Cash, wenn nichts steigt).
- [ ] Größter Umbau der Liste, weil bisher jeder Titel für sich entscheidet.
- [ ] Prüfung mit Walk-Forward, Bootstrap, US- und Euro-Daten.

Ob sich der Aufwand lohnt, entscheiden die Ergebnisse aus Stage 2 und 3.

## Offene Entscheidungen (beim Nutzer)

1. **Handelbarkeit bei Trading 212:** Welche der sechs UCITS-Instrumente
   (IUSA.DE, EXSA.DE, IQQE.DE, IBCL.DE, 4GLD.DE, EXH1.DE) sind verfügbar?
   Nicht geprüft.
2. **Stop-Regel im Live-Executor:** Soll der 5-%-Stop für einen Trendfolger
   anders aussehen, etwa als weiter Not-Stop? Keine Änderung ohne
   ausdrückliche Freigabe.
3. **Tägliches Signal-Tracking:** Geplanter Lauf des Signal-Reports? Nur mit
   ausdrücklicher Freigabe, weil es eine dauerhafte Einrichtung ist.

## Feste Regeln

- `DRY_RUN` bleibt `True`; es werden keine Orders gesendet.
- Risiko-Limits (`MAX_ORDER_VALUE`, `MAX_POSITION_VALUE`) und
  Ausführungssicherungen bleiben unverändert.
- Commit und Push nur nach ausdrücklicher Freigabe.
