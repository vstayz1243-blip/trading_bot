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

## Zeitplan

**Nacht 2026-12-09:** Stage 1 und Stage 2 umsetzen, testen und auswerten;
alles bleibt uncommittet auf `claude/roadmap-next-stages`.

**Später am 2026-12-09:** Stage 1 und 2 committet (`450bad4`). Stage 3
umgesetzt und ausgewertet, uncommittet.

**2026-12-10:** Stage 3 committet (`a564fcb`), PR #4 offen. Steuer-Stage
(3b) umgesetzt und ausgewertet, uncommittet. Danach entscheiden, ob
Stage 4 sich lohnt.

## Vorbereitung

- [x] Neuen Branch von `main` anlegen (`claude/roadmap-next-stages`). Der Branch
  `claude/next-stage-during-tests-87c77c` hat durch den Rebase-Merge andere
  Commit-SHAs als `main` und taugt nicht mehr als Basis.
- [x] CI-Lauf auf `main` für `9d07708` prüfen (grün).

## Stage 1: Aufräumen (klein)

- [x] Die eingecheckte Datei
  `services/strategy/__pycache__/__init__.cpython-314.pyc` aus Git
  entfernen. `.gitignore` schließt `.pyc` bereits aus; die Datei war vorher
  eingecheckt worden und änderte sich bei jedem Testlauf.

## Stage 2: US-ETFs in Euro umrechnen (erledigt)

**Ziel:** Das Portfolio aus Sicht eines Euro-Anlegers über 2007–2026
testen, Finanzkrise inklusive.

- [x] EUR/USD-Kurs als Snapshot laden (Yahoo `EURUSD=X`). Yahoo hat 2008
  fünf falsche Einzeltage mit Sprüngen bis 17 %; `--repair-ohlc` entfernt
  solche isolierten Ausreißer jetzt und hält das im Snapshot fest.
- [x] `convert-currency`: Snapshot ÷ Wechselkurs = Euro-Snapshot. Kurs vom
  selben Tag oder dem letzten davor, nie ein späterer; Herkunft und
  Prüfsumme des FX-Snapshots stehen im Snapshot.
- [x] Tests: Feiertagslücken, konstanter Kurs lässt Renditen gleich,
  Hin- und Rückrechnung, Balken vor dem ersten Kurs, CLI.
- [x] Auswertung 10/2005–11/2026 (sechs US-ETFs in EUR, 1 % Zins auf Cash):

| Variante | p. a. | max. DD | Sharpe | 2008 | Covid | 2022 |
|---|---:|---:|---:|---:|---:|---:|
| 50/200, Signale aus EUR-Kursen | 6,9 % | 20 % | 0,69 | +3 % | −16 % | +7 % |
| 50/200, Signale aus USD-Kursen | 6,7 % | 18 % | 0,67 | −6 % | −14 % | +9 % |
| immer investiert (EUR) | 8,7 % | 29 % | 0,61 | −28 % | −24 % | +1 % |
| 50/200 in USD (Vergleich) | 6,6 % | 18 % | 0,71 | −3 % | −14 % | +3 % |
| immer investiert (USD) | 8,3 % | 41 % | 0,62 | −35 % | −25 % | −14 % |

**Antwort:** Über den vollen Zyklus ja, als Versicherung: In Euro senkt
50/200 den Drawdown von 29 auf 18–20 % und hebt den Sharpe-Wert leicht
(0,67–0,69 gegen 0,61), kostet aber rund 2 Prozentpunkte Rendite pro Jahr.
Das gilt für alle vier geprüften SMA-Paare und in allen drei Teilzeiträumen
(2005–11, 2012–18, 2019–26). Der Euro dämpft „immer investiert“ deutlich
(Drawdown 29 statt 41 %), weil der Dollar in Krisen steigt.

**Offen:** Der schwächere Befund mit echten UCITS-Produkten ab 2011 kommt
eher von anderen Indizes (Europa statt EAFE, Euro- statt US-Anleihen,
Europa-Energie) als von der Währung. Ob USD- oder EUR-Signale besser sind,
ist nicht zu unterscheiden.

## Stage 3: Ist der Unterschied echt oder Zufall? (erledigt)

- [x] Block-Bootstrap über die täglichen Renditen (`backtesting/bootstrap.py`):
  gepaart (Strategie und Benchmark mit denselben Tagen), zusammenhängende
  Blöcke (Standard 63 Tage, circular), Perzentil-Intervalle.
- [x] Konfidenzintervalle für Rendite p. a., Sharpe und max. Drawdown,
  jeweils Strategie, Benchmark und Differenz, dazu der Anteil der
  Stichproben, in denen die Strategie besser war.
- [x] CLI `bootstrap --portfolio-report …` mit verifiziertem Report
  (`portfolio_bootstrap`), fester Seed (Standard 0), 15 Tests.
- [x] Auswertung 10/2005–11/2026, sechs Anlageklassen, 50/200, 2000
  Stichproben, 95-%-Intervalle der Differenz Strategie − immer investiert:

| Portfolio | Rendite p. a. | Sharpe | max. Drawdown |
|---|---|---|---|
| EUR, Signale aus EUR | −1,8 [−4,9; +1,5], besser in 13 % | +0,08 [−0,15; +0,33], besser in 73 % | −9,1 [−18,6; +0,1], besser in 97 % |
| EUR, Signale aus USD | −2,1 [−5,2; +1,1], besser in 10 % | +0,05 [−0,16; +0,28], besser in 66 % | −10,5 [−19,8; −0,6], besser in 98 % |
| USD | −1,7 [−5,9; +2,7], besser in 21 % | +0,10 [−0,21; +0,41], besser in 68 % | −23,0 [−33,2; −1,9], besser in 99 % |

Blocklängen 21, 126 und 252 sowie ein anderer Seed ändern das Bild nicht
(Sharpe besser in 66–77 %, Drawdown in 97–100 % der Stichproben).

**Antwort:** Der Sharpe-Vorteil des Trendfilters ist **nicht belastbar**,
das Intervall schließt null klar ein. Ebenso wenig sicher sind die
Renditekosten. Belastbar ist nur der **kleinere maximale Drawdown**, in USD
deutlich, in EUR knapp. „Trendfilter ja oder nein“ ist damit
Geschmackssache: Er tauscht etwa 2 Prozentpunkte erwartete Rendite gegen
einen flacheren schlechtesten Verlauf, nicht gegen eine bessere Strategie.

## Stage 3b: Steuern (erledigt, uncommittet)

**Ziel:** Netto-Vergleich für einen Anleger in Deutschland. Ein Modell,
keine Steuerberatung.

- [x] `backtesting/taxes.py`: Abgeltungssteuer 26,375 % (ohne
  Kirchensteuer), Einbehalt bei jedem Verkauf mit Gewinn und auf Zinsen,
  FIFO, Teilfreistellung je Titel, Sparerpauschbetrag pro Kalenderjahr,
  Verlusttopf mit Erstattung im selben Jahr und Vortrag.
- [x] Portfolio-Backtest, CPU-Task, Report und CLI (`portfolio --tax`,
  `--tax-exemptions`, `--tax-allowance`, `--tax-rate`). Strategie und
  Benchmark werden gleich besteuert. Zusätzlich: Steuer bei Verkauf aller
  Positionen am Ende und Netto-Rendite danach.
- [x] Nicht modelliert: Vorabpauschale, Steuer auf Ausschüttungen,
  Kirchensteuer, Steuerfreiheit von Gold-ETCs nach einem Jahr. Fondskosten
  (TER) stecken bereits in den Kursen.
- [x] Auswertung 10/2005–11/2026, sechs US-ETFs in EUR, 100.000 €
  Startkapital, 1 % Zins auf Cash, Teilfreistellung 30 % für Aktien-ETFs
  und 0 % für TLT und GLD, ohne Freibetrag (gilt, wenn er schon anderweitig
  genutzt ist), Rendite p. a.:

| Rebalancing | Variante | ohne Steuer | mit Steuer, ohne Endverkauf | nach Endverkauf |
|---|---|---:|---:|---:|
| monatlich | 50/200 | 6,9 % | 5,7 % | 5,5 % |
| monatlich | immer investiert | 8,7 % | 7,4 % | 7,2 % |
| jährlich | 50/200 | 7,1 % | 5,9 % | 5,7 % |
| jährlich | immer investiert | 8,9 % | 8,3 % | 7,7 % |

Mit Signalen aus USD-Kursen liegt 50/200 jeweils weitere 0,1–0,3 Punkte
darunter. Mit 1.000 € Freibetrag ändert sich der Abstand um weniger als
0,2 Punkte.

Bootstrap der Differenz 50/200 − immer investiert, jährliches Rebalancing,
mit Steuer: Rendite −2,4 Punkte [−5,3; +0,7], Strategie besser in 6 %;
Sharpe −0,01 [−0,23; +0,23], besser in 43 %; Drawdown −7,9 Punkte
[−15,4; +3,1], besser in 91 %.

**Antwort:** Nach Steuern wird der Trendfilter nicht besser, eher
schlechter. Bei monatlichem Rebalancing zahlt auch „immer investiert“
laufend Steuern, der Abstand bleibt bei etwa 1,6–1,8 Punkten. Beim
realistischeren jährlichen Rebalancing schiebt „immer investiert“ die
Steuer auf: Der Abstand wächst auf 2,0 Punkte nach Endverkauf und
2,4 Punkte, solange nicht verkauft wird. Der kleine Sharpe-Vorteil
verschwindet ganz. Es bleibt nur der flachere schlechteste Verlauf,
und auch der ist nach Steuern nicht mehr signifikant.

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
