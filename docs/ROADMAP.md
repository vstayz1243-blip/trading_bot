# Roadmap

Stand: 2026-12-18, nach dem Merge von PR #21 (`33a06e0` auf `main`).
Begonnen als Backtesting-Roadmap; seit Stage 8 auch Rebalancing-Bot und
Dry-Run-Betrieb.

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

**2026-12-10:** Stage 3 und 3b in `main` gemergt (PR #4), Live-Bot-Abgleich
und Stage 5 ebenfalls (PR #5). Auf `claude/stops-and-rebalance-report`:
Stage 6 (Not-Stop) und Stage 7 (Rebalancing-Report), PR offen.

**2026-12-14:** Stage 4 (Momentum-Rotation) als reine Forschung umgesetzt
und ausgewertet; nicht an Bot oder Ausführung angeschlossen.

**2026-12-11 bis 2026-12-18:** Dry-Run-Betrieb läuft. Der launchd-Job
`com.tradingbot.rebalance` plant werktags um 22:30 aus dem
Trading-212-Bestand (nur lesend) mit 500 € Sparrate im Monat; alle Läufe
erfolgreich, ein Wiederholungsversuch am 16.12. (Yahoo ohne EXSA-Kurse).
Seit 18.12. schreibt `com.tradingbot.weekly-summary` freitags um 23:30 die
Wochenübersicht, und die Portfolio-Datei nutzt `"min_order": 25` und
`"buys": "most_underweight"` wie die Vorlage. Damit beginnt die
Beobachtungsphase der Go-Live-Checkliste.

**2026-12-18:** Aufräumen: tote Dateien entfernt (`execution/__ini__.py`,
`code_review.txt`, alte Ollama-Client-Kopie, doppelte Skripte), manuelle
Prüfskripte aus dem Root und aus `test/` nach `scripts/manual/` verschoben.

**2026-12-18:** Abgleich Journal gegen Nachrechnung (`reconcile`): Jeder
Lauf archiviert seine Kurse unter `reports/rebalance/snapshots/<Kurstag>/`;
`python -m backtesting.cli reconcile` rechnet jeden Plan aus seinem Bericht
nach (nur Kurse bis zum Kurstag) und vergleicht Plan, Limits und Journal.
Erster Lauf über 11.–17.12.: keine Abweichung (17.12. exakt, davor
Näherung, weil die Kurse vor dem Archiv überschrieben wurden).
Danach: Der Wochen-Job ruft `summary --reconcile portfolio.json` auf und
schreibt freitags neben der Wochenübersicht `reconcile-<Datum>.md`; das
Ergebnis steht als Abschnitt „Abgleich“ in der Übersicht.

**2026-12-18:** Limits festgehalten (Go-Live-Checkliste, Abschnitt 6):
Portfolio-Limits und Positions-Cap bestätigt, Einzelaktien-Limits
unverändert. Das Tageslimit ist von 1.000 € auf 2.500 € angehoben (eine
größte Portfolio-Order pro Tag), weil es enger als das Orderlimit des
Rebalancing-Bots war.

**2026-12-18:** Kill-Switch manuell getestet (Datei und Umgebungsvariable,
mit simuliertem Broker): Kauf, Verkauf und Storno werden blockiert,
schützende Stop-Loss-Verkäufe kommen am Kill-Switch vorbei, Lesezugriffe
gehen weiter raus. Wiederholbar mit `scripts/manual/check_kill_switch.py`.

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

## Stage 3b: Steuern (erledigt)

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

## Abgleich mit dem Live-Bot (erledigt)

Bericht: `docs/LIVE_BOT_REVIEW.md`. Kurz: Der Bot entscheidet per
LLM-Agenten über eine Einzelaktie im 5-Minuten-Takt mit 5-%-Stop. Die
Backtests stützen davon nichts: Einzeltitel, häufiger Handel und der enge
Stop schnitten durchweg schlechter ab. Die LLM-Entscheidung selbst lässt
sich nicht sauber backtesten. Die Sicherheitsmechanismen sind gut und
bleiben. Vorschläge stehen im Bericht; nichts davon ist umgesetzt.

## Stage 5: Rebalancing nach Steuern (erledigt)

- [x] Vorabpauschale im Steuermodell: Basiszins 2018–2025 laut BMF,
  70 %, Kürzung um 1/12 je vollem Monat vor einem Kauf im Jahr, gedeckelt
  auf den Kursanstieg des Jahres, erhöht die Anschaffungskosten. Gold
  (`--tax-non-funds`) ist ausgenommen. Abschaltbar mit
  `--tax-no-vorabpauschale`. Fünf neue Tests, darunter: ohne Zinsen ist sie
  nur eine Vorauszahlung, die Summe der Steuern bleibt gleich.
- [x] Auswertung „immer investiert“, sechs US-ETFs in EUR, 10/2005–11/2026,
  100.000 €, 1 % Zins, ohne Freibetrag, mit Vorabpauschale. „Band“ heißt:
  täglich prüfen, nur umschichten, wenn ein Titel mehr als so viele
  Prozentpunkte vom Zielgewicht abweicht.

| Rebalancing | ohne Steuer | mit Steuer | nach Endverkauf | max. DD | Sharpe | Fills |
|---|---:|---:|---:|---:|---:|---:|
| monatlich | 8,7 % | 7,4 % | 7,2 % | 29,6 % | 0,54 | 1518 |
| quartalsweise | 8,6 % | 7,6 % | 7,2 % | 28,6 % | 0,55 | 510 |
| jährlich | 8,9 % | 8,2 % | 7,7 % | 27,8 % | 0,59 | 132 |
| Band 3 Punkte | 8,8 % | 8,1 % | 7,5 % | 29,1 % | 0,57 | 90 |
| Band 5 Punkte | 8,6 % | 8,2 % | 7,5 % | 27,3 % | 0,60 | 34 |
| Band 8 Punkte | 8,1 % | 7,8 % | 7,1 % | 28,9 % | 0,59 | 15 |
| jährlich, nur ab 3 Punkten | 8,9 % | **8,4 %** | **7,7 %** | 27,5 % | 0,60 | 42 |
| nie | 8,3 % | 8,2 % | 7,3 % | 28,7 % | 0,60 | 6 |

Bootstrap gegen monatlich (mit Steuer, ohne Endverkauf): jährlich
+0,8 Punkte p. a. [+0,3; +1,4], Band 5 +0,8 [+0,2; +1,3], beide in 100 %
der Stichproben besser und signifikant; „nie“ +0,8 [−0,3; +2,0], nicht
signifikant. 50/200 bleibt mit jeder Regel rund 2 Punkte hinter „immer
investiert“ (Sharpe besser in 41–43 % der Stichproben).

**Antwort:** Selten umschichten lohnt sich nach Steuern messbar: etwa
0,8 Prozentpunkte pro Jahr gegenüber monatlich, bei gleichem oder
kleinerem Drawdown. Zwischen jährlich, Band 5 und „jährlich, nur ab
3 Punkten Abweichung“ ist kein belastbarer Unterschied; alle drei sind gut.
Gar nicht umschichten bringt keinen zusätzlichen Vorteil und lässt die
Gewichte frei driften. Die Vorabpauschale ändert die Rangfolge nicht.

## Stage 6: Not-Stop für das immer investierte Portfolio (erledigt)

- [x] Portfolio-Backtest: Trailing-Stop (folgt dem höchsten Schlusskurs
  seit dem Einstieg, wirkt ab dem nächsten Tag), Sperrfrist nach einem
  Stop (`--stop-cooldown-bars`) und `--always-invested`, das das immer
  investierte Portfolio mit Stop gegen dasselbe ohne Stop testet. Vier neue
  Tests.
- [x] Auswertung: sechs US-ETFs in EUR, 10/2005–11/2026, 100.000 €,
  jährliches Rebalancing ab 3 Punkten Abweichung, mit Steuer und
  Vorabpauschale, Rendite nach Endverkauf:

| Stop | Art | Sperrfrist | p. a. | max. DD | Sharpe | Stops |
|---|---|---:|---:|---:|---:|---:|
| keiner | – | – | **7,7 %** | 27,5 % | 0,60 | 0 |
| 5 % | ab Einstand | 0 | 7,7 % | 26,3 % | 0,60 | 39 |
| 5 % | Trailing | 0 / 21 / 63 | 0,5–1,9 % | 11–45 % | 0,11–0,33 | 315–1266 |
| 10 % | Trailing | 0 / 21 / 63 | 3,8–5,2 % | 22–35 % | 0,42–0,47 | 160–341 |
| 15 % | Trailing | 0 / 21 / 63 | 3,9–5,8 % | 29–37 % | 0,39–0,45 | 93–149 |
| 20 % | Trailing | 0 / 21 / 63 | 5,8–6,3 % | 23–34 % | 0,49–0,52 | 51–75 |
| 25 % | Trailing | 0 / 21 / 63 | 6,3–7,2 % | 24–29 % | 0,53–0,56 | 31–42 |
| 10–25 % | ab Einstand | 0 | 7,6–7,8 % | 27–30 % | 0,60–0,61 | 4–16 |

Bootstrap Trailing-Stop gegen ohne Stop: Rendite −1,2 bis −3,3 Punkte,
schlechter in 97–100 % der Stichproben; der Drawdown ist in keiner Variante
belastbar kleiner.

**Antwort:** Kein Stop. Trailing-Stops kosten bei jeder Weite 0,5 bis
6 Prozentpunkte pro Jahr, weil sie nach Rücksetzern verkaufen und teurer
zurückkaufen, und versteuern dabei Gewinne. Stops ab dem Einstandskurs
lösen bei einem lange gehaltenen Portfolio kaum noch aus und ändern
dadurch fast nichts. Für ein gestreutes, immer investiertes Portfolio ist
die Streuung selbst der Schutz.

## Stage 7: Rebalancing-Report (erledigt)

- [x] `backtesting/rebalance.py` und `python -m backtesting.cli rebalance`:
  Bestand von Hand als JSON (Cash, Kauf-Lots mit Stückzahl, Einstand und
  Datum, letztes Rebalancing, genutzter Freibetrag, Verlusttopf),
  Schlusskurse aus geprüften Snapshots.
- [x] Regel aus Stage 5: fällig nach `--every-days` (Standard 365), dann
  nur Titel mit mehr als `--band` (Standard 3 Punkte) Abweichung zurück
  aufs Ziel; `--no-sells` kauft nur mit Cash nach.
- [x] Geschätzte Orders zum letzten Schlusskurs mit Gebühren, Slippage
  und Steuer je Verkauf (FIFO, Teilfreistellung, Rest-Freibetrag,
  Verlusttopf). Käufe werden auf das verfügbare Geld gekürzt.
- [x] Read-only: kein Broker, keine Zugangsdaten, `orders_submitted: false`
  im verifizierten Report. Acht neue Tests, darunter einer, der
  Broker-Imports im Modul ausschließt.

## Stage 8: Rebalancing im Alltag und Live-Bot-Umbau (erledigt, PR #7)

- [x] Portfolio-Datei (`backtesting/portfolio_file.py`): Titel, Gewichte,
  Teilfreistellung, Fonds oder nicht, Regel, Kosten, Steuer, Pfade.
- [x] `python -m backtesting.cli refresh --portfolio portfolio.json`: lädt
  alle Snapshots mit Datenreparatur neu und schreibt den Rebalancing-Plan.
- [x] Vorlage für die sechs UCITS-ETFs (`examples/portfolio.ucits.json`)
  und für den Bestand (`examples/holdings.example.json`); die echten
  Dateien `portfolio.json` und `holdings.json` ignoriert Git. Ob Trading 212
  alle sechs anbietet, ist weiterhin nicht geprüft.
- [x] Live-Bot: `main.py` startet jetzt standardmäßig den
  Rebalancing-Bot (`bot/rebalance_bot.py`). Er läuft werktags um 22:30,
  nutzt `refresh`, kürzt jede Order auf `MAX_ORDER_VALUE` und
  `MAX_POSITION_VALUE` und schreibt nur ein Dry-Run-Journal. Kein Stop,
  keine LLM-Entscheidung, kein Broker-Zugriff, keine Zugangsdaten. Der
  bisherige LLM-Bot bleibt mit `--mode llm` erreichbar.
- [x] 17 neue Tests, darunter: Bot verweigert den Lauf ohne `DRY_RUN`,
  importiert weder Broker noch Executor, Orders halten die Limits ein.

Hinweis: Mit den damaligen Limits (500 € pro Order, 1.000 € pro Position)
kürzte der Bot die Orders eines echten Portfolios stark. Seit dem
14.12.2026 nutzt der Rebalancing-Bot eigene Portfolio-Limits (siehe
„Offene Entscheidungen“, Punkt 2).

## Stage 9: Sparplan, Trading-212-Bestand, täglicher Lauf (erledigt, PR #8)

- [x] Backtest mit Einzahlungen (`--contribution`, `--contribution-bars`,
  `--no-rebalance-sells`) und geldgewichteter Rendite nach Steuern. Eine
  Einzahlung kauft sofort die untergewichteten Titel.
- [x] Auswertung: sechs US-ETFs in EUR, 10/2005–11/2026, 10.000 € Start
  plus 500 € alle 21 Handelstage (126.000 € eingezahlt, zusammen 136.000 €),
  Steuer mit Vorabpauschale, ohne Freibetrag:

| Variante | Steuer während | netto nach Endverkauf | geldgew. p. a. | Verkäufe |
|---|---:|---:|---:|---:|
| monatlich zurück aufs Ziel | 35.787 € | 347.168 € | 7,58 % | 607 |
| **Einzahlungen steuern + jährlich ab 3 Punkten** | 15.596 € | **373.983 €** | **8,15 %** | 9 |
| nur Einzahlungen steuern, nie verkaufen | 1.656 € | 371.775 € | 8,10 % | 0 |
| Einzahlungen steuern + jährlich ab 10 Punkten | 5.046 € | 370.842 € | 8,08 % | 1 |

Mit 1.000 € Freibetrag ändern sich die Abstände kaum (8,22 / 8,12 /
8,11 %, monatlich 7,82 %).

**Antwort:** Mit Sparplan kostet monatliches Umschichten gut einen halben
Prozentpunkt pro Jahr. Ob man die Einzahlungen allein steuern lässt oder
zusätzlich jährlich ab 3 Punkten verkauft, macht netto kaum einen
Unterschied (0,05 Punkte). „Nie verkaufen“ lässt die Gewichte aber stark
driften: Am Ende lagen Anleihen bei 8,6 % statt 16,7 % und Aktien USA sowie
Energie bei je 23 %. Empfehlung: Einzahlungen auf die untergewichteten Titel
lenken und einmal im Jahr ab 3 Punkten Abweichung verkaufen. Ein Bootstrap
fehlt hier, weil die Einzahlungen die Tagesrenditen verzerren.

- [x] Rebalancing-Plan: `--contribution` und `"invest_cash": true` verteilen
  eine Einzahlung bzw. vorhandenes Cash auch dann, wenn das Rebalancing
  nicht fällig ist (UCITS-Vorlage: an).
- [x] Trading 212 nur lesend (`bot/t212_holdings.py`): Positionen und Cash
  über einen Wrapper, der nur die zwei Lesemethoden anbietet. Einschränkung:
  Der vorhandene Client erlaubt nur die Demo-API; das echte Depot ist damit
  nicht erreichbar. Das zu ändern ist eine Sicherheitsentscheidung beim
  Nutzer.
- [x] launchd-Job (`scripts/rebalance_launchd.sh`): `--print`, `--install`,
  `--uninstall`, prüft den Checkout vor der Installation. Nicht
  installiert: Der Hauptordner des Repos steht auf einem alten Branch ohne
  Rebalancing-Bot, und `portfolio.json` fehlt dort noch.
- [x] 19 neue Tests.

## Stage 10: Gewichte prüfen und Inbetriebnahme (erledigt)

- [x] Fünf vorher festgelegte Aufteilungen, sechs US-ETFs in EUR,
  10/2005–11/2026, 100.000 €, jährlich ab 3 Punkten, mit Steuer und
  Vorabpauschale, ohne Freibetrag:

| Variante | p. a. nach Endverkauf | max. DD | Sharpe |
|---|---:|---:|---:|
| A gleich gewichtet (1/6) | **7,71 %** | 27,5 % | 0,61 |
| B 60/40 (SPY 30, EFA 20, EEM 10, TLT 40) | 6,41 % | 22,3 % | 0,58 |
| C ohne Energie (je 20 %) | 7,27 % | 24,8 % | 0,61 |
| D mehr Anleihen (TLT 35 %) | 6,59 % | **19,8 %** | 0,62 |
| E Aktien, Anleihen, Gold ohne Energie | 7,38 % | 21,7 % | **0,66** |

Bootstrap gegen A: Alle zwölf 95-%-Intervalle (Rendite, Sharpe, Drawdown)
schließen null ein. In der ersten Hälfte (2005–2015) lagen alle
Alternativen vor A, in der zweiten (2016–2026) A klar vorn; der Vorsprung
von A ist also nicht stabil.

**Antwort:** Keine Aufteilung ist belastbar besser oder schlechter als
gleich gewichtet. Mehr Anleihen oder weniger Energie tauschen etwas Rendite
gegen einen flacheren schlechtesten Verlauf; das ist eine Frage der
Risikoneigung, kein Vorteil, den die Daten belegen. Die Vorlage bleibt
gleich gewichtet.

- [x] Inbetriebnahme: Hauptordner per Fast-Forward auf `main` gebracht,
  `portfolio.json` aus der UCITS-Vorlage angelegt, Probelauf mit dem
  Beispielbestand erfolgreich (`orders_submitted: false`). Alle Käufe waren
  `BLOCKED`, weil schon die Beispielpositionen über `MAX_POSITION_VALUE`
  liegen. launchd-Job nicht installiert, weil `holdings.json` fehlt.
- [x] Wochenübersicht: `python -m backtesting.cli summary --report-dir
  reports/rebalance [--days 7] [--out FILE.md]` fasst die geprüften Pläne
  und Dry-Run-Journale zusammen (Abweichung je Titel, nächster Termin,
  Order-Status, Warnungen). Nur lesend, sieben neue Tests.
- [x] Gemergte Branches der PRs #3 bis #8 auf GitHub gelöscht.
- [x] Netzwerkausfall (14.12.2026): Scheitert ein Lauf am Netz (kein WLAN,
  Trading 212 oder Yahoo nicht erreichbar, leerer Kursabruf), versucht der
  Bot es nach 15 Minuten erneut, höchstens zweimal (`--retries`,
  `--retry-delay`). Andere Fehler und die DRY_RUN-Prüfung brechen sofort ab.
  Jeder Lauf schreibt `run-status-<Datum>.json`; nach dem letzten
  Fehlversuch kommt eine lokale macOS-Mitteilung, `--once` endet mit
  Exit-Code 1. Der launchd-Job bleibt unverändert.
- [x] Verpasste Läufe (14.12.2026): `main.py --check-health` liest nur die
  `run-status-<Datum>.json`-Dateien (kein Netz, keine Zugangsdaten, kein
  Bot-Lauf), nennt den letzten erfolgreichen Lauf und die Werktage ohne
  erfolgreichen Lauf und endet mit Exit-Code 1 samt Warnung und
  macOS-Mitteilung, wenn mehr als zwei erwartete Läufe seit dem letzten
  Erfolg fehlen. Feiertage kennt die Prüfung nicht; der heutige Tag zählt
  erst nach 22:30 plus Wiederholungsfenster (Standard 23:15). Jeder normale
  Lauf prüft vorher dasselbe und warnt, ohne den Lauf zu blockieren; die
  Wochenübersicht listet die Lauf-Status und verpassten Werktage.

## Stage 11: Steuerbewusstes Rebalancing und Sparplan im Bot

- [x] Steuerbewusst (opt-in, `"hard_band"` in der Regel der Portfolio-Datei,
  UCITS-Vorlage: 0,05): Ist das Rebalancing fällig, kaufen zuerst Cash und
  Einzahlung die untergewichteten Titel. Verkauft wird nur, wenn danach ein
  Titel noch mehr als das harte Band abweicht: darüber zurück aufs Ziel,
  darunter finanziert aus den übergewichteten Titeln mit dem kleinsten
  steuerpflichtigen Gewinn je Euro (Verlust zuerst). Ohne `hard_band` bleibt
  der Plan exakt wie bisher. Die 5 Punkte liegen zwischen den 3 und 10
  Punkten aus Stage 9 (0,07 Punkte p. a. Unterschied); sie sind nicht
  eigens getestet.
- [x] Steuer je Order und gesamt im Plan und im Dry-Run-Journal, dazu der
  steuerpflichtige Gewinn je Verkauf (FIFO, nach Teilfreistellung) und der
  Sparer-Pauschbetrag vorher und danach. `"tax_year"` im Bestand setzt den
  verbrauchten Freibetrag im neuen Jahr auf null.
- Einschränkungen: Lose lassen sich nicht wählen (FIFO ist in Deutschland
  Pflicht), deshalb wird je Titel gerankt. Der verbrauchte Freibetrag kommt
  aus `allowance_used` im Bestand, nicht aus den Dry-Run-Journalen, weil
  deren Orders nie ausgeführt wurden; er muss von Hand zur
  Steuerbescheinigung passen. Mit Trading-212-Bestand ist jede Position ein
  Los zum Durchschnittspreis, die Steuer also nur grob.
- [x] Sparplan im Bot: `"deposit"` in der Portfolio-Datei (monatlich ab
  einem Tag oder einmalig an einem Datum) und `main.py --once --deposit EUR`
  für eine einmalige Einzahlung. Das Geld geht zuerst an die am stärksten
  untergewichteten Titel (`"buys": "most_underweight"`), Orders unter
  `"min_order"` (Vorlage: 25 €) entfallen, das Geld bleibt Cash. Danach
  gelten wie immer die Portfolio-Limits. Im Dry-Run ist die Einzahlung nur
  angenommen: Bestand unverändert, das Journal kennzeichnet sie
  (`"assumed": true`). Ob die Monatsrate schon angenommen wurde, entscheiden
  die früheren Journale. Einschränkung: Kommt das echte Geld schon am selben
  Tag als Cash im Bestand an, zählt der Plan es an diesem Tag doppelt. Die
  Mindestgröße prüft nur der Plan; eine Order, die erst die Limits kürzen,
  kann darunter fallen.
- [x] Nachbesserungen (2026-12-17): Eine Order, die die Limits unter
  `min_order` kürzen, wird blockiert. Ist der Cash im Bestand seit dem
  letzten Journal eines früheren Tages um mindestens die Rate gestiegen,
  gilt die Einzahlung als eingegangen und wird nicht zusätzlich angenommen
  (Journal `"arrived"`, Ledger `"arrived": true`). Das Tageslimit der
  Ausführungsschicht rechnet in EUR (Go-Live-Checkliste, Abschnitt 4).
- [x] Nach dem Testlauf vom 17.12.2026: Geld, das die Limits von den
  geplanten Käufen übrig lassen, kauft untergewichtete Titel ohne geplante
  Order (größte Lücke zuerst, bis zum Ziel, innerhalb derselben Limits).
  Das Journal zeigt zusätzlich `cash_after_checked` (Cash nach den
  geprüften Orders), Beträge auf Cent gerundet, und markiert Kurse eines
  Laufs vor 18:00 Uhr (Frankfurt) am Kurstag als vorläufig
  (`"provisional_prices"`).
- [x] Positions-Cap (entschieden 2026-12-17, Variante A): Der feste Cap
  von 5.000 € bleibt. Er liegt ab etwa 30.000 € Depotwert unter dem
  Zielwert je Titel; das Depot lag am 14.12. bei rund 4.900 €. Statt ihn
  vorsorglich anzuheben, warnen Log, Journal (`"position_cap_warning"`) und
  Wochenübersicht, sobald er unter Ziel + Band liegt (bei sechs gleichen
  Gewichten ab etwa 25.400 €). Dann wird mit echten Zahlen neu entschieden,
  etwa zwischen einem höheren festen Cap und einem Cap aus einem
  bestätigten Depotwert; jede Änderung nur mit Freigabe.

## Stage 4: Momentum-Rotation (ausgewertet, verworfen)

Erwartung vorab: unwahrscheinlich lohnend, weil sie monatlich handelt und
damit genau die Steuern zahlt, die seltenes Umschichten spart.

- [x] `backtesting/momentum.py`, nur Forschung: weder `main.py` noch `bot/`
  noch die Ausführung nutzen es (ein Test prüft das). Am Schluss des ersten
  Handelstags jedes Monats Rangfolge nach Rendite der letzten 6, 9 oder
  12 Monate (126/189/252 Handelstage), die besten N gleich gewichtet,
  absoluter Filter: ein Titel nur, wenn er mehr gebracht hat als Cash im
  selben Zeitraum, sonst bleibt sein Anteil in Cash. Ausführung am nächsten
  Eröffnungskurs mit derselben Simulation wie alle Portfolio-Backtests
  (`_simulate` hat dafür nur einen optionalen Rebalancing-Kalender
  bekommen); gehaltene Titel gehen dabei zurück auf 1/N.
- [x] Statisches Portfolio (jährlich ab 3 Punkten) und Kaufen-und-Halten
  laufen in derselben Funktion über dieselben Tage, mit denselben Kosten
  und demselben Steuermodell inkl. Vorabpauschale. Das statische Portfolio
  stimmt exakt mit `run_always_invested` überein (Test).
- [x] CLI `python -m backtesting.cli momentum` mit `--costs-from` (Kosten aus
  der Portfolio-Datei), Steuer-Optionen, Hälften-Vergleich, Bootstrap gegen
  statisch (`--bootstrap-samples`) und verifiziertem Report. Höchstens zwölf
  Varianten. 19 neue Tests: Rangfolge und Filter von Hand, Ausführung am
  nächsten Eröffnungskurs, Gebühren, Steuer auf einen Verkauf mit Gewinn,
  Cash bei fallendem Markt, Kausalität mit den Helfern aus
  `test/test_backtesting/causality.py`.
- [x] Parameter **vorher festgelegt** und klein gehalten: 6/9/12 Monate ×
  Top 2/3, Filter „Cash“. Keine Optimierung; der Filter wurde erst danach
  zur Kontrolle variiert.
- [x] Auswertung: sechs US-ETFs in EUR (SPY, EFA, EEM, TLT, GLD, XLE; Daten
  wie Stage 10), 01/2006–11/2026 (252 Tage Vorlauf für die längste
  Rückschau, damit alle Varianten dieselben Tage handeln), 100.000 €,
  Kosten aus `examples/portfolio.ucits.json` (0 % Gebühr, 0,1 % Slippage),
  1 % Zins auf Cash, Steuer ohne Freibetrag mit Vorabpauschale,
  Teilfreistellung 30 % für Aktien-ETFs, 0 % für TLT, GLD kein Fonds:

| Variante | ohne Steuer | mit Steuer | nach Endverkauf | max. DD | Sharpe | Umschlag p. a. | Fills | Steuer während | Steuer Endverkauf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 M, Top 2 | 7,65 % | 5,94 % | 5,97 % | 33,4 % | 0,41 | 307 % | 610 | 74.852 € | −2.194 € |
| 6 M, Top 3 | 9,55 % | 7,62 % | 7,54 % | 21,9 % | 0,56 | 217 % | 808 | 93.774 € | 7.423 € |
| 9 M, Top 2 | 9,82 % | 7,94 % | **7,86 %** | 23,5 % | 0,52 | 243 % | 598 | 94.824 € | 7.629 € |
| 9 M, Top 3 | 8,74 % | 7,10 % | 7,04 % | **19,8 %** | 0,52 | 192 % | 809 | 76.882 € | 5.315 € |
| 12 M, Top 2 | 9,74 % | 7,87 % | 7,81 % | 31,3 % | 0,51 | 220 % | 585 | 98.300 € | 5.340 € |
| 12 M, Top 3 | 9,40 % | 7,68 % | 7,57 % | 26,2 % | 0,55 | 174 % | 810 | 84.957 € | 10.222 € |
| statisch, jährlich ab 3 Punkten | 8,13 % | 7,87 % | 7,19 % | 28,6 % | 0,56 | 4 % | 31 | 23.460 € | 60.619 € |
| Kaufen und Halten | 7,98 % | **7,96 %** | 7,05 % | 28,0 % | **0,57** | 1 % | 6 | 2.014 € | 80.481 € |

„Mit Steuer“ heißt: einbehaltene Steuer ist aus dem Verlauf heraus, ohne
Verkauf am Ende. Umschlag: halbe Summe aller Käufe und Verkäufe je Jahr im
Verhältnis zum durchschnittlichen Vermögen. Das statische Portfolio liegt
hier unter den 7,71 % aus Stage 10, weil es drei Monate später beginnt: Je
nach Starttag zwischen 10/2005 und 03/2006 kommt es auf 7,2–7,7 % nach
Endverkauf. Schon das ist so groß wie die meisten Abstände in der Tabelle.

Hälften (mit Steuer, ohne Endverkauf, Teilung am 15.06.2016), p. a.:

| Variante | 2006–2016 | 2016–2026 |
|---|---:|---:|
| 6 M, Top 2 | **7,94 %** | 3,98 % |
| 6 M, Top 3 | 7,58 % | 7,67 % |
| 9 M, Top 2 | 4,92 % | **11,04 %** |
| 9 M, Top 3 | 5,91 % | 8,31 % |
| 12 M, Top 2 | 6,33 % | 9,44 % |
| 12 M, Top 3 | 7,50 % | 7,86 % |
| statisch | 6,52 % | 9,08 % |
| Kaufen und Halten | 6,26 % | 9,52 % |

Bootstrap gegen statisch (2000 Stichproben, Blöcke 63 Tage, Seed 0, mit
Steuer ohne Endverkauf; das begünstigt die aufgeschobene Steuer des
statischen Portfolios um etwa 0,7 Punkte): Kein einziges der 18 Intervalle
schließt null aus. Rendite −1,9 bis +0,1 Punkte mit Intervallen von etwa
±4 bis ±6 Punkten (z. B. 9 M, Top 2: +0,1 [−4,9; +6,0], besser in 52 %),
Sharpe −0,16 bis 0,00 (besser in 13–48 %), Drawdown −8,7 bis +4,8 Punkte
(besser in 8–60 %). Zum Vergleich Kaufen und Halten gegen statisch: +0,1
[−0,9; +1,1].

Kontrollen (nicht zur Auswahl genutzt):

- **US-Daten in USD**, sonst gleich: Mit Steuer ohne Endverkauf liegen fünf
  von sechs Varianten unter statisch (6,0–7,5 gegen 7,3 %), nach Endverkauf
  zwei darüber und vier darunter (6,0–7,5 gegen 6,7 %). Der Drawdown ist in USD
  in fünf Varianten deutlich kleiner (21–27 gegen 39,5 %, weil 2008 in Cash,
  Gold und Anleihen), aber auch das nicht signifikant.
- **Filter:** „über null“ statt „über Cash“ ändert höchstens 0,15 Punkte.
  Ganz ohne Filter liegen alle Varianten 0,1–1,2 Punkte höher (nach
  Endverkauf 6,6–8,5 %); der Filter kostete hier also eher, als dass er
  schützte.
- **Auswahl nach der ersten Hälfte** (so etwas wie ein Walk-Forward mit zwei
  Fenstern): Die beste Variante 2006–2016 (6 M, Top 2) war 2016–2026 mit
  4,0 % die schlechteste, 5 Punkte hinter statisch.

**Antwort:** Die Erwartung bestätigt sich im Ergebnis, aber nicht ganz aus
dem erwarteten Grund. Vor Steuern liegen fünf von sechs Varianten 0,6 bis
1,7 Punkte vor statisch. Die Steuer nimmt der Rotation aber 1,6 bis
2,0 Punkte pro Jahr, dem statischen Portfolio nur 0,3 (ohne Verkauf) bzw.
0,9 Punkte (mit Verkauf am Ende). Danach bleibt **kein belastbarer
Unterschied**: Ohne Verkauf am Ende ist nur eine Rotation knapp besser als
statisch (9 M, Top 2: 7,94 gegen 7,87 %), mit Verkauf am Ende liegen vier
von sechs 0,4–0,7 Punkte vorn und zwei bis 1,2 Punkte dahinter. Die
Bootstrap-Intervalle reichen etwa ±5 Punkte, die Rangfolge kippt zwischen den Hälften, und welche Variante
gut ist, hängt an Zufällen von sechs Titeln und einer Krise. Dafür handelt
die Rotation 600–800 Mal statt 31 Mal, braucht jeden Monat Orders und
erzeugt jedes Jahr Steuerfälle. **Empfehlung: verwerfen.** Das statische,
gleich gewichtete Portfolio mit jährlichem Band bleibt; die Rotation wird
nicht an den Bot angeschlossen.

Grenzen: US-ETFs in Euro statt der echten UCITS-Produkte (ab 2011 wären es
nur 15 Jahre ohne 2008), Signal und Handel auf denselben Euro-Kursen,
sechs Varianten plus Kontrollen auf denselben Daten, Steuermodell wie
Stage 3b/5 (keine Ausschüttungen, keine Kirchensteuer).

```bash
.venv/bin/python -m backtesting.cli momentum \
  --snapshots data/backtests/eur/spy-eur-1d.json,data/backtests/eur/efa-eur-1d.json,data/backtests/eur/eem-eur-1d.json,data/backtests/eur/tlt-eur-1d.json,data/backtests/eur/gld-eur-1d.json,data/backtests/eur/xle-eur-1d.json \
  --costs-from examples/portfolio.ucits.json --cash-rate 0.01 \
  --tax --tax-allowance 0 \
  --tax-exemptions SPY-EUR=0.3,EFA-EUR=0.3,EEM-EUR=0.3,XLE-EUR=0.3,TLT-EUR=0 \
  --tax-non-funds GLD-EUR --bootstrap-samples 2000 \
  --report reports/momentum-eur.json
```


## Offene Entscheidungen (beim Nutzer)

1. **Handelbarkeit bei Trading 212 (geklärt 2026-12-11):** Im Demo-Konto
   gibt es IUSA (`IUSAa1_EQ`), EXSA, IBCL, 4GLD und EXH1 (je `…d_EQ`) in EUR.
   IQQE (IE00B0M63177) gibt es nur in GBX und USD; er ist deshalb durch
   IBC3.DE (iShares Core MSCI EM IMI Dist, IE00BD45KH83, `IBC3d_EQ`) ersetzt.
   Seit 2019 laufen beide fast gleich: Korrelation der Tagesrenditen 0,996,
   8,4 gegenüber 8,1 % p. a., Tracking Error 1,5 %. Die Yahoo-Daten von IBC3
   aus dem Auflagejahr 2018 sind lückenhaft und taugen nicht für Backtests.
2. **Risiko-Limits für das Portfolio (entschieden 2026-12-14):** Der
   Rebalancing-Bot nutzt eigene `PORTFOLIO_RISK_LIMITS`: höchstens 20 % des
   Depotwerts pro Order (max. 2.500 €) und Zielgewicht + 5 Punkte pro
   Position (max. 5.000 €). Bei veralteten Kursen oder unbrauchbarem
   Depotwert wird jede Order blockiert. `MAX_ORDER_VALUE` (500 €) und
   `MAX_POSITION_VALUE` (1.000 €) bleiben für den LLM-Modus und die
   Ausführungsschicht unverändert. Rechnung:
   `docs/proposals/risk-limits-2026-12-14.md`.
3. **Tägliches Signal-Tracking:** Geplanter Lauf des Signal-Reports? Nur mit
   ausdrücklicher Freigabe, weil es eine dauerhafte Einrichtung ist.

## Feste Regeln

- `DRY_RUN` bleibt `True`; es werden keine Orders gesendet.
- Risiko-Limits (`MAX_ORDER_VALUE`, `MAX_POSITION_VALUE`) und
  Ausführungssicherungen bleiben unverändert. Die Portfolio-Limits des
  Rebalancing-Bots ändern sich nur mit ausdrücklicher Freigabe.
- Commit und Push nur nach ausdrücklicher Freigabe.
