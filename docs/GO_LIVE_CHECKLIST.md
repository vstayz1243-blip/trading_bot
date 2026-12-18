# Go-Live-Checkliste

> **Wichtig:** `DRY_RUN` ist in `config/settings.py` fest auf `True` gesperrt
> (`dry_run: Literal[True]`, zusätzlich `demo_orders_enabled: Literal[False]`).
> Ob und wann diese Sperre jemals aufgehoben wird, ist **ausschließlich
> Daniels Entscheidung**. Diese Checkliste und die zugehörigen Schutzmechanismen
> schalten nichts frei; sie beschreiben nur, was vorher erfüllt sein muss.

## 1. Schutzschichten (Reihenfolge der Prüfung)

Jede Order muss **alle** Schichten passieren. Die neuen Sperren blockieren nur
zusätzlich; keine bestehende Prüfung wurde entfernt oder gelockert.

1. `DRY_RUN=True` – `OrderExecutor.execute` gibt `NOT_SUBMITTED` zurück, bevor
   irgendeine andere Prüfung oder ein Broker-Aufruf erfolgt.
2. Demo-only-Client – `client/trading212.py` akzeptiert nur die Demo-API.
3. `demo_orders_enabled=False` – Client und Executor verweigern Orders.
4. Persistente Ausführungssperre (`data/order_execution_state.json`) nach
   unklaren Ausführungen.
5. Risikolimits (`MAX_ORDER_VALUE`, `MAX_POSITION_VALUE`, `MIN_CONFIDENCE`,
   Portfolio-Limits des Rebalancing-Bots).
6. **Kill-Switch** (neu).
7. **Einmalige Go-Live-Bestätigung** (neu).
8. **Tageslimit für das Ordervolumen** (neu, Standard 1.000 €).

Die Sperren 6–8 werden über `execution.order_guards.guard_order_submission`
geprüft, und zwar unmittelbar vor jedem Broker-Aufruf:

| Orderpfad | Prüfung |
| --- | --- |
| `OrderExecutor.execute` (LLM-Modus, `bot/trading_bot.py`) | Vorprüfung vor dem Setzen der Ausführungssperre |
| `OrderExecutor._execute_buy` → `place_market_order` | direkt davor |
| `OrderExecutor._execute_sell` → `cancel_order` / `place_market_order` | jeweils direkt davor |
| `OrderExecutor._place_and_verify_stop` → `place_stop_order` | direkt davor |
| `client/trading212.py` `_request` (jeder Nicht-GET-Request) | direkt vor dem HTTP-Request, inkl. Reservierung des Tagesvolumens |
| Legacy `trading212/client.py` `post` / `delete` | direkt vor dem HTTP-Request; Markt-/Limit-Orders sind dort immer gesperrt (kein Ordervolumen bekannt) |

Der Rebalancing-Bot (`bot/rebalance_bot.py`) importiert keinen Broker-Code
und schreibt nur ein Dry-Run-Journal. Ein statischer Test
(`test/test_order_guards.py`) schlägt fehl, sobald ein Orderpfad ohne diese
Prüfung entsteht.

## 2. Kill-Switch

Sofortiger Stopp aller risikoerhöhenden Order-Requests (Kauf, Verkauf,
sonstige Orders, Storno); nur schützende Stop-Loss-Verkäufe bleiben möglich:

```bash
# Variante A: Datei im Repository-Root anlegen
touch STOP_TRADING

# Variante B: Umgebungsvariable für den Bot-Prozess
export TRADING_BOT_STOP=1
```

- Der Pfad der Datei ist über `SETTINGS.kill_switch_path` konfigurierbar
  (Standard: `<repo>/STOP_TRADING`, git-ignoriert).
- `TRADING_BOT_STOP` blockiert bei jedem Wert außer leer oder `0`.
- Kann die Prüfung selbst nicht durchgeführt werden (z. B. fehlende
  Leserechte), wird die Order blockiert (fail closed).
- Lesende Abfragen (Positionen, offene Orders) bleiben möglich, damit ein
  manueller Abgleich weiterhin funktioniert.
- Ausnahme: Ein schützender Stop-Loss (Stop-Order mit negativer, also
  verkaufender Menge) wird trotz Kill-Switch gesendet, damit eine Position,
  die kurz vor dem Aktivieren gekauft wurde, nicht ungeschützt bleibt.
  Go-Live-Bestätigung und lesbares Tagesjournal bleiben auch dafür Pflicht.
- Stornierungen bleiben gesperrt: Der Executor storniert vor einem
  Market-Sell den bestehenden Stop-Loss. Würde die Stornierung durchgelassen
  und der anschließende Verkauf blockiert, wäre die Position ungeschützt.
  Wird der Kill-Switch mitten in einem Verkauf aktiv, bleibt die persistente
  Ausführungssperre bestehen und die Position muss manuell geprüft werden.
- Aufheben: `rm STOP_TRADING` bzw. `unset TRADING_BOT_STOP` – erst nach
  geklärter Ursache.

## 3. Einmalige Go-Live-Bestätigung

Jede Nicht-Dry-Run-Order (Demo wie Live) verlangt zusätzlich die Datei
`live_confirmation.json` im Repository-Root (git-ignoriert). Sie enthält
Datum, Kontomodus (`demo` oder `live`) und die exakten Limits, für die sie
bestätigt wurde. Die Order wird blockiert, wenn die Datei fehlt, ungültig
ist, für einen anderen Kontomodus gilt, in der Zukunft datiert ist oder die
aktuellen Limits (inkl. Tageslimit) von den bestätigten abweichen.

Erstellen (nur interaktiv, nur durch Daniel):

```bash
.venv/bin/python -m execution.live_confirmation --account-mode demo
```

Das Skript zeigt die Limits an und verlangt die exakte Phrase, z. B.
`ICH GEBE ECHTE ORDERS IM DEMO-KONTO FREI`. Eine vorhandene Datei wird nie
überschrieben; nach einer Limitänderung muss sie manuell gelöscht und neu
erstellt werden. **Die Datei allein schaltet keine Order frei** – `DRY_RUN`
bleibt gesperrt.

## 4. Tageslimit für das Ordervolumen

- Standard: 1.000 € pro Kalendertag (lokale Zeit), konfigurierbar über
  `SETTINGS.daily_notional_limit`. Das Limit gilt in Kontowährung **EUR**.
- Journal: eine Datei pro Tag unter `data/daily_notional/YYYY-MM-DD.json`
  (git-ignoriert). Das Volumen wird **vor** dem Broker-Aufruf reserviert,
  eine Order mit unklarem Ausgang zählt also mit.
- Zählt Markt-Käufe und -Verkäufe. Schützende Stop-Loss-Verkäufe und
  Stornierungen verbrauchen kein Budget, verlangen aber ein lesbares Journal.
- Volumen = Menge × Entscheidungskurs (Instrumentenwährung) × Wechselkurs
  nach EUR. Währung und Kurs stammen aus den Marktdaten
  (`MarketData.currency`, `MarketData.fx_rate_to_account`, ermittelt in
  `services/market_data.py` über Yahoo `EUR<Währung>=X`) und werden von
  `OrderSizingService` an die `TradingDecision` (`price_currency`,
  `fx_rate_to_eur`) gehängt – der Kurs nur, wenn das Konto in EUR geführt
  wird. Das Journal speichert EUR-Beträge (plus Originalbetrag, Währung und
  Kurs zur Nachvollziehbarkeit).
- Pence (Londoner Börse): Trading 212 nennt die Einheit `GBX`, Yahoo `GBp`;
  beides wird zu `GBX`. Der Kurs gilt je Penny: der GBP-Kurs geteilt durch
  100 (Yahoo `EURGBP=X`). Vorher wurde `GBp` zu Pfund und für `GBX` ein
  nicht existierendes Paar `EURGBX=X` abgefragt.
- Unlesbares/ungültiges Journal, unbekanntes Ordervolumen, unbekannte
  Währung oder eine Nicht-EUR-Order ohne gültigen Wechselkurs → Order
  blockiert (fail closed).

## 5. Bedingungen, bevor `DRY_RUN` überhaupt erwogen wird

Alle Punkte müssen erfüllt und dokumentiert sein. Die Entscheidung trifft
Daniel; in diesem Repository wird `DRY_RUN` nicht umgestellt.

- [ ] Strategie über einen ausreichend langen Zeitraum im Dry-Run beobachtet;
      Journal und Backtests (ohne Look-ahead, mit Gebühren und Slippage)
      stimmen plausibel überein. Nachweis:
      `.venv/bin/python -m backtesting.cli reconcile --portfolio portfolio.json --days 30`
      rechnet jeden Plan aus seinem Bericht nach (nur Kurse bis zum Kurstag)
      und prüft die Journale gegen die Limits; Exit-Code 0 und „keine
      Fehler“. Exakt ab dem 18.12.2026 (Kursarchiv), davor Näherung.
- [ ] Komplette Testsuite grün: `.venv/bin/python -m pytest -q`.
- [x] Ordervolumen des Tageslimits in EUR (inkl. Wechselkurs) statt in
      Instrumentenwährung berechnet. Offen: Der Kurs ist ein Tages-Schluss-
      kurs von Yahoo (kein Echtzeitkurs).
- [ ] Limits (`MAX_ORDER_VALUE`, `MAX_POSITION_VALUE`, Portfolio-Limits,
      Tageslimit) bewusst festgelegt und schriftlich begründet.
- [ ] Kill-Switch manuell getestet (Datei und Umgebungsvariable) – Order
      wird blockiert, Lesezugriffe funktionieren.
- [ ] Reconciliation-Ablauf (`reconcile_pending_execution`) geübt; Umgang mit
      `data/order_execution_state.json` dokumentiert.
- [ ] Zunächst Demo-Konto: eigene, bewusste Code-Änderung für
      `demo_orders_enabled` (getrennt reviewt), Go-Live-Bestätigung für
      `demo` erstellt, mehrere Tage beobachtet.
- [ ] Für ein Live-Konto wäre zusätzlich eine bewusste Erweiterung des
      Demo-only-Clients nötig (eigenes Review), plus eine neue Bestätigung
      mit `--account-mode live`.
- [ ] `credentials.json` und `.env` sind nicht im Git und nicht in Logs.
- [ ] Benachrichtigung bei Fehlern (z. B. `bot/run_guard.py`) funktioniert.
- [ ] Rollback-Plan: `touch STOP_TRADING`, offene Orders in Trading 212
      prüfen, `DRY_RUN` zurück auf `True`.

## 6. Was diese Änderung bewusst NICHT tut

- Sie ändert weder `DRY_RUN`, `demo_orders_enabled`, `MIN_CONFIDENCE` noch
  irgendeinen Limitwert.
- Sie erstellt keine `live_confirmation.json` und keine `STOP_TRADING`-Datei.
- Sie sendet keine Orders; alle Tests nutzen Mocks/Fakes.
