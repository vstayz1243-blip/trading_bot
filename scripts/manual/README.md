# Manuelle Prüfskripte

Diese Skripte sind keine automatischen Tests: Sie sprechen die echte
Trading-212-Demo-API oder ein lokales Ollama an und laufen nur von Hand,
aus dem Repository-Root:

```bash
.venv/bin/python -m scripts.manual.<name>
```

| Skript | Zweck | Braucht |
|---|---|---|
| `demo_readonly_check` | Prüft, dass der Client auf die Demo-API zeigt und Orders gesperrt sind; liest Konto, Positionen und offene Orders | `credentials.json` |
| `demo_account_details` | Zeigt Konto, Positionen und offene Orders der Demo als JSON | `credentials.json` |
| `show_pending_orders` | Listet offene Orders (z. B. Stop-Loss) | `credentials.json` |
| `show_order_history` | Zeigt die letzten 20 historischen Orders der Demo | `credentials.json` |
| `check_kill_switch` | Zeigt, welche Orders der Kill-Switch (Datei `STOP_TRADING` oder `TRADING_BOT_STOP`) gerade blockiert und dass Lesezugriffe weiterlaufen; Broker nur simuliert | nichts |
| `check_ollama` | Schickt eine Testfrage an das lokale Modell `qwen3:8b` | laufendes Ollama |
| `benchmark_agents` | Misst die Laufzeit der LLM-Agenten mit Beispieldaten | laufendes Ollama |

Alle Skripte lesen nur; keines sendet eine Order (`check_kill_switch` spricht gar keine API an). Ihre Ausgabe kann
Kontodaten enthalten: nicht in Issues, Logs oder Commits kopieren.
