"""Start the bot.

Default: the daily rebalancing bot (``bot/rebalance_bot.py``), which plans
the yearly band rebalancing of a portfolio file and only records it in a
dry-run journal. ``--mode llm`` starts the previous LLM-agent bot for a
single ticker; it is experimental, because the backtests support neither its
intraday single-stock trading nor its 5 % stop (docs/LIVE_BOT_REVIEW.md).
Both modes are locked to DRY_RUN; no order is sent. ``--check-health`` only
reads the run-status files and reports missed runs; it runs no bot.
"""

import argparse
import asyncio
import logging
import sys
from datetime import datetime, time, timedelta

logger = logging.getLogger(__name__)

LLM_MODE_WARNING = (
    "Experimenteller Modus: Die Backtests stützen weder den LLM-Handel einer "
    "Einzelaktie im Minutentakt noch den 5-%-Stop (docs/LIVE_BOT_REVIEW.md). "
    "Nur DRY_RUN, keine Orders."
)


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not value >= 0 or value == float("inf"):
        raise argparse.ArgumentTypeError("must be a finite number, 0 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trading bot (DRY_RUN only).")
    parser.add_argument(
        "--mode",
        choices=("rebalance", "llm"),
        default="rebalance",
        help="rebalance: daily rebalancing plan (default); llm: experimental LLM agents.",
    )
    parser.add_argument(
        "--portfolio",
        default="portfolio.json",
        help="Portfolio file for the rebalance mode.",
    )
    parser.add_argument(
        "--run-at",
        type=time.fromisoformat,
        default=time(22, 30),
        help="Local time for the daily run on weekdays (default 22:30).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run the rebalance mode once now and exit.",
    )
    parser.add_argument(
        "--retries",
        type=_non_negative_int,
        default=2,
        help="Retries of a rebalance run after a network failure (default 2).",
    )
    parser.add_argument(
        "--retry-delay",
        type=_non_negative_float,
        default=15.0,
        help="Minutes between retries (default 15).",
    )
    parser.add_argument(
        "--notify-on-success",
        action="store_true",
        help="Also show a macOS notification when a rebalance run succeeds.",
    )
    parser.add_argument(
        "--check-health",
        action="store_true",
        help=(
            "Only check the run-status files for missed runs (read-only, no "
            "network, no credentials); exit code 1 if the daily run is overdue."
        ),
    )
    parser.add_argument(
        "--deposit",
        type=_non_negative_float,
        default=0.0,
        metavar="EUR",
        help=(
            "One-off deposit for this run (needs --once): planned on top of the "
            "cash and the portfolio file's deposit; no money is moved."
        ),
    )
    parser.add_argument("--ticker", default="AAPL_US_EQ", help="Ticker for --mode llm.")
    parser.add_argument("--interval", type=int, default=300, help="Seconds for --mode llm.")
    return parser


def check_health(args, now: datetime | None = None, notifier=None) -> int:
    """Check for missed rebalancing runs without running the bot.

    Reads only the portfolio file and the run-status files of its report
    directory. Today counts once ``--run-at`` plus the retry window
    (``--retries`` x ``--retry-delay``) and 15 minutes have passed.
    """
    from backtesting.portfolio_file import load_portfolio_file
    from backtesting.run_health import check_run_health
    from bot.run_guard import NOTIFICATION_TITLE, MacNotifier, safe_notify

    report_dir = load_portfolio_file(args.portfolio).report_dir
    grace = timedelta(minutes=args.retries * args.retry_delay + 15)
    health = check_run_health(
        report_dir, now or datetime.now(), run_at=args.run_at, grace=grace
    )
    print(f"Lauf-Prüfung für {report_dir}:")
    print(health.message())
    if not health.overdue:
        return 0
    last = health.last_success.isoformat() if health.last_success else "keiner"
    logger.warning(
        "Rebalancing-Lauf überfällig: letzter erfolgreicher Lauf %s, verpasst: %s",
        last,
        ", ".join(day.isoformat() for day in health.missed_since_success) or "-",
    )
    safe_notify(
        MacNotifier() if notifier is None else notifier,
        NOTIFICATION_TITLE,
        f"Dry-Run-Lauf überfällig. Letzter erfolgreicher Lauf: {last}.",
    )
    return 1


async def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.deposit and (args.mode != "rebalance" or not args.once):
        parser.error("--deposit needs --mode rebalance and --once.")

    if args.check_health:
        return check_health(args)

    if args.mode == "llm":
        from bot.trading_bot import TradingBot

        logger.warning(LLM_MODE_WARNING)

        bot = TradingBot(
            credentials_path="credentials.json",
            interval=args.interval,
            ticker=args.ticker,
        )
        await bot.run()
        return

    from backtesting.portfolio_file import load_portfolio_file
    from bot.rebalance_bot import RebalanceBot

    portfolio = load_portfolio_file(args.portfolio)
    holdings_loader = None
    if portfolio.holdings_source == "trading212":
        from bot.t212_holdings import trading212_holdings_loader

        def holdings_loader():
            # Read-only: positions and cash only, through the demo-locked
            # client. The portfolio file is read again on every run, so a
            # changed ticker mapping takes effect without a restart.
            current = load_portfolio_file(args.portfolio)
            return trading212_holdings_loader(current, "credentials.json")()

    bot = RebalanceBot(
        args.portfolio,
        run_at=args.run_at,
        holdings_loader=holdings_loader,
        retries=args.retries,
        retry_delay=args.retry_delay * 60,
        notify_on_success=args.notify_on_success,
        deposit=args.deposit,
    )
    if args.once:
        try:
            path = await bot.run_guarded()
        except Exception as exc:  # noqa: BLE001 - reported, exit code 1
            print(f"Dry-Run-Lauf fehlgeschlagen: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(f"Dry-Run-Journal: {path}")
        return 0
    await bot.run()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        sys.exit(asyncio.run(main()) or 0)
    except KeyboardInterrupt:
        print("\nBot manuell beendet.")
