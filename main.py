"""Start the bot.

Default: the daily rebalancing bot (``bot/rebalance_bot.py``), which plans
the yearly band rebalancing of a portfolio file and only records it in a
dry-run journal. ``--mode llm`` starts the previous LLM-agent bot for a
single ticker; it is experimental, because the backtests support neither its
intraday single-stock trading nor its 5 % stop (docs/LIVE_BOT_REVIEW.md).
Both modes are locked to DRY_RUN; no order is sent.
"""

import argparse
import asyncio
import logging
from datetime import time

logger = logging.getLogger(__name__)

LLM_MODE_WARNING = (
    "Experimenteller Modus: Die Backtests stützen weder den LLM-Handel einer "
    "Einzelaktie im Minutentakt noch den 5-%-Stop (docs/LIVE_BOT_REVIEW.md). "
    "Nur DRY_RUN, keine Orders."
)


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
    parser.add_argument("--ticker", default="AAPL_US_EQ", help="Ticker for --mode llm.")
    parser.add_argument("--interval", type=int, default=300, help="Seconds for --mode llm.")
    return parser


async def main(argv=None):
    args = build_parser().parse_args(argv)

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

    bot = RebalanceBot(args.portfolio, run_at=args.run_at, holdings_loader=holdings_loader)
    if args.once:
        path = await asyncio.to_thread(bot.run_once)
        print(f"Dry-Run-Journal: {path}")
        return
    await bot.run()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBot manuell beendet.")
