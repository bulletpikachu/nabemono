import argparse

from src import autonomy


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the nabemono Discord bot.")
    parser.add_argument(
        "--log-autonomy",
        action="store_true",
        help="Log every autonomy decision in detail (confidence, threshold, target, reason) "
             "and every message that restarts a channel's quiet-window timer. "
             "AUTONOMY_LOG=1 in the environment does the same.",
    )
    args = parser.parse_args(argv)
    if args.log_autonomy:
        autonomy.set_verbose(True)

    from src.bot import run_bot

    run_bot()


if __name__ == "__main__":
    main()
