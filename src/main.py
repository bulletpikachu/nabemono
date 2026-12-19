import argparse

from src import autonomy


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the nabemono Discord bot.")
    parser.add_argument(
        "-v",
        "--verbose",
        "--log-autonomy",
        dest="verbose",
        action="store_true",
        help="Enable verbose logging for autonomy and reaction decisions "
             "(including denied/skipped decisions and quiet-window timers). "
             "VERBOSE=1 (or AUTONOMY_LOG=1) in the environment does the same.",
    )
    args = parser.parse_args(argv)
    if args.verbose:
        autonomy.set_verbose(True)

    from src.bot import run_bot

    run_bot()


if __name__ == "__main__":
    main()
