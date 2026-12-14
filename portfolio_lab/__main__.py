"""Allow ``python -m portfolio_lab <command>``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
