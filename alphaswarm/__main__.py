import sys

from .cli import main

if __name__ == "__main__":  # guard: research runs in spawned processes that re-import __main__
    sys.exit(main())
