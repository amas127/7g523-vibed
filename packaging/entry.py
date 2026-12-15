"""PyInstaller entry point for the 7鬼523 desktop executable."""
from __future__ import annotations

import multiprocessing
import sys

from seven523.desktop import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
