"""Entry point: builds the MainWindow and wires the SessionController (Task 5.1).

The actual assembly lives in :mod:`mosaic_tool.app.wiring` (the single integration
seam that may import every layer). This module is the thin executable shim that
delegates to it, so ``python -m mosaic_tool.app.main`` launches the app.
"""

from __future__ import annotations

from mosaic_tool.app.wiring import main


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
