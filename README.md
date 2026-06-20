# Interactive Mosaic Tool

A desktop GUI application that obscures regions of an image by clicking on objects
rather than tracing them by hand. A Segment Anything (ViT-B) model turns a click into
a contour-following mask, which the user refines with positive/negative clicks and
confirms with the spacebar to apply a mosaic.

## Layout

```
mosaic_tool/
├── app/         # entry point wiring
├── ui/          # PySide6 views (MainWindow, ImageCanvas, ControlsPanel)
├── app_layer/   # SessionController, InferenceWorker
├── domain/      # Qt-agnostic core (image / segmentation / mosaic / coordinates)
└── config.py    # model paths + defaults (block-size range, colors, formats)
```

Enforced dependency direction: `domain → app_layer → ui`.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
```

Target: Python 3.11+.
