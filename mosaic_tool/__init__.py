"""Interactive Mosaic Tool.

Top-level package. Layered architecture with an enforced dependency direction:
``domain -> app_layer -> ui``. The ``domain`` core is Qt-agnostic; the ``ui`` layer
never imports onnxruntime directly.
"""

__version__ = "0.1.0"
