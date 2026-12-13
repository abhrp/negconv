"""negconv - automatic film negative to positive conversion for camera scans."""

import os

__version__ = "0.1.0"

# ONNX Runtime sends usage data to Microsoft by default. Must be set before it is first imported.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from .pipeline import Settings, Tuning, convert_file, convert_roll, render  # noqa: E402,F401
