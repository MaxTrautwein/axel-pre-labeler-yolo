"""Convert axel-labeler exports to YOLO instance segmentation data and YOLO predictions back to
axel-labeler prelabels."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("axel-yolo")
except PackageNotFoundError:  # pragma: no cover - only when run from a source tree
    __version__ = "0.0.0"

CLASS_NAMES = ("axle", "lift_axle")
"""YOLO class id -> axel-labeler axle `type`."""
