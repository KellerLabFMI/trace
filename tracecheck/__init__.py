"""Trace: does a figure follow from the data and their stated meanings? See SPEC.md."""

__version__ = "0.1.0"

from .check import check
from .fingerprint import dataset_fingerprint, recording_fingerprint
from .loader import Loader, test_loader

__all__ = ["check", "Loader", "test_loader", "dataset_fingerprint", "recording_fingerprint", "__version__"]
