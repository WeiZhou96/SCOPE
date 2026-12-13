"""Detector adapters. ``fake_detector`` has no third-party dependency; ``hf_rtdetr`` needs ``transformers``."""
from .fake_detector import FakeDetector, FakeDetectorAdapter

__all__ = ["FakeDetector", "FakeDetectorAdapter"]
