"""
Base processor class.
"""
from abc import ABC, abstractmethod
import numpy as np
from typing import Any


class BaseProcessor(ABC):
    """Abstract base class for frame processors."""

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the processor."""
        pass

    @abstractmethod
    def process(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Process a frame."""
        pass

    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        """Check if processor is initialized."""
        pass
