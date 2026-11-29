"""
Shared loading rules for the model engines (ONNXPredictor, ExplainabilityService).
"""

from abc import ABC, abstractmethod
from pathlib import Path

from src.logger import logger


class BaseMLEngine(ABC):
    """
    Abstract base for ML inference engines loaded from disk.
    It guarantees:
        * the path is checked before loading, so missing file stops the app at startup
        * _load() is always called exactly once during construction
        * subclasses expose their model_path for introspection and logging
    """

    def __init__(self, model_path: str | Path) -> None:
        """
        First, validates the path, then loads the model. Bad path fails fast at startup,
        bad model fails fast during loading.

        Args:
            model_path (str | Path): The path to the serialized model file

        Raises:
            FileNotFoundError: If the specified model file does not exist
        """
        self.model_path = Path(model_path)
        self._validate()
        self._load()
        logger.info(f"{self.__class__.__name__} loaded from {self.model_path}")

    def _validate(self) -> None:
        """
        Called before _load() to ensure we fail at startup with a clear message

        Raises:
            FileNotFoundError: If the model file is missing
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"{self.__class__.__name__}: model not found at {self.model_path}\n"
                "Run training first or check your volume mount in docker-compose.yml."
            )

    @abstractmethod
    def _load(self) -> None:
        """
        Subclasses implement this to load the weights and any runtime session here and raise if the file can't be used
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_path={self.model_path})"
