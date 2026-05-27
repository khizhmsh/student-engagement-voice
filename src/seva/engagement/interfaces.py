from abc import ABC, abstractmethod
from typing import Any

class EngagementAnalyzer(ABC):
    @abstractmethod
    def analyze(self, mp3_path: str) -> Any:
        """
        Analyze engagement from the given mp3 file.
        Returns any data structure needed for report generation.
        """
        pass
