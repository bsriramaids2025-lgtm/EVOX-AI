"""Abstract experience memory interface for EVOX-AI."""

from abc import ABC, abstractmethod
from typing import Any


class BaseExperienceMemory(ABC):
    """Minimal abstract interface for experience-driven memory systems.

    Defines the core lifecycle operations required by continual learning and
    experience-driven adaptation: storing experiences, retrieving relevant
    experiences for a query, and clearing memory.
    """

    @abstractmethod
    def store(self, experience: dict[str, Any]) -> None:
        """Store a single experience record in memory.

        Args:
            experience: Dictionary representing an experience (e.g., modality
                representations, metadata, task identifier, or outcome).
        """

    @abstractmethod
    def retrieve(self, query: Any, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve up to ``top_k`` relevant experiences for the given query.

        Args:
            query: Query representation or criteria used to match stored experiences.
            top_k: Maximum number of experiences to return.

        Returns:
            List of matching experience dictionaries.
        """

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored experiences from memory."""
