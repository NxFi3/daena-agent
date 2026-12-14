# src/Engine/providers/ProviderBase.py

from abc import ABC, abstractmethod
from ast import Dict
from typing import ClassVar
from src.models.LLMResult import LLMResult
from src.models.LLMInput import LLMInput


class ProviderBase(ABC):
    """
    Base interface for all Providers.

    """

    name: ClassVar[str] = ""
    defaultModel: ClassVar[str] = ""
    defaultConfig: dict
    studio_output_token_key: ClassVar[str] = "max_tokens"
    studio_native_context: ClassVar[bool] = False
    studio_api_key_env: ClassVar[str] = ""

    @abstractmethod
    def generate(self, call: LLMInput) -> LLMResult:
        """
        generate llmresult.

        Arguments are provided as keyword arguments and should be
        validated by the concrete provider.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<provider name='{self.name}'>"
