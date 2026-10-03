from abc import ABC, abstractmethod


class JarvisTaskContract(ABC):
    @abstractmethod
    def execute(self, payload: str) -> dict[str, bool | str]: ...
