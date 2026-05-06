from abc import ABC, abstractmethod

class LLMInterface(ABC):
    """
    Abstract base class for all LLMs to ensure a consistent API for code generation.
    """
    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def generate_code(self, prompt: str) -> str:
        """
        Generates code based on the provided prompt.
        
        Args:
            prompt (str): The prompt (usually function signature + docstring)
            
        Returns:
            str: The generated code completion
        """
        pass
