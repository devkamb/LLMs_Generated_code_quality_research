"""
Module for AI model interfaces and registry.

This module defines a base class for AI models and provides implementations for various OpenAI models.
It includes a registry for easy instantiation and a factory function to retrieve model instances.
"""

from typing import Any
from openai import OpenAI

class BaseAIModel:
    """
    Base class for AI models.
    
    Attributes:
        name (str): The name of the model.
    
    Methods:
        generate: Abstract method to generate responses based on prompts.
    """
    def __init__(self, name: str):
        """
        Initialize the base AI model.
        
        Args:
            name (str): The name of the model.
        """
        self.name = name

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> Any:
        """
        Generate a response based on the prompt.
        
        Args:
            prompt (str): The input prompt for generation.
            reasoning_level (str, optional): The level of reasoning effort (default: "low").
            ``**kwargs``: Additional keyword arguments.
        
        Returns:
            Any: The generated response.
        
        Raises:
            NotImplementedError: If not implemented in subclasses.
        """
        raise NotImplementedError("Subclasses must implement generate()")

class OpenAI_GPT_5(BaseAIModel):
    """
    Implementation for OpenAI GPT-5 model.
    """
    def __init__(self):
        """
        Initialize the OpenAI GPT-5 model.
        """
        super().__init__("openai-gpt-5")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        """
        Generate a response using OpenAI GPT-5.
        
        Args:
            prompt (str): The input prompt.
            reasoning_level (str, optional): The reasoning effort level (default: "low").
            ``**kwargs``: Additional arguments.
        
        Returns:
            str: The generated output text.
        """
        client = OpenAI()
        response = client.responses.create(
            model="gpt-5",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_GPT_5_mini(BaseAIModel):
    """
    Implementation for OpenAI GPT-5 Mini model.
    """
    def __init__(self):
        """
        Initialize the OpenAI GPT-5 Mini model.
        """
        super().__init__("openai-gpt-5-mini")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        """
        Generate a response using OpenAI GPT-5 Mini.
        
        Args:
            prompt (str): The input prompt.
            reasoning_level (str, optional): The reasoning effort level (default: "low").
            ``**kwargs``: Additional arguments.
        
        Returns:
            str: The generated output text.
        """
        client = OpenAI()
        response = client.responses.create(
            model="gpt-5-mini",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_o1(BaseAIModel):
    """
    Implementation for OpenAI o1 model.
    """
    def __init__(self):
        """
        Initialize the OpenAI o1 model.
        """
        super().__init__("openai-o1")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        """
        Generate a response using OpenAI o1.
        
        Args:
            prompt (str): The input prompt.
            reasoning_level (str, optional): The reasoning effort level (default: "low").
            ``**kwargs``: Additional arguments.
        
        Returns:
            str: The generated output text.
        """
        client = OpenAI()
        response = client.responses.create(
            model="o1",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_o3(BaseAIModel):
    """
    Implementation for OpenAI o3 model.
    """
    def __init__(self):
        """
        Initialize the OpenAI o3 model.
        """
        super().__init__("openai-o3")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        """
        Generate a response using OpenAI o3.
        
        Args:
            prompt (str): The input prompt.
            reasoning_level (str, optional): The reasoning effort level (default: "low").
            ``**kwargs``: Additional arguments.
        
        Returns:
            str: The generated output text.
        """
        client = OpenAI()
        response = client.responses.create(
            model="o3",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_o4_mini(BaseAIModel):
    """
    Implementation for OpenAI o4 Mini model.
    """
    def __init__(self):
        """
        Initialize the OpenAI o4 Mini model.
        """
        super().__init__("openai-o4-mini")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        """
        Generate a response using OpenAI o4 Mini.
        
        Args:
            prompt (str): The input prompt.
            reasoning_level (str, optional): The reasoning effort level (default: "low").
            ``**kwargs``: Additional arguments.
        
        Returns:
            str: The generated output text.
        """
        client = OpenAI()
        response = client.responses.create(
            model="o4-mini",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

MODEL_REGISTRY = {
    "openai-gpt-5": OpenAI_GPT_5,
    "openai-gpt-5-mini": OpenAI_GPT_5_mini,
    "openai-o1": OpenAI_o1,
    "openai-o3": OpenAI_o3,
    "openai-o4-mini": OpenAI_o4_mini,
}

def get_model(model_name: str) -> BaseAIModel:
    """
    Retrieve an instance of the specified model from the registry.
    
    Args:
        model_name (str): The name of the model to instantiate.
    
    Returns:
        BaseAIModel: An instance of the requested model.
    
    Raises:
        ValueError: If the model name is not found in the registry.
    """
    model_cls = MODEL_REGISTRY.get(model_name)
    if not model_cls:
        raise ValueError(f"Model '{model_name}' not found in registry.")
    return model_cls()