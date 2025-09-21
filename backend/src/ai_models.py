from typing import Any
from openai import OpenAI

class BaseAIModel:
    def __init__(self, name: str):
        self.name = name

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> Any:
        raise NotImplementedError("Subclasses must implement generate()")

class OpenAI_GPT_5(BaseAIModel):
    def __init__(self):
        super().__init__("openai-gpt-5")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        client = OpenAI()
        response = client.responses.create(
            model="gpt-5",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_GPT_5_mini(BaseAIModel):
    def __init__(self):
        super().__init__("openai-gpt-5-mini")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        client = OpenAI()
        response = client.responses.create(
            model="gpt-5-mini",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_o1(BaseAIModel):
    def __init__(self):
        super().__init__("openai-o1")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        client = OpenAI()
        response = client.responses.create(
            model="o1",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_o3(BaseAIModel):
    def __init__(self):
        super().__init__("openai-o3")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
        client = OpenAI()
        response = client.responses.create(
            model="o3",
            reasoning={"effort": reasoning_level},
            input=prompt,
        )
        return response.output_text

class OpenAI_o4_mini(BaseAIModel):
    def __init__(self):
        super().__init__("openai-o4-mini")

    def generate(self, prompt: str, reasoning_level: str = "low", **kwargs) -> str:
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

"""
"openai-gpt-5-mini": OpenAI_GPT_5_mini,
"openai-o1": OpenAI_o1,
"openai-o3": OpenAI_o3,
"openai-o4-mini": OpenAI_o4_mini,
"""

def get_model(model_name: str) -> BaseAIModel:
    """
    Returns an instance of the requested model.
    """
    model_cls = MODEL_REGISTRY.get(model_name)
    if not model_cls:
        raise ValueError(f"Model '{model_name}' not found in registry.")
    return model_cls()

'''
class Google_Gemini_2_5_flash(BaseAIModel):
    def __init__(self):
        super().__init__("google-gemini-2.5-flash")

    def generate(self, prompt: str, **kwargs) -> str:
        client = genai.Client()
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text
'''