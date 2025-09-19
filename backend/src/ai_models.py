from typing import Any
from openai import OpenAI
#from google import genai

class BaseAIModel:
    def __init__(self, name: str):
        self.name = name

    def generate(self, prompt: str, temperature: float = 0.0, reasoning_level: str = "low", **kwargs) -> Any:
        raise NotImplementedError("Subclasses must implement generate()")

class OpenAI_GPT_5(BaseAIModel):
    def __init__(self):
        super().__init__("openai-gpt-5")

    def generate(self, prompt: str, temperature: float = 0.0, reasoning_level: str = "low", **kwargs) -> str:
        client = OpenAI()
        response = client.responses.create(
            model="gpt-5",
            reasoning={"effort": {reasoning_level}},
            input=prompt,
            temperature=temperature
        )
        return response.output_text

class OpenAI_GPT_4_1(BaseAIModel):
    def __init__(self):
        super().__init__("openai-gpt-4.1")

    def generate(self, prompt: str, temperature: float = 0.0, reasoning_level: str = "low", **kwargs) -> str:
        client = OpenAI()
        response = client.responses.create(
            model="gpt-4.1",
            reasoning={"effort": {reasoning_level}},
            input=prompt,
            temperature=temperature
        )
        return response.output_text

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


MODEL_REGISTRY = {
    "openai-gpt-5": OpenAI_GPT_5,
    "openai-gpt-4.1": OpenAI_GPT_4_1,
}

# "google-gemini-2.5-flash": Google_Gemini_2_5_flash,

def get_model(model_name: str) -> BaseAIModel:
    """
    Returns an instance of the requested model.
    """
    model_cls = MODEL_REGISTRY.get(model_name)
    if not model_cls:
        raise ValueError(f"Model '{model_name}' not found in registry.")
    return model_cls()
