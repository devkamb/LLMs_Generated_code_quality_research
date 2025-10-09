from typing import Optional
from openai import OpenAI
from .config import get_api_key
from .framework import Framework
import os

SYSTEM_MSG = (
    "You are an expert code translator across programming frameworks."
    "Given source code, emit ONLY the target framework code that is behaviorally equivalent."
    "Do not include explanations, comments, or markdown—output code only."
)

def client(api_key: Optional[str] = None) -> None:
    key = api_key or get_api_key()
    if not key:
        raise RuntimeError("OpenAI API key not configured. Run `ft init` first.")
    os.environ["OPENAI_API_KEY"] = key

def translate_code(
    framework_code: str,
    target_framework: Framework,
    source_framework: Optional[str] = None,
) -> str:
    client()
    src_fw = source_framework or None
    prompt = (
        f"Language: {target_framework.language}\n"
        f"Framework group: {target_framework.group}\n"
        f"Task: Translate the following {target_framework.language} code from {src_fw} to {target_framework.name}.\n"
        "Requirements:\n"
        "- Preserve behavior and public API surface when reasonable.\n"
        "- Do NOT include explanations, comments, or markdown—return ONLY the translated code.\n"
        "- If certain APIs do not exist in the target, provide the closest idiomatic equivalent.\n"
        "Source code is delimited by +++\n"
        f"+++{framework_code}+++"
    )
    openai_client = OpenAI()
    
    model = target_framework.get_model()
    reasoning_level = target_framework.get_reasoning_level()
    
    response = openai_client.responses.create(
        model=model,
        reasoning={"effort": reasoning_level},
        input=prompt,
        instructions=SYSTEM_MSG,
    )
    return response.output_text
