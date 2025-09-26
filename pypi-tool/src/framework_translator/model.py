from typing import Optional
from openai import OpenAI
from .config import get_api_key

SYSTEM_MSG = (
    "You are an expert code translator across programming frameworks. "
    "Given source code, emit ONLY the target framework code that is behaviorally equivalent. "
    "Do not include explanations, comments, or markdown—output code only."
)

def _client(api_key: Optional[str] = None) -> OpenAI:
    key = api_key or get_api_key()
    if not key:
        raise RuntimeError("OpenAI API key not configured. Run `framework-translator init` first.")
    return OpenAI(api_key=key)

def translate_code(
    framework_code: str,
    target_framework: str,
    model_id: str,
    reasoning_level: str = "low",
    language: str = "python",
    framework_group: str = "ml",
    source_framework: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Call the fine-tuned model to translate code to the target framework.

    Args:
        framework_code: The user's input source code to translate.
        target_framework: Target framework name (free text).
        model_id: The fine-tuned model identifier to use.
        reasoning_level: One of ['minimal','low','medium','high'] used as a hint in the prompt.
        language: Programming language of the code (default: 'python').
        framework_group: High-level domain/category (default: 'ml').
        source_framework: Optional explicit source framework name; if None, the model infers it.
        api_key: Optional override for the OpenAI API key.

    Returns:
        The translated code as a string (no additional commentary).
    """
    # Construct a framework-agnostic prompt
    src_fw = source_framework or "the detected source framework"
    prompt = (
        f"Reasoning level: {reasoning_level}\n"
        f"Language: {language}\n"
        f"Framework group: {framework_group}\n"
        f"Task: Translate the following {language} code from {src_fw} to {target_framework}.\n"
        "Requirements:\n"
        "- Preserve behavior and public API surface when reasonable.\n"
        "- Do NOT include explanations, comments, or markdown—return ONLY the translated code.\n"
        "- If certain APIs do not exist in the target, provide the closest idiomatic equivalent.\n"
        "Source code is delimited by +++\n"
        f"+++{framework_code}+++"
    )
    client = _client(api_key)
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

# New: simple model selection heuristic
def select_model_id(
    language: str = "python",
    framework_group: str = "ml",
    target_framework: Optional[str] = None,
    reasoning_level: str = "low",
) -> str:
    """
    Pick a reasonable default model when none is specified.
    """
    # Prefer larger model for higher reasoning
    if reasoning_level in ("high",):
        return "gpt-4o"
    # For ML python translations, smaller model is usually fine
    if language == "python" and framework_group == "ml":
        return "gpt-4o-mini"
    # Fallback
    return "gpt-4o-mini"
