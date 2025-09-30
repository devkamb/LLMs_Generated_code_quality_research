from typing import List, Dict, Optional
import json, requests
from src.config_loader import load_openrouter_config

class LiveProvider:
    """
    OpenRouter chat completion provider.
    Loads config from secrets/openrouter.json (or OPENROUTER_CONFIG_FILE),
    and allows env vars to override.
    """

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, timeout: Optional[int] = None):
        cfg = load_openrouter_config()

        self.api_key = cfg.get("api_key", "")
        if not self.api_key:
            raise RuntimeError(
                "OpenRouter API key missing. Put it in secrets/openrouter.json "
                "or set OPENROUTER_API_KEY / OPENROUTER_CONFIG_FILE."
            )

        self.model = model or cfg.get("model", "openrouter/auto")
        self.base_url = base_url or cfg.get("base_url", "https://openrouter.ai/api/v1")
        self.timeout = int(cfg.get("timeout", 60))
        self.temperature = float(cfg.get("temperature", 0))
        self.max_tokens = int(cfg.get("max_tokens", 1024))
        self.http_referer = cfg.get("http_referer", "")
        self.x_title = cfg.get("x_title", "")

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
        if self.http_referer:
            self.session.headers["HTTP-Referer"] = self.http_referer
        if self.x_title:
            self.session.headers["X-Title"] = self.x_title

    def generate(self, messages: List[Dict[str, str]]) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        resp = self.session.post(url, data=json.dumps(payload), timeout=self.timeout)
        if resp.status_code != 200:
            try:
                err = resp.json()
            except Exception:
                err = resp.text
            raise RuntimeError(f"OpenRouter error {resp.status_code}: {err}")
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            raise RuntimeError(f"Unexpected OpenRouter response: {data}")
