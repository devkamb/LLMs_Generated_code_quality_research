from fastapi.responses import HTMLResponse
from dotenv import load_dotenv

import os, sys
from pathlib import Path
from typing import Optional, Literal
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
load_dotenv()

# -------- mode resolver (RESPECT user's choice) --------
def resolve_mode(requested_mode: str) -> str:
    """
    - 'live' -> require OPENROUTER_API_KEY or raise 400
    - 'mock' -> always allowed
    - else   -> default to 'mock'
    """
    mode = (requested_mode or "").lower().strip()
    if mode == "live":
        if not os.getenv("OPENROUTER_API_KEY"):
            raise HTTPException(
                400,
                "Live mode requested but OPENROUTER_API_KEY is not set on the server."
            )
        return "live"
    if mode == "mock":
        return "mock"
    return "mock"

# -------- repo imports (path tweak for `src.*`) -------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.prompt_utils import load_and_render, lint_rendered  # noqa: E402
from src.code_extract import extract_python_block            # noqa: E402
from src.output_validator import validate_generated_code     # noqa: E402
from src.providers.factory import get_provider               # noqa: E402
from src.cache_utils import get_cached, set_cache            # noqa: E402

APP_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = APP_ROOT / "prompts"
RESULTS_DIR = APP_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# map (source->target) to a prompt file
PROMPT_MAP = {
    ("pytorch", "jax"): "best_prompt.yaml",
    ("pytorch", "jax:strict"): "pytorch_to_jax_strict.yaml",
    ("pytorch", "jax:base"): "pytorch_to_jax_base.yaml",
}

class TranslateReq(BaseModel):
    code: str
    source: Literal["pytorch", "tensorflow", "python"] = "pytorch"
    target: Literal["jax", "pytorch", "tensorflow"] = "jax"
    mode: Literal["live", "mock"] = "live"
    prompt_variant: Optional[Literal["auto","strict","base"]] = "auto"
    snippet_name: Optional[str] = "user_snippet"

class TranslateResp(BaseModel):
    generated_code: str
    prompt_used: str
    report: dict
    cached: bool
    mode_used: str  # tell the UI what the backend actually used

app = FastAPI(title="Code Translator API")

# allow local dev frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

def _choose_prompt(source: str, target: str, variant: str) -> str:
    if variant == "strict": return "pytorch_to_jax_strict.yaml"
    if variant == "base":   return "pytorch_to_jax_base.yaml"
    # auto
    pf = PROMPT_MAP.get((source, target), "best_prompt.yaml")
    chosen = PROMPTS_DIR / pf
    if not chosen.exists():
        chosen = PROMPTS_DIR / "pytorch_to_jax_strict.yaml"
    return str(chosen)

@app.post("/api/translate", response_model=TranslateResp)
def translate(req: TranslateReq):
    code_str = (req.code or "").strip()
    if not code_str:
        raise HTTPException(400, "Empty code.")
    if len(code_str) > 150_000:
        raise HTTPException(413, "Code too large (150k char limit).")

    prompt_path = _choose_prompt(req.source, req.target, req.prompt_variant or "auto")
    messages = load_and_render(prompt_path, {"code": code_str, "snippet_name": req.snippet_name})

    # lint prompt render
    lint = lint_rendered(messages)
    if not lint["ok"]:
        raise HTTPException(500, f"Prompt render failed: {lint}")

    # decide mode (strictly the user's choice, validated)
    chosen_mode = resolve_mode(req.mode)
    print(
        f"[server] requested_mode={req.mode} -> chosen_mode={chosen_mode}  "
        f"OPENROUTER_API_KEY={'set' if os.getenv('OPENROUTER_API_KEY') else 'missing'}"
    )
    provider = get_provider(chosen_mode)

    # cache key = prompt + code
    cached = False
    cached_out = get_cached(Path(prompt_path).name, code_str)
    if cached_out:
        content = cached_out
        cached = True
    else:
        content = provider.generate(messages)
        set_cache(Path(prompt_path).name, code_str, content)

    generated = extract_python_block(content)
    report = validate_generated_code(generated)

    # save artifact (useful for grading/demo)
    out_dir = RESULTS_DIR / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{req.snippet_name}__{Path(prompt_path).stem}.py").write_text(generated)

    return TranslateResp(
        generated_code=generated,
        prompt_used=str(Path(prompt_path).name),
        report=report.__dict__ if hasattr(report, "__dict__") else dict(report),
        cached=cached,
        mode_used=chosen_mode,
    )

@app.post("/api/translate-file", response_model=TranslateResp)
async def translate_file(
    source: Literal["pytorch","tensorflow","python"] = "pytorch",
    target: Literal["jax","pytorch","tensorflow"] = "jax",
    mode: Literal["live","mock"] = "live",
    prompt_variant: Literal["auto","strict","base"] = "auto",
    file: UploadFile = File(...)
):
    code_str = (await file.read()).decode("utf-8", errors="ignore")
    return translate(TranslateReq(
        code=code_str,
        source=source, target=target,
        mode=mode, prompt_variant=prompt_variant,
        snippet_name=file.filename or "upload",
    ))

# tiny built-in UI (unchanged)
@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse("<!doctype html><title>API</title><p>Use /api/translate</p>")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return HTMLResponse("", status_code=204)

@app.get("/lab", response_class=HTMLResponse)
def lab():
    return r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Backend Lab — Code Translator</title>
<style>
  body{margin:0;background:#0b0f1a;color:#e9edf6;font:15px/1.5 ui-sans-serif,system-ui,Segoe UI,Roboto,Arial}
  .wrap{max-width:1100px;margin:24px auto;padding:0 16px}
  h1{font-size:22px;margin:8px 0 14px}
  .toolbar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
  label{display:flex;gap:6px;align-items:center}
  select,button{height:34px;border-radius:8px;border:1px solid #253052;background:#0e1424;color:#e9edf6;padding:0 10px}
  button{cursor:pointer}
  textarea,pre{width:100%;min-height:320px;border:1px solid #24304a;border-radius:10px;background:#0a0f1c;color:#e9edf6;
               font-family:ui-monospace,Menlo,Consolas,monospace;padding:10px}
  .grid{display:grid;gap:12px;grid-template-columns:1fr 1fr}
  .muted{color:#9aa8c1}
</style>
</head>
<body>
<div class="wrap">
  <h1>Backend Lab (dev-only)</h1>
  <p class="muted">This page hits <code>/api/translate</code> directly. It does <b>not</b> affect your frontend.</p>

  <div class="toolbar">
    <label>Source
      <select id="source">
        <option value="pytorch">PyTorch</option>
        <option value="tensorflow">TensorFlow</option>
        <option value="python">Plain Python</option>
      </select>
    </label>
    <label>Target
      <select id="target">
        <option value="jax">JAX</option>
        <option value="pytorch">PyTorch</option>
        <option value="tensorflow">TensorFlow</option>
      </select>
    </label>
    <label>Prompt
      <select id="variant">
        <option value="auto">Auto (best)</option>
        <option value="strict">Strict</option>
        <option value="base">Base</option>
      </select>
    </label>
    <label>Mode
      <select id="mode">
        <option value="mock">Mock</option>
        <option value="live">Live</option>
      </select>
    </label>
    <button id="sample">Sample</button>
    <button id="run">Translate</button>
  </div>

  <div class="grid">
    <textarea id="code" placeholder="Paste your code..."></textarea>
    <pre id="out">// translated code will appear here</pre>
  </div>

  <details style="margin-top:10px"><summary class="muted">Validation report</summary>
    <pre id="report"></pre>
  </details>

  <p id="status" class="muted"></p>
</div>

<script>
const $ = (id) => document.getElementById(id);
const setStatus = (t) => { $("status").textContent = t || ""; };

$("sample").onclick = () => {
  $("code").value =
`import torch, torch.nn as nn

class SimpleNet(nn.Module):
  def __init__(self):
    super().__init__()
    self.fc1 = nn.Linear(784, 128)
    self.relu = nn.ReLU()
    self.fc2 = nn.Linear(128, 10)
  def forward(self, x):
    return self.fc2(self.relu(self.fc1(x)))`;
};

$("run").onclick = async () => {
  const payload = {
    code: $("code").value,
    source: $("source").value,
    target: $("target").value,
    prompt_variant: $("variant").value,
    mode: $("mode").value,
    snippet_name: "backend_lab"
  };
  if(!payload.code.trim()){ setStatus("Paste some code first."); return; }

  setStatus("Translating…");
  $("out").textContent = ""; $("report").textContent = "";

  try{
    const res = await fetch("/api/translate",{
      method:"POST",
      headers:{ "Content-Type":"application/json" },
      body:JSON.stringify(payload)
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data?.detail || ("HTTP "+res.status));

    $("out").textContent = data.generated_code || "// (no code returned)";
    $("report").textContent = JSON.stringify(data.report||{}, null, 2);
    setStatus(`Done. prompt=${data.prompt_used}, cached=${!!data.cached}`);
  }catch(err){
    setStatus("Error: " + err.message);
  }
};
</script>
</body>
</html>
"""