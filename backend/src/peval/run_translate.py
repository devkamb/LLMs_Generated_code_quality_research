# --- add near imports ---
import httpx

# --- replace translate_once with a robust version ---
def translate_once(client, model: str, messages):
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            top_p=0.9,
        )
        dt = time.time() - t0
        content = resp.choices[0].message.content
        usage = getattr(resp, "usage", None)
        usage = usage.model_dump() if usage else {}
        return content, dt, usage, None
    except Exception as e:
        # Capture non-JSON / 401 / 404 / 429 etc.
        dt = time.time() - t0
        # Try to pull raw text/status if it was an HTTP error
        raw = ""
        status = None
        if isinstance(e, httpx.HTTPError) and hasattr(e, "response") and e.response is not None:
            status = e.response.status_code
            try:
                raw = e.response.text
            except Exception:
                raw = str(e)
        else:
            raw = str(e)
        return "", dt, {}, f"{type(e).__name__} status={status} {raw[:200]}"

def main():
    # ... (args as before)

    # OpenRouter (OpenAI SDK)
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY", "")
    if not os.environ["OPENAI_API_KEY"]:
        raise SystemExit("OPENROUTER_API_KEY not set in env.")

    client = OpenAI(base_url="https://openrouter.ai/api/v1")

    src_path = Path(args.src)
    src_code = _read(src_path)
    messages = build_messages(src_code, args.src_fw, args.dst_fw, args.prompt_style)

    out, dt, usage, err = translate_once(client, args.model, messages)

    # If we got an error, still log a row and move on
    if err:
        run_success = 0
        clean_code = 0
        output_match = 0
        total_tokens = None
        header = "direction,prompt_type,model,run_success,output_match,clean_code,time_s,tokens,notes\n"
        row = f"PyTorch→JAX,{args.prompt_style},{args.model},{run_success},{output_match},{clean_code},{round(dt,3)},{''},\"API_ERROR: {err.replace(',', ';')}\"\n"
        logp = Path(args.log)
        if not logp.exists():
            logp.write_text(header, encoding="utf-8")
        with logp.open("a", encoding="utf-8") as f:
            f.write(row)
        print(f"[SKIP] {args.model} ({args.prompt_style}) → API error logged. See {logp}")
        return

    # normal path continues as you had…
    sig = hashlib.sha1((args.model + "|" + args.prompt_style + "|" + str(src_path)).encode()).hexdigest()[:8]
    safe_model = args.model.replace("/", "-")
    out_name = f"{src_path.stem}__{args.prompt_style}__{safe_model}__{sig}.py"
    out_path = OUTDIR / out_name
    out_path.write_text(out, encoding="utf-8")

    run_success = 1 if out.strip() else 0
    clean_code = 0 if ("torch." in out or "import torch" in out) else 1
    output_match = 0  # updated later by parity_update.py
    total_tokens = usage.get("total_tokens") if isinstance(usage, dict) else None

    header = "direction,prompt_type,model,run_success,output_match,clean_code,time_s,tokens,notes\n"
    row = f"PyTorch→JAX,{args.prompt_style},{args.model},{run_success},{output_match},{clean_code},{round(dt,3)},{total_tokens or ''},\n"
    logp = Path(args.log)
    if not logp.exists():
        logp.write_text(header, encoding="utf-8")
    with logp.open("a", encoding="utf-8") as f:
        f.write(row)

    print(f"[OK] Wrote {out_path}\n[OK] Logged {logp}")