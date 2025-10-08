import React, { useEffect, useMemo, useState, useCallback } from "react";

/**
 * Code Translator – React page
 *
 * Expects a FastAPI backend running at:
 *   http://localhost:8000 (default)
 * or override with:
 *   NEXT_PUBLIC_API_BASE=https://your-host:8000
 */
export default function Translate() {
  // ---------- config ----------
  const API_BASE = useMemo(
    () => (process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000").replace(/\/+$/, ""),
    []
  );

  // ---------- form state ----------
  const [code, setCode] = useState(
`import torch, torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))`
  );
  const [source, setSource]   = useState("pytorch");
  const [target, setTarget]   = useState("jax");
  const [variant, setVariant] = useState("auto"); // auto | strict | base
  const [mode, setMode]       = useState("mock"); // mock | live (user chooses)

  // ---------- output state ----------
  const [out, setOut]         = useState("// translated code will appear here");
  const [report, setReport]   = useState(null);
  const [status, setStatus]   = useState("");
  const [promptUsed, setPromptUsed] = useState("");
  const [cached, setCached]   = useState(false);

  // ---------- helpers ----------
  const resetOutput = () => {
    setOut("// translated code will appear here");
    setReport(null);
    setPromptUsed("");
    setCached(false);
    setStatus("");
  };

  const copyOut = async () => {
    try {
      await navigator.clipboard.writeText(out || "");
      setStatus("Copied output.");
    } catch {
      setStatus("Copy failed (permissions?)");
    }
  };

  const fillSample = () => {
    setCode(
`import torch, torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))`
    );
  };

  // Ctrl/Cmd + Enter to run
  useEffect(() => {
    const onKey = (e) => {
      const isMetaEnter = (e.metaKey || e.ctrlKey) && e.key === "Enter";
      if (isMetaEnter) {
        e.preventDefault();
        translate();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [code, source, target, variant, mode]);

  // ---------- main action ----------
  const translate = useCallback(async () => {
    const trimmed = (code || "").trim();
    if (!trimmed) {
      setStatus("Paste some code first.");
      return;
    }

    setStatus(`Translating with ${mode.toUpperCase()} mode…`);
    setOut("");
    setReport(null);
    setPromptUsed("");
    setCached(false);

    try {
      const res = await fetch(`${API_BASE}/api/translate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code: trimmed,
          source,
          target,
          prompt_variant: variant,
          mode,                // <- user-selected; backend will use exactly this
          snippet_name: "web_ui"
        })
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);

      setOut(data.generated_code || "// (no code returned)");
      setReport(data.report || null);
      setPromptUsed(data.prompt_used || "");
      setCached(Boolean(data.cached));
      setStatus("Done.");
    } catch (err) {
      setStatus(`Error: ${(err && err.message) || "Unknown error"}`);
      // NOTE: we do NOT auto-fallback to mock here because the user asked to control it.
      // If you want a convenience fallback, uncomment below:
      // if (mode === "live") {
      //   setStatus(`Live failed (${err.message}). Switch to "Mock" and try again.`);
      // }
    }
  }, [API_BASE, code, source, target, variant, mode]);

  // ---------- UI ----------
  return (
    <div style={styles.page}>
      <h1 style={styles.title}>Code Translator</h1>
      <p style={styles.subtitle}>
        Paste your code, pick <em>source → target</em>, choose <strong>Mode</strong> (Mock or Live),
        then click <strong>Translate</strong>. (Cmd/Ctrl+Enter to run)
      </p>

      <div style={styles.toolbar}>
        <label style={styles.label}>
          Source&nbsp;
          <select value={source} onChange={(e) => setSource(e.target.value)} style={styles.select}>
            <option value="pytorch">PyTorch</option>
            <option value="tensorflow">TensorFlow</option>
            <option value="python">Plain Python</option>
          </select>
        </label>

        <label style={styles.label}>
          Target&nbsp;
          <select value={target} onChange={(e) => setTarget(e.target.value)} style={styles.select}>
            <option value="jax">JAX</option>
            <option value="pytorch">PyTorch</option>
            <option value="tensorflow">TensorFlow</option>
          </select>
        </label>

        <label style={styles.label}>
          Prompt&nbsp;
          <select value={variant} onChange={(e) => setVariant(e.target.value)} style={styles.select}>
            <option value="auto">Auto (best)</option>
            <option value="strict">Strict</option>
            <option value="base">Base</option>
          </select>
        </label>

        <label style={styles.label}>
          Mode&nbsp;
          <select value={mode} onChange={(e) => setMode(e.target.value)} style={styles.select}>
            <option value="mock">Mock (offline, free)</option>
            <option value="live">Live (OpenRouter)</option>
          </select>
        </label>

        <div style={{flex: 1}} />

        <button onClick={fillSample} style={styles.ghostBtn}>Try a sample</button>
        <button onClick={resetOutput} style={styles.ghostBtn}>Clear</button>
      </div>

      <div style={styles.grid}>
        <div style={styles.left}>
          <textarea
            value={code}
            onChange={(e) => setCode(e.target.value)}
            placeholder="Paste your code here…"
            spellCheck={false}
            style={styles.textarea}
          />
          <div style={styles.footerRow}>
            <span style={styles.status}>{status}</span>
            <button onClick={translate} style={styles.primaryBtn}>Translate</button>
          </div>
        </div>

        <div style={styles.right}>
          <pre style={styles.output}>{out}</pre>
          <div style={styles.metaRow}>
            <span style={styles.badge}>prompt: {promptUsed || "—"}</span>
            <span style={styles.badge}>{cached ? "cached ♻️" : "fresh"}</span>
            <span style={styles.badge}>
              validation:&nbsp;
              {report ? (report.syntax_ok && report.imports_ok && report.no_forbidden ? "OK" : "check") : "—"}
            </span>
            <div style={{flex: 1}} />
            <button onClick={copyOut} style={styles.ghostBtn}>Copy Output</button>
          </div>
          <details style={{marginTop: 10}}>
            <summary style={{color: "#9aa5b1"}}>Validation report</summary>
            <pre style={styles.report}>{JSON.stringify(report || {}, null, 2)}</pre>
          </details>
        </div>
      </div>
    </div>
  );
}

// ---------- styles ----------
const styles = {
  page: {
    maxWidth: 1100,
    margin: "24px auto",
    padding: "0 16px 40px",
    color: "#e8ecf2",
    fontFamily: "ui-sans-serif, system-ui, Segoe UI, Roboto, Arial",
    background: "linear-gradient(180deg,#070912,#0b0e1b 40%,#0a0a10)",
    minHeight: "100vh",
  },
  title: { margin: "8px 0 4px", fontSize: 28 },
  subtitle: { margin: 0, color: "#93a0b8" },

  toolbar: {
    display: "flex",
    gap: 10,
    alignItems: "center",
    marginTop: 14,
    marginBottom: 10,
    flexWrap: "wrap",
  },
  label: { color: "#c9d3e7", fontSize: 14 },
  select: {
    background: "#0c0f1c",
    color: "#e8ecf2",
    border: "1px solid #1f2540",
    borderRadius: 10,
    height: 36,
    padding: "0 10px",
  },
  primaryBtn: {
    background: "linear-gradient(90deg,#7c5cff,#9b84ff)",
    color: "#0a071a",
    border: 0,
    borderRadius: 10,
    height: 36,
    padding: "0 14px",
    cursor: "pointer",
  },
  ghostBtn: {
    background: "transparent",
    color: "#e8ecf2",
    border: "1px solid #1f2540",
    borderRadius: 10,
    height: 36,
    padding: "0 14px",
    cursor: "pointer",
  },

  grid: {
    display: "grid",
    gap: 14,
    gridTemplateColumns: "1.1fr .9fr",
    marginTop: 8,
  },
  left: { display: "flex", flexDirection: "column" },
  right: {
    background: "#0a0e18",
    border: "1px solid #1f2540",
    borderRadius: 12,
    padding: 12,
  },
  textarea: {
    minHeight: 360,
    width: "100%",
    padding: 12,
    background: "#0a0e18",
    color: "#e8ecf2",
    border: "1px solid #1f2540",
    borderRadius: 12,
    fontFamily: "ui-monospace, Menlo, Consolas, monospace",
    fontSize: 14,
  },
  output: {
    minHeight: 360,
    width: "100%",
    whiteSpace: "pre-wrap",
    wordWrap: "break-word",
    color: "#e8ecf2",
    background: "#0a0e18",
    border: 0,
    margin: 0,
    fontFamily: "ui-monospace, Menlo, Consolas, monospace",
    fontSize: 14,
  },
  report: {
    maxHeight: 240,
    overflow: "auto",
    background: "#0a0e18",
    padding: 10,
    borderRadius: 8,
    border: "1px solid #1f2540",
  },
  footerRow: {
    display: "flex",
    gap: 10,
    alignItems: "center",
    justifyContent: "flex-end",
    marginTop: 10,
  },
  status: { color: "#93a0b8", marginRight: "auto" },
  metaRow: { display: "flex", gap: 8, alignItems: "center", marginTop: 8 },
  badge: {
    display: "inline-flex",
    alignItems: "center",
    gap: 6,
    border: "1px solid #1f2540",
    borderRadius: 999,
    padding: "2px 10px",
    color: "#b9c5dd",
    fontSize: 13,
  },
};
