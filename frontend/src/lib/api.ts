export interface TranslateRequest {
  source: string;
  source_lang: string | null;
  target_lang: string;
}

export interface TranslateResponse {
  translated: string;
  detected_lang: string;
  target_lang: string;
  model: string;
  prompt: string;
  params: { [key: string]: any };
  run_id: string;
  duration_ms: number;
}

export const mockTranslateCode = async (req: TranslateRequest): Promise<TranslateResponse> => {
  console.log("Simulating API call with:", req);

  // Simulate network latency
  await new Promise(resolve => setTimeout(resolve, 1500));

  // Mocked response based on the prompt's contract
  const mockResponse: TranslateResponse = {
    translated: `// This is a mocked translation to ${req.target_lang}\n// Original code was in ${req.source_lang}\n\nfunction translatedExample() {
  console.log("Hello from the translated code!");\n}`,
    detected_lang: req.source_lang || "Python (PyTorch)",
    target_lang: req.target_lang,
    model: "mock-gpt-5-large",
    prompt: "Translate the following code...",
    params: { temperature: 0.2, top_p: 0.95 },
    run_id: crypto.randomUUID(),
    duration_ms: 1450,
  };

  // Simulate a chance of error
  if (req.source.includes("error")) {
    throw new Error("Mock API Error: The model failed to generate a translation.");
  }

  return mockResponse;
};

export const realTranslateCode = async (req: TranslateRequest): Promise<TranslateResponse> => {
  const response = await fetch("http://localhost:8000/api/translate", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(req),
  });

  if (!response.ok) {
    const errorData = await response.json();
    throw new Error(errorData.detail || "An unknown error occurred");
  }

  return response.json();
};

export const translateCode = async (req: TranslateRequest, mode: "Live" | "Mock"): Promise<TranslateResponse> => {
  if (mode === "Live") {
    return realTranslateCode(req);
  }
  return mockTranslateCode(req);
};