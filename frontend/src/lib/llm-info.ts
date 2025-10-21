/**
 * Get current LLM provider information for display
 * This should match the backend configuration
 */
export function getLLMInfo() {
  // In a real app, you might fetch this from an API endpoint
  // For now, we'll use environment variables or defaults
  const provider = process.env.NEXT_PUBLIC_LLM_PROVIDER || "groq";
  
  if (provider === "groq") {
    return {
      name: "Llama 3.1 8B Instant via Groq",
      shortName: "Groq/Llama 3.1"
    };
  } else if (provider === "openai") {
    return {
      name: "OpenAI GPT Models",
      shortName: "OpenAI GPT"
    };
  } else if (provider === "openrouter") {
    return {
      name: "Llama 3.2 via OpenRouter",
      shortName: "OpenRouter/Llama"
    };
  }
  
  // Default fallback
  return {
    name: "AI Models",
    shortName: "AI"
  };
}
