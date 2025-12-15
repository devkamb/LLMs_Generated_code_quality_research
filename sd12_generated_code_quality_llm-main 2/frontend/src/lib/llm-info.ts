/**
 * Get current LLM provider information for display
 * This should match the backend configuration
 */
export function getLLMInfo() {
  // Using OpenAI with fine-tuned models for framework translation
  return {
    name: "GPT-4.1 with Fine-Tuned Models",
    shortName: "OpenAI GPT-4.1"
  };
}
