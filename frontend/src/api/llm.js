import { apiRequest } from "./client";

export async function fetchProviders() {
  return apiRequest("/api/llm/providers");
}

export async function testProviderConnection({ provider, model, apiKeyOverride }) {
  const headers = apiKeyOverride ? { "X-LLM-API-Key": apiKeyOverride } : {};
  return apiRequest("/api/llm/test", {
    method: "POST",
    body: { provider, model: model || null },
    headers,
  });
}

export async function runPromptStudio({
  prompt,
  provider,
  model,
  audience,
  tone,
  wordLimit,
  outputFormat,
  language,
  temperature,
  maxTokens,
  apiKeyOverride,
}) {
  const headers = apiKeyOverride ? { "X-LLM-API-Key": apiKeyOverride } : {};
  return apiRequest("/api/llm/run", {
    method: "POST",
    body: {
      prompt,
      provider,
      model: model || null,
      audience: audience || null,
      tone: tone || null,
      word_limit: wordLimit ? Number(wordLimit) : null,
      output_format: outputFormat || null,
      language: language || "English",
      temperature: Number(temperature ?? 0.7),
      max_tokens: Number(maxTokens ?? 1024),
    },
    headers,
  });
}
