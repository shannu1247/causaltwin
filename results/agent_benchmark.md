Model: openai/gpt-oss-120b (Groq)

| Scenario | Tools called | LLM calls | Input tokens | Output tokens | Total | End-to-end latency |
|---|---|---|---|---|---|---|
| Root cause (why?) | explain_variable | 2 | 1356 | 235 | 1591 | 1.63 s |
| What-if | what_if | 2 | 1380 | 233 | 1613 | 2.83 s |
| Smallest fix | recommend_fix | 2 | 1750 | 456 | 2206 | 14.98 s |
