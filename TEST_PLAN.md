# Qwen Proxy Test Plan (research-backed)

See chat for full matrix. Run: `./tests/run_compat.sh --skip-perf`

## Research sources
- OpenAI function calling + streamed argument deltas
- Agents SDK streaming (tool_called / tool_output)
- Vercel AI SDK openai-compatible + toolCalls

## Suites (in order)
1. cargo test (21 unit in qwen.rs)
2. openai_compat 24 serial
3. openai_sdk_compat.ts
4. ai_sdk_test.mjs
5. agents_sdk_test.ts
6. toolcall_stress_test.mjs
7. contract_checklist_test.mjs
8. pi_opencode_compat_test.ts

## P0 cases
- TC tool_calls + finish_reason tool_calls
- TC stream argument reconstruction
- TC whitelist tools[]
- TC hold incomplete JSON
- TC multi-tool detect_all_tools
- TC 429 session recovery
