#!/usr/bin/env bash
# Run OpenAI-compat integration tests against a live qwen-proxy.
set -euo pipefail
cd "$(dirname "$0")/.."

PROXY_URL="${PROXY_URL:-http://127.0.0.1:8765/v1}"
BASE="${PROXY_URL%/v1}"

if ! curl -sf "${BASE}/health" >/dev/null; then
  echo "qwen-proxy not reachable at ${BASE} — start it first:" >&2
  echo "  cargo run --release" >&2
  exit 1
fi

export PROXY_URL
echo "Running openai_compat integration tests (serial) against ${PROXY_URL}"
cargo test --test openai_compat -- --ignored --test-threads=1 "$@"
