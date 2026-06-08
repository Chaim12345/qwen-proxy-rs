mod qwen;
mod session;

use anyhow::{bail, Context, Result};
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Json,
    },
    routing::{get, post},
    Router,
};
use futures::StreamExt;
use qwen::*;
use session::SessionManager;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, error, info, warn};

use reqwest::header::{HeaderMap, HeaderValue};
use tower_http::cors::{Any, CorsLayer};

fn qwen_default_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "user-agent",
        HeaderValue::from_static(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        ),
    );
    headers.insert("referer", HeaderValue::from_static("https://chat.qwen.ai/"));
    headers.insert("source", HeaderValue::from_static("web"));
    headers.insert("version", HeaderValue::from_static("0.8.0"));
    headers
}

fn qwen_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(120))
        .default_headers(qwen_default_headers())
        .build()
        .context("Failed to build HTTP client")
}

const MODEL_NAME: &str = "qwen3.7-max";
const QWEN_API_BASE: &str = "https://chat.qwen.ai/api/v2";

struct AppState {
    sessions: SessionManager,
    http: reqwest::Client,
    token: String,
}

fn load_token() -> Result<String> {
    if let Ok(t) = std::env::var("QWEN_TOKEN") {
        if !t.is_empty() {
            info!("Loaded QWEN_TOKEN from environment");
            return Ok(t);
        }
    }

    if let Some(home) = dirs::home_dir() {
        let path = home.join(".qwen_session.json");
        if path.exists() {
            let content = std::fs::read_to_string(&path)
                .with_context(|| format!("Failed to read {}", path.display()))?;
            let sf: serde_json::Value =
                serde_json::from_str(&content).context("Failed to parse .qwen_session.json")?;
            if let Some(t) = sf["token"].as_str() {
                if !t.is_empty() {
                    info!("Loaded token from {}", path.display());
                    return Ok(t.to_string());
                }
            }
        }
    }

    bail!("No QWEN_TOKEN found. Set QWEN_TOKEN env var or create ~/.qwen_session.json");
}

fn model_info(id: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "model",
        "created": 1700000000,
        "owned_by": "qwen",
        "permission": [],
        "root": id,
        "parent": null
    })
}

fn openai_error(
    status: StatusCode,
    message: impl Into<String>,
    r#type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> (StatusCode, Json<serde_json::Value>) {
    let mut err = serde_json::json!({
        "message": message.into(),
        "type": r#type,
    });
    if let Some(p) = param {
        err["param"] = p.into();
    }
    if let Some(c) = code {
        err["code"] = c.into();
    }
    (status, Json(serde_json::json!({"error": err})))
}

fn bad_request(message: impl Into<String>) -> (StatusCode, Json<serde_json::Value>) {
    openai_error(
        StatusCode::BAD_REQUEST,
        message,
        "invalid_request_error",
        None,
        None,
    )
}

const MODELS_JSON: &str = r#"{"object":"list","data":[
{"id":"qwen3.7-max","object":"model","created":1700000000,"owned_by":"qwen","permission":[],"root":"qwen3.7-max","parent":null},
{"id":"qwen3.6-plus","object":"model","created":1700000000,"owned_by":"qwen","permission":[],"root":"qwen3.6-plus","parent":null},
{"id":"qwen3.6-max-preview","object":"model","created":1700000000,"owned_by":"qwen","permission":[],"root":"qwen3.6-max-preview","parent":null},
{"id":"gpt-4","object":"model","created":1700000000,"owned_by":"qwen","permission":[],"root":"gpt-4","parent":null},
{"id":"gpt-4o","object":"model","created":1700000000,"owned_by":"qwen","permission":[],"root":"gpt-4o","parent":null},
{"id":"gpt-3.5-turbo","object":"model","created":1700000000,"owned_by":"qwen","permission":[],"root":"gpt-3.5-turbo","parent":null}
]}"#;

async fn models_handler() -> Json<serde_json::Value> {
    Json(serde_json::from_str(MODELS_JSON).unwrap())
}

async fn model_handler(
    axum::extract::Path(model_id): axum::extract::Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    if model_id == MODEL_NAME
        || model_id == "qwen3.6-plus"
        || model_id == "qwen3.6-max-preview"
        || model_id == "gpt-4"
        || model_id == "gpt-4o"
        || model_id == "gpt-3.5-turbo"
    {
        let resolved_id =
            if model_id == "gpt-4" || model_id == "gpt-4o" || model_id == "gpt-3.5-turbo" {
                MODEL_NAME
            } else {
                &model_id
            };
        Ok(Json(model_info(resolved_id)))
    } else {
        Err(openai_error(
            StatusCode::NOT_FOUND,
            format!("Model '{}' not found", model_id),
            "invalid_request_error",
            Some("model"),
            Some("model_not_found"),
        ))
    }
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok", "model": MODEL_NAME}))
}

async fn embeddings_handler(
    body: axum::body::Bytes,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let v: serde_json::Value =
        serde_json::from_slice(&body).map_err(|e| bad_request(format!("Invalid JSON: {}", e)))?;

    // Handle both string and array-of-strings input (both valid per OpenAI API).
    let (input_texts, total_input_len): (Vec<String>, usize) =
        if let Some(arr) = v.get("input").and_then(|i| i.as_array()) {
            let texts: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
            let total_len = texts.iter().map(|s| s.len()).sum();
            (texts, total_len)
        } else {
            let text = v.get("input").and_then(|i| i.as_str()).unwrap_or("");
            (vec![text.to_string()], text.len())
        };
    let dims = v.get("dimensions").and_then(|d| d.as_u64()).unwrap_or(1536) as usize;
    let embedding: Vec<f64> = vec![0.0; dims];
    let tokens = std::cmp::max(1, total_input_len / 4);

    let model = request_model(&v);

    let data_entries: Vec<serde_json::Value> = input_texts
        .iter()
        .enumerate()
        .map(|(idx, _)| {
            serde_json::json!({
                "object": "embedding",
                "embedding": embedding,
                "index": idx
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "object": "list",
        "data": data_entries,
        "model": model,
        "usage": {
            "prompt_tokens": tokens,
            "total_tokens": tokens
        }
    })))
}

fn estimate_tokens(text: &str) -> usize {
    std::cmp::max(1, text.len() / 4)
}

fn request_model(v: &serde_json::Value) -> String {
    v.get("model")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .unwrap_or(MODEL_NAME)
        .to_string()
}

fn build_stream_chunk(
    id: &str,
    model: &str,
    created: i64,
    delta: serde_json::Value,
    finish_reason: Option<&str>,
) -> String {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
    .to_string()
}

/// Build an SSE chunk with reasoning_content (OpenAI-compatible thinking field).
#[allow(dead_code)]
fn build_reasoning_chunk(
    id: &str,
    model: &str,
    created: i64,
    reasoning: &str,
    finish_reason: Option<&str>,
) -> String {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "reasoning_content": reasoning
            },
            "finish_reason": finish_reason
        }]
    })
    .to_string()
}

fn build_tool_call_stream_chunks(
    id: &str,
    model: &str,
    created: i64,
    tool_call_id: &str,
    name: &str,
    args_json: &str,
) -> Vec<String> {
    let mut chunks = Vec::new();
    chunks.push(build_stream_chunk(
        id,
        model,
        created,
        serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "index": 0,
                "id": tool_call_id,
                "type": "function",
                "function": { "name": name, "arguments": "" }
            }]
        }),
        None,
    ));

    // Split at character boundaries to avoid splitting multi-byte UTF-8 sequences
    let args_chars: Vec<char> = args_json.chars().collect();
    let chunk_size = 8;
    for chunk_start in (0..args_chars.len()).step_by(chunk_size) {
        let chunk_end = std::cmp::min(chunk_start + chunk_size, args_chars.len());
        let arg_piece: String = args_chars[chunk_start..chunk_end].iter().collect();
        chunks.push(build_stream_chunk(
            id,
            model,
            created,
            serde_json::json!({
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": arg_piece.to_string() }
                }]
            }),
            None,
        ));
    }

    chunks.push(build_stream_chunk(
        id,
        model,
        created,
        serde_json::json!({}),
        Some("tool_calls"),
    ));
    chunks
}

fn qwen_sse_json_from_line(line: &str) -> Option<serde_json::Value> {
    let data = line.trim().strip_prefix("data: ")?.trim();
    if data.is_empty() || data == "[DONE]" {
        return None;
    }
    serde_json::from_str(data).ok()
}

#[allow(dead_code)]
fn append_sse_delta(full_text: &mut String, ch: &serde_json::Value) {
    if let Some(delta) = extract_qwen_sse_delta(ch) {
        full_text.push_str(&delta);
    }
}

/// Hash of the request `tools` array so identical prompts with different tool sets stay isolated.
fn tools_fingerprint(v: &serde_json::Value) -> u64 {
    let Some(tools) = v.get("tools").and_then(|t| t.as_array()) else {
        return 0;
    };
    if tools.is_empty() {
        return 0;
    }
    let serialized = serde_json::to_string(tools).unwrap_or_default();
    let mut hasher = DefaultHasher::new();
    serialized.hash(&mut hasher);
    hasher.finish()
}

fn session_tools_suffix(v: &serde_json::Value) -> String {
    let fp = tools_fingerprint(v);
    if fp == 0 {
        String::new()
    } else {
        format!(":t{:x}", fp)
    }
}

/// Stable key so multi-turn requests reuse the same Qwen chat_id.
fn client_session_key(v: &serde_json::Value) -> String {
    let tools_suffix = session_tools_suffix(v);
    if let Some(user) = v.get("user").and_then(|u| u.as_str()) {
        if !user.is_empty() {
            return format!("user:{}{}", user, tools_suffix);
        }
    }
    if let Some(meta) = v.get("metadata") {
        for key in ["session_id", "conversation_id", "chat_id"] {
            if let Some(id) = meta.get(key).and_then(|x| x.as_str()) {
                if !id.is_empty() {
                    return format!("meta:{}:{}{}", key, id, tools_suffix);
                }
            }
        }
    }
    let messages = v
        .get("messages")
        .or_else(|| v.get("input"))
        .and_then(|m| m.as_array());
    if let Some(msgs) = messages {
        // Fallback for clients that do not send `user` or metadata session IDs:
        // use the first user message as the conversation seed. Hashing every
        // user message makes the key change on every turn, which breaks Qwen
        // chat reuse and parent_id chaining for multi-turn clients.
        let mut hasher = DefaultHasher::new();
        for m in msgs {
            if m.get("role").and_then(|r| r.as_str()) == Some("user") {
                let content = qwen::message_content_to_string(
                    m.get("content").unwrap_or(&serde_json::Value::Null),
                );
                if !content.is_empty() {
                    content.hash(&mut hasher);
                    return format!("conv:{:x}{}", hasher.finish(), tools_suffix);
                }
            }
        }
    }
    format!("ephemeral:{}", uuid::Uuid::new_v4())
}

/// Make a corrective Qwen API call when the model tried a non-existent tool.
/// Sends a follow-up message in the same chat asking the model to use the right tool.
async fn make_corrective_qwen_call(
    http: &reqwest::Client,
    token: &str,
    chat_id: &str,
    parent_id: Option<&str>,
    correction_msg: &str,
) -> Option<String> {
    let payload = qwen_payload(chat_id, parent_id, correction_msg);

    let resp = http
        .post(format!(
            "{}/chat/completions?chat_id={}",
            QWEN_API_BASE, chat_id
        ))
        .header("accept", "text/event-stream")
        .header("content-type", "application/json")
        .header("referer", "https://chat.qwen.ai/")
        .header("source", "web")
        .header("version", "0.8.0")
        .header("cookie", format!("token={}", token))
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            error!(error = %e, "Corrective Qwen call failed");
            e
        })
        .ok()?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        error!(status = %status, body = %body[..body.len().min(300)], "Corrective Qwen call returned error");
        return None;
    }

    let mut buf = String::new();
    let mut full_text = String::new();
    let mut stream = resp.bytes_stream();

    while let Some(chunk_result) = stream.next().await {
        let chunk = match chunk_result {
            Ok(c) => c,
            Err(e) => {
                error!(error = %e, "Corrective stream error");
                return None;
            }
        };

        buf.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim().to_string();
            buf.drain(..=nl);
            if !line.starts_with("data: ") {
                continue;
            }
            let d = line[6..].trim().to_string();
            if d.is_empty() || d == "[DONE]" {
                continue;
            }
            if let Ok(ch) = serde_json::from_str::<serde_json::Value>(&d) {
                let (phase, delta_text) = extract_qwen_sse_delta_full(&ch);
                match phase {
                    Some("thinking") | Some("thinking_summary") | Some("search") => {}
                    _ => {
                        if let Some(text) = delta_text {
                            full_text.push_str(&text);
                        }
                    }
                }
            }
        }
    }

    if full_text.is_empty() {
        None
    } else {
        Some(full_text)
    }
}

async fn handler(
    State(st): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Result<axum::response::Response, (StatusCode, Json<serde_json::Value>)> {
    // Check full 4-byte zstd magic number: 0x28 0xB5 0x2F 0xFD
    let json_bytes = if body.len() >= 4
        && body[0] == 0x28
        && body[1] == 0xB5
        && body[2] == 0x2F
        && body[3] == 0xFD
    {
        zstd::decode_all(&body[..])
            .map_err(|e| bad_request(format!("zstd decompression failed: {}", e)))?
    } else {
        body.to_vec()
    };

    let v: serde_json::Value = serde_json::from_slice(&json_bytes)
        .map_err(|e| bad_request(format!("Invalid JSON: {}", e)))?;

    let messages = if let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) {
        msgs
    } else if let Some(input) = v.get("input").and_then(|m| m.as_array()) {
        input
    } else {
        return Err(bad_request("messages or input array is required"));
    };

    if messages.is_empty() {
        return Err(bad_request("messages array cannot be empty"));
    }

    let is_responses_api = v.get("input").is_some() && v.get("messages").is_none();
    let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let msg = build_message(&v);
    let tools = parse_tools(&v);

    debug!(
        messages = messages.len(),
        stream = is_stream,
        "Processing request"
    );

    let client_key = client_session_key(&v);
    let session = st
        .sessions
        .acquire(&client_key, &st.token)
        .await
        .map_err(|e| {
            error!(error = %e, client_key = %client_key, "Failed to acquire session");
            let status = if e.to_string().contains("expired") {
                StatusCode::UNAUTHORIZED
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            openai_error(status, e.to_string(), "server_error", None, None)
        })?;

    let session_id = session.chat_id.clone();
    let parent_id = session.parent_id.clone();
    let parent_store = session.parent_store.clone();
    let parent_store_for_stream = parent_store.clone();

    // build_message() already appends format_tools_prompt_footer() with the
    // structured tool definitions and context-aware instructions, so we only
    // prepend an extra explicit instruction when tools are present.
    let prompt = if tools.is_empty() {
        msg
    } else {
        format!(
            "{}\n\nWhen you need to use a function, respond with: {{\"tool\":\"<name>\",\"args\":{{...}}}}.",
            msg
        )
    };

    let payload = qwen_payload(&session_id, parent_id.as_deref(), &prompt);

    let resp = st
        .http
        .post(format!(
            "{}/chat/completions?chat_id={}",
            QWEN_API_BASE, session_id
        ))
        .header("accept", "text/event-stream")
        .header("content-type", "application/json")
        .header("referer", "https://chat.qwen.ai/")
        .header("source", "web")
        .header("version", "0.8.0")
        .header("cookie", format!("token={}", st.token))
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            error!(error = %e, "Failed to call Qwen API");
            openai_error(
                StatusCode::BAD_GATEWAY,
                format!("Qwen API error: {}", e),
                "server_error",
                None,
                None,
            )
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body_text = resp.text().await.unwrap_or_default();
        error!(
            status = %status,
            body_preview = %&body_text[..body_text.len().min(500)],
            "Qwen chat/completions returned error"
        );
        if status.as_u16() == 429 || body_text.contains("in progress") {
            return Err(openai_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Qwen chat is busy (another message in flight on this chat_id)",
                "rate_limit_exceeded",
                None,
                Some("chat_in_progress"),
            ));
        }
        return Err(openai_error(
            StatusCode::BAD_GATEWAY,
            format!("Qwen API returned {}", status),
            "server_error",
            None,
            None,
        ));
    }

    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();
    let prompt_tokens = estimate_tokens(&prompt);
    let model = request_model(&v);

    if is_stream {
        // TRUE STREAMING: Forward chunks as they arrive from Qwen
        let stream = resp.bytes_stream();
        let tools_present = !tools.is_empty();
        let mut buf = String::with_capacity(4096);
        let mut full_text = String::with_capacity(4096);
        let mut last_parent_id = parent_id.clone();

        // Track what we've streamed to avoid duplicates
        let mut streamed_len = 0usize;
        let completion_id_clone = completion_id.clone();
        let model_clone = model.clone();
        let created_clone = created;

        let sse_stream = async_stream::stream! {
            let mut byte_stream = std::pin::pin!(stream);

            while let Some(chunk_result) = byte_stream.next().await {
                let chunk = match chunk_result {
                    Ok(c) => c,
                    Err(e) => {
                        error!(error = %e, "Stream error during streaming");
                        // Yield error chunk and stop
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(
                            build_stream_chunk(&completion_id_clone, &model_clone, created_clone,
                                serde_json::json!({"content": format!("Stream error: {}", e)}),
                                Some("stop"))
                        ));
                        yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
                        return;
                    }
                };

                buf.push_str(&String::from_utf8_lossy(&chunk));

                // Process complete SSE lines as they arrive
                while let Some(nl) = buf.find('\n') {
                    let line = buf[..nl].trim().to_string();
                    buf.drain(..=nl);
                    if let Some(ch) = qwen_sse_json_from_line(&line) {
                        if let Some(pid) = extract_response_parent_id(&ch) {
                            last_parent_id = Some(pid);
                        }
                        let (phase, delta_text) = extract_qwen_sse_delta_full(&ch);
                        match phase {
                            Some("thinking") | Some("thinking_summary") => {
                                if let Some(text) = delta_text {
                                    yield Ok::<_, std::convert::Infallible>(Event::default().data(
                                        build_reasoning_chunk(&completion_id_clone, &model_clone, created_clone,
                                            &text, None)
                                    ));
                                }
                            }
                            Some("search") => {}
                            _ => {
                                if let Some(text) = delta_text {
                                    full_text.push_str(&text);

                                    // Stream new content immediately
                                    let visible = stream_client_visible_new(
                                        &full_text,
                                        streamed_len,
                                        tools_present
                                    );
                                    if !visible.is_empty() {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(
                                            build_stream_chunk(&completion_id_clone, &model_clone, created_clone,
                                                serde_json::json!({"content": visible}), None)
                                        ));
                                        streamed_len = full_text.len();
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some(ch) = qwen_sse_json_from_line(&buf) {
                if let Some(pid) = extract_response_parent_id(&ch) {
                    last_parent_id = Some(pid);
                }
                let (phase, delta_text) = extract_qwen_sse_delta_full(&ch);
                match phase {
                    Some("thinking") | Some("thinking_summary") => {
                        if let Some(text) = delta_text {
                            yield Ok::<_, std::convert::Infallible>(Event::default().data(
                                build_reasoning_chunk(&completion_id_clone, &model_clone, created_clone, &text, None)
                            ));
                        }
                    }
                    Some("search") => {}
                    _ => {
                        if let Some(text) = delta_text {
                            full_text.push_str(&text);
                            let visible = stream_client_visible_new(&full_text, streamed_len, tools_present);
                            if !visible.is_empty() {
                                yield Ok::<_, std::convert::Infallible>(Event::default().data(
                                    build_stream_chunk(&completion_id_clone, &model_clone, created_clone,
                                        serde_json::json!({"content": visible}), None)
                                ));
                            }
                        }
                    }
                }
            }

            // Stream ended - persist parent ID to session store
            if let Some(ref pid) = last_parent_id {
                *parent_store_for_stream.lock().await = Some(pid.clone());
            }

            let (tc, rejections) = detect_tool(&full_text, &tools);

            if !rejections.is_empty() {
                let available: Vec<String> = tools.iter()
                    .filter_map(|t| t["name"].as_str().map(|s| s.to_string()))
                    .collect();
                let msg = format_rejections(&rejections, &available);
                yield Ok::<_, std::convert::Infallible>(Event::default().data(
                    build_stream_chunk(&completion_id_clone, &model_clone, created_clone,
                        serde_json::json!({"content": format!("⚠ {msg}")}), None)
                ));
            }

            if let Some(tc) = tc {
                info!(tool = %tc.name, "Detected tool call (streaming)");
                let tool_call_id = format!("call_{}", uuid::Uuid::new_v4());
                let args = serde_json::to_string(&tc.args).unwrap_or_else(|_| "{}".to_string());
                for chunk in build_tool_call_stream_chunks(
                    &completion_id_clone, &model_clone, created_clone, &tool_call_id, &tc.name, &args,
                ) {
                    yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk));
                }
            } else {
                yield Ok::<_, std::convert::Infallible>(Event::default().data(
                    build_stream_chunk(&completion_id_clone, &model_clone, created_clone,
                        serde_json::json!({}), Some("stop"))
                ));
            }
            yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
        };

        return Ok(Sse::new(sse_stream)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .text("keep-alive-text"),
            )
            .into_response());
    } else {
        let mut buf = String::new();
        let mut full_text = String::new();
        let mut full_raw = String::new();
        let mut reasoning_text = String::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_result) = stream.next().await {
            let chunk = chunk_result.map_err(|e| {
                error!(error = %e, "Stream error");
                openai_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Stream error: {}", e),
                    "server_error",
                    None,
                    None,
                )
            })?;

            let chunk_str = String::from_utf8_lossy(&chunk);
            full_raw.push_str(&chunk_str);
            buf.push_str(&chunk_str);

            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                if let Some(ch) = qwen_sse_json_from_line(&line) {
                    if let Some(pid) = extract_response_parent_id(&ch) {
                        session.set_parent_id(pid).await;
                    }
                    let (phase, delta_text) = extract_qwen_sse_delta_full(&ch);
                    match phase {
                        Some("thinking") | Some("thinking_summary") => {
                            if let Some(text) = delta_text {
                                reasoning_text.push_str(&text);
                            }
                        }
                        _ => {
                            if let Some(text) = delta_text {
                                full_text.push_str(&text);
                            }
                        }
                    }
                }
            }
        }

        if let Some(ch) = qwen_sse_json_from_line(&buf) {
            if let Some(pid) = extract_response_parent_id(&ch) {
                session.set_parent_id(pid).await;
            }
            let (phase, delta_text) = extract_qwen_sse_delta_full(&ch);
            match phase {
                Some("thinking") | Some("thinking_summary") => {
                    if let Some(text) = delta_text {
                        reasoning_text.push_str(&text);
                    }
                }
                _ => {
                    if let Some(text) = delta_text {
                        full_text.push_str(&text);
                    }
                }
            }
        }

        let completion_tokens = estimate_tokens(&full_text);
        let total_tokens = prompt_tokens + completion_tokens;

        if full_text.is_empty() {
            // Check full raw response (not just the trailing buf) for upstream errors.
            if let Some(err) = parse_qwen_upstream_error(&full_raw) {
                return Err(openai_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    err,
                    "rate_limit_exceeded",
                    None,
                    Some("rate_limit"),
                ));
            }
        }

        // *** TOOL ERROR DETECTION AND CORRECTION (non-stream) ***
        // Guarded by `looks_like_tool_call_attempt` — see streaming branch above.
        if !tools.is_empty()
            && contains_tool_not_found_error(&full_text)
            && has_tool_call_json_evidence(&full_text)
        {
            if let Some(missing_name) = extract_missing_tool_name(&full_text) {
                warn!(
                    missing_tool = %missing_name,
                    "Model tried non-existent tool — sending corrective follow-up (non-stream)"
                );

                let available: Vec<String> = tools
                    .iter()
                    .filter_map(|t| t["name"].as_str().map(|s| s.to_string()))
                    .collect();

                let correction_msg = format!(
                    "Tool '{}' does not exist. Available tools: {}. \
                     Please call the correct tool now using the exact name from the list.",
                    missing_name,
                    available.join(", ")
                );

                if let Some(corrected) = make_corrective_qwen_call(
                    &st.http,
                    &st.token,
                    &session_id,
                    parent_id.as_deref(),
                    &correction_msg,
                )
                .await
                {
                    info!(
                        corrected_len = corrected.len(),
                        "Got corrected response (non-stream)"
                    );
                    full_text = corrected;
                } else {
                    warn!("Corrective call failed — returning original response (non-stream)");
                }
            }
        }

        let (tc, rejections) = detect_tool(&full_text, &tools);

        // Forward any tool rejections as warnings in the response.
        let rejection_warning: Option<String> = if rejections.is_empty() {
            None
        } else {
            let available: Vec<String> = tools
                .iter()
                .filter_map(|t| t["name"].as_str().map(|s| s.to_string()))
                .collect();
            Some(format_rejections(&rejections, &available))
        };

        if let Some(tc) = tc {
            info!(tool = %tc.name, "Detected tool call");
            let tool_call_id = format!("call_{}", uuid::Uuid::new_v4());
            let args = serde_json::to_string(&tc.args).unwrap_or_else(|_| "{}".to_string());

            if is_responses_api {
                let mut resp = serde_json::json!({
                    "id": completion_id,
                    "object": "response",
                    "created_at": created,
                    "model": model,
                    "output": [{
                        "type": "function_call",
                        "id": tool_call_id,
                        "call_id": tool_call_id,
                        "name": tc.name,
                        "arguments": args
                    }],
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": completion_tokens,
                        "total_tokens": total_tokens
                    }
                });
                if let Some(ref w) = rejection_warning {
                    resp["_tool_rejection_warning"] = serde_json::json!(w);
                }
                Ok(Json(resp).into_response())
            } else {
                let mut resp = serde_json::json!({
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": tool_call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args
                                }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens
                    }
                });
                if let Some(ref w) = rejection_warning {
                    resp["_tool_rejection_warning"] = serde_json::json!(w);
                }
                if !reasoning_text.is_empty() {
                    resp["choices"][0]["message"]["reasoning_content"] =
                        serde_json::json!(&reasoning_text);
                }
                Ok(Json(resp).into_response())
            }
        } else {
            let visible = client_visible_content(&full_text, None, !tools.is_empty());
            info!(len = visible.len(), "Returning text response");

            if is_responses_api {
                let mut resp = serde_json::json!({
                    "id": completion_id,
                    "object": "response",
                    "created_at": created,
                    "model": model,
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": visible}]
                    }],
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": completion_tokens,
                        "total_tokens": total_tokens
                    }
                });
                if let Some(ref w) = rejection_warning {
                    resp["_tool_rejection_warning"] = serde_json::json!(w);
                }
                if !reasoning_text.is_empty() {
                    resp["output"][0]["content"].as_array_mut().unwrap().insert(
                        0,
                        serde_json::json!({"type": "reasoning_text", "text": &reasoning_text}),
                    );
                }
                Ok(Json(resp).into_response())
            } else {
                let mut resp = serde_json::json!({
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": visible
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens
                    }
                });
                if let Some(ref w) = rejection_warning {
                    resp["_tool_rejection_warning"] = serde_json::json!(w);
                }
                if !reasoning_text.is_empty() {
                    resp["choices"][0]["message"]["reasoning_content"] =
                        serde_json::json!(&reasoning_text);
                }
                Ok(Json(resp).into_response())
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "qwen_proxy=info,tower_http=info".into()),
        )
        .init();

    let http = qwen_http_client()?;
    let token = load_token()?;

    let state = Arc::new(AppState {
        sessions: SessionManager::new(http.clone()),
        http,
        token,
    });

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/:model", get(model_handler))
        .route("/v1/chat/completions", post(handler))
        .route("/v1/responses", post(handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(state);

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8765);
    let addr = format!("0.0.0.0:{}", port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("Qwen OpenAI proxy listening on http://{}", addr);

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutting down");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_session_key_reuses_first_user_message_across_turns() {
        let first_turn = serde_json::json!({
            "messages": [
                {"role": "user", "content": "What is 42 * 37?"}
            ]
        });
        let second_turn = serde_json::json!({
            "messages": [
                {"role": "user", "content": "What is 42 * 37?"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": "{\"expression\":\"42 * 37\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "1554"},
                {"role": "user", "content": "Now give the final answer."}
            ]
        });

        assert_eq!(
            client_session_key(&first_turn),
            client_session_key(&second_turn)
        );
    }

    #[test]
    fn client_session_key_still_isolates_tool_sets() {
        let base = serde_json::json!({
            "messages": [{"role": "user", "content": "Use a tool."}],
            "tools": [{"type":"function","function":{"name":"calculator","parameters":{}}}]
        });
        let changed_tools = serde_json::json!({
            "messages": [{"role": "user", "content": "Use a tool."}],
            "tools": [{"type":"function","function":{"name":"weather","parameters":{}}}]
        });

        assert_ne!(
            client_session_key(&base),
            client_session_key(&changed_tools)
        );
    }

    #[test]
    fn qwen_sse_json_from_line_parses_data_without_newline() {
        let parsed = qwen_sse_json_from_line(
            r#"data: {"choices":[{"delta":{"phase":"answer","content":"ok"}}]}"#,
        )
        .expect("valid SSE JSON");

        assert_eq!(parsed["choices"][0]["delta"]["content"], "ok");
    }

    #[test]
    fn build_reasoning_chunk_uses_reasoning_content_delta() {
        let chunk = build_reasoning_chunk("id", "model", 123, "thinking", None);
        let parsed: serde_json::Value = serde_json::from_str(&chunk).expect("valid chunk JSON");

        assert_eq!(
            parsed["choices"][0]["delta"]["reasoning_content"],
            "thinking"
        );
        assert!(parsed["choices"][0]["delta"].get("content").is_none());
    }
}
