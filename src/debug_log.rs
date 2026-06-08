//! Full raw-event debug logging (MCP-SuperAssistant / MCP Inspector style).
//!
//! Enable with `QWEN_PROXY_DEBUG=1` (or `true`). Optional path:
//! `QWEN_PROXY_DEBUG_LOG=/path/to/events.ndjson` (default: `./qwen-proxy-debug.ndjson`).
//! Full payloads (prompts/buffers): `QWEN_PROXY_DEBUG_FULL=1`.

use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("QWEN_PROXY_DEBUG")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
});

static DEBUG_FULL: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("QWEN_PROXY_DEBUG_FULL")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
});

static LOG_PATH: LazyLock<PathBuf> = LazyLock::new(|| {
    std::env::var("QWEN_PROXY_DEBUG_LOG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("qwen-proxy-debug.ndjson"))
});

static WRITER: LazyLock<Mutex<Option<std::fs::File>>> = LazyLock::new(|| Mutex::new(None));

const PREVIEW_MAX: usize = 500;
const DELTA_LOG_MAX: usize = 200;

fn preview(text: &str) -> String {
    text.chars().take(PREVIEW_MAX).collect()
}

pub fn enabled() -> bool {
    *ENABLED
}

pub fn log_path_display() -> String {
    LOG_PATH.display().to_string()
}

fn with_writer<F>(f: F)
where
    F: FnOnce(&mut std::fs::File),
{
    if !*ENABLED {
        return;
    }
    let mut guard = match WRITER.lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    if guard.is_none() {
        match OpenOptions::new().create(true).append(true).open(LOG_PATH.as_path()) {
            Ok(file) => {
                tracing::info!(path = %LOG_PATH.display(), "QWEN_PROXY_DEBUG: writing raw event log");
                *guard = Some(file);
            }
            Err(e) => {
                tracing::warn!(error = %e, "QWEN_PROXY_DEBUG: failed to open log file");
                return;
            }
        }
    }
    if let Some(file) = guard.as_mut() {
        f(file);
    }
}

fn write_line(kind: &str, payload: Value) {
    with_writer(|file| {
        let line = json!({
            "ts": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            "kind": kind,
            "schema_version": 1,
            "payload": payload,
        });
        if let Ok(s) = serde_json::to_string(&line) {
            if let Err(e) = writeln!(file, "{s}") {
                tracing::warn!(error = %e, "QWEN_PROXY_DEBUG: failed to write log line");
            }
            if let Err(e) = file.flush() {
                tracing::warn!(error = %e, "QWEN_PROXY_DEBUG: failed to flush log");
            }
        }
    });
}

fn prompt_len_bucket(len: usize) -> &'static str {
    match len {
        0..=1024 => "0-1k",
        1025..=10_240 => "1k-10k",
        _ => "10k+",
    }
}

pub fn request_start(
    completion_id: &str,
    stream: bool,
    client_key: &str,
    tool_names: &[&str],
    prompt_len: usize,
) {
    write_line(
        "request.start",
        json!({
            "completion_id": completion_id,
            "request_id": completion_id,
            "stream": stream,
            "client_key": client_key,
            "tool_names": tool_names,
            "tool_count": tool_names.len(),
            "prompt_len_bucket": prompt_len_bucket(prompt_len),
        }),
    );
}

pub fn upstream_sse_line(raw_line: &str) {
    if *DEBUG_FULL {
        write_line("upstream.sse_line", json!({ "line": raw_line }));
    } else {
        write_line(
            "upstream.sse_line",
            json!({ "line_preview": preview(raw_line), "len": raw_line.len() }),
        );
    }
}

pub fn upstream_sse_event(raw_data: &str, parsed: Option<&Value>, completion_id: &str) {
    if *DEBUG_FULL {
        write_line(
            "upstream.sse_event",
            json!({
                "completion_id": completion_id,
                "raw": raw_data,
                "parsed": parsed
            }),
        );
    } else {
        write_line(
            "upstream.sse_event",
            json!({
                "completion_id": completion_id,
                "raw_preview": preview(raw_data),
                "raw_len": raw_data.len(),
                "parsed_keys": parsed.and_then(|p| {
                    p.as_object().map(|o| o.keys().cloned().collect::<Vec<_>>())
                }),
            }),
        );
    }
}

pub fn upstream_sse_delta(delta: &str, completion_id: &str) {
    write_line(
        "upstream.delta",
        json!({
            "completion_id": completion_id,
            "len": delta.len(),
            "preview": preview(&delta[..delta.len().min(DELTA_LOG_MAX)]),
        }),
    );
}

pub fn parse_hold(completion_id: &str, active: bool, buffer_len: usize) {
    write_line(
        "parse.hold",
        json!({
            "completion_id": completion_id,
            "hold_active": active,
            "buffer_len": buffer_len,
        }),
    );
}

pub fn tool_buffer_snapshot(buffer: &str, phase: &str, completion_id: &str) {
    if *DEBUG_FULL {
        write_line(
            "parse.tool_buffer",
            json!({
                "completion_id": completion_id,
                "phase": phase,
                "len": buffer.len(),
                "text": buffer
            }),
        );
    } else {
        write_line(
            "parse.tool_buffer",
            json!({
                "completion_id": completion_id,
                "phase": phase,
                "len": buffer.len(),
                "preview": preview(buffer),
            }),
        );
    }
}

pub fn tool_detect(
    completion_id: &str,
    phase: &str,
    strategy: &str,
    tool_name: Option<&str>,
    accepted: bool,
    available: &[&str],
    text_preview: &str,
) {
    write_line(
        "parse.tool_detect",
        json!({
            "completion_id": completion_id,
            "phase": phase,
            "strategy": strategy,
            "tool_name": tool_name,
            "accepted": accepted,
            "available_tools": available,
            "text_preview": preview(text_preview),
        }),
    );
}

pub fn downstream_chunk(completion_id: &str, chunk_data: &str) {
    if *DEBUG_FULL {
        write_line(
            "downstream.chunk",
            json!({ "completion_id": completion_id, "data": chunk_data }),
        );
    } else {
        write_line(
            "downstream.chunk",
            json!({
                "completion_id": completion_id,
                "data_preview": preview(chunk_data),
                "data_len": chunk_data.len(),
            }),
        );
    }
}

pub fn stream_end(
    completion_id: &str,
    emitted_tool_call: bool,
    tool_call_count: usize,
    full_text_len: usize,
    tool_buffer_len: usize,
) {
    write_line(
        "stream.end",
        json!({
            "completion_id": completion_id,
            "emitted_tool_call": emitted_tool_call,
            "tool_call_count": tool_call_count,
            "full_text_len": full_text_len,
            "tool_buffer_len": tool_buffer_len,
        }),
    );
}
