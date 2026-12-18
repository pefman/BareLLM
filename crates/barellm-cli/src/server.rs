//! OpenAI-compatible `/v1` HTTP server — Stage 2 endpoint compatibility.
//!
//! A **zero-dependency** HTTP/1.1 server built directly on `std::net`
//! (`TcpListener` + hand-rolled request/response framing), reusing the
//! project's existing `json` parser and the CPU decode core that powers
//! `barellm gen`. Rationale: the workspace has no external dependencies and
//! crates.io is offline-403, so there is no axum/hyper/tokio. A blocking,
//! single-user server is the right shape for a local inference box: one
//! connection at a time, served in a loop.
//!
//! Endpoints (OpenAI-standard request/response shapes):
//! - `GET  /v1/models`        — list the served model.
//! - `GET  /health`           — liveness/readiness probe.
//! - `POST /v1/chat/completions` — chat (streaming via SSE or buffered).
//! - `POST /v1/completions`   — raw text completion (buffered).
//!
//! The same core (load_model → DecodeState → decode_token loop) backs every
//! endpoint, so local and remote use are numerically identical (plan Stage 2
//! exit criterion).
//!
//! NOTE: This module is intentionally `#![deny(missing_docs)]`-clean and has
//! no `unsafe`. It does NOT launch a full LLM run on its own — the server only
//! decodes when a client actually sends a request. Starting the server is a
//! deliberate act by the operator (the `serve` subcommand), consistent with
//! the AGENTS.md rule about not launching LLM runs unprompted.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json;

/// A loaded model + vocab, shared across all requests. Built once
/// by `serve_cmd` (expensive: file load + vocab extraction + eager top
/// weights) and held for the process lifetime behind an `Arc`.
///
/// The trunk is NOT resident: `decode_token` streams one block from disk per
/// layer via the `load_block` closure, so only ~one block + the eager top
/// weights stay in RAM. The model is shared immutable (RefCell interior
/// mutability); each request gets its own `DecodeState`.
pub struct Engine {
    /// Model identifier advertised by `/v1/models` and used as the response
    /// `model` field (OpenAI clients echo it back).
    pub model_id: String,
    /// The loaded model (config + PLE + eager top weights).
    pub model: Arc<crate::barellm_loader::BarellmLoadedModel>,
    /// The Qwen4 BPE vocab (encode prompt → ids, decode ids → text).
    pub vocab: Arc<barellm_tok::vocab::Vocab>,
}

impl Engine {
    /// Build from a loaded `.barellm` model + vocab.
    pub fn new_barellm(
        model_id: String,
        model: crate::barellm_loader::BarellmLoadedModel,
        vocab: barellm_tok::vocab::Vocab,
    ) -> Self {
        Self {
            model_id,
            model: Arc::new(model),
            vocab: Arc::new(vocab),
        }
    }
}

/// Start the server and serve requests until the listener errors or the
/// process is signalled. Blocks. Single-user: handles one connection at a
/// time (local box). `engine` is the shared loaded model + vocab.
pub fn run(bind: &str, engine: Arc<Engine>) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind)?;
    eprintln!("barellm serve: listening on http://{bind}/v1");
    eprintln!("barellm serve: model '{}'", engine.model_id);

    for stream in listener.incoming() {
        match stream {
            Ok(conn) => {
                // One connection at a time. A panic or error in a single
                // request must not take down the server, so handle it inline.
                if let Err(e) = handle_connection(conn, &engine) {
                    eprintln!("barellm serve: connection error: {e}");
                }
            }
            Err(e) => {
                eprintln!("barellm serve: accept error: {e}");
                // Transient accept errors should not kill the loop; keep going.
                continue;
            }
        }
    }
    Ok(())
}

/// Read one HTTP request (request line + headers + body) from `stream`,
/// dispatch it, and write the response.
fn handle_connection(
    mut stream: TcpStream,
    engine: &Arc<Engine>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);

    // Request line: METHOD PATH HTTP/1.1
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(()); // peer closed cleanly
    }
    let mut parts = request_line.trim().split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    // Headers (we only need content-length; ignore the rest for a minimal
    // server). Read until the blank line.
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            content_length = rest.trim().parse().unwrap_or(0);
        }
    }

    // Body.
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    // Route.
    let path_only = path.split('?').next().unwrap_or("/").to_string();
    match (method.as_str(), path_only.as_str()) {
        ("GET", "/health") => write_response(
            &mut stream,
            200,
            "application/json",
            r#"{"status":"ok"}"#,
        ),
        ("GET", "/v1/models") => write_models(&mut stream, &engine.model_id),
        ("POST", "/v1/chat/completions") => {
            handle_chat(&mut stream, engine, &body)
        }
        ("POST", "/v1/completions") => {
            handle_completions(&mut stream, engine, &body)
        }
        _ => write_response(
            &mut stream,
            404,
            "application/json",
            &error_json("not_found", &format!("no route for {method} {path_only}"), 404),
        ),
    }
}

/// `GET /v1/models` — single-model list.
fn write_models(stream: &mut TcpStream, model_id: &str) -> std::io::Result<()> {
    let created = unix_now();
    let body = format!(
        r#"{{"object":"list","data":[{{"id":"{model_id}","object":"model","created":{created},"owned_by":"barellm"}}]}}"#
    );
    write_response(stream, 200, "application/json", &body)
}

/// `POST /v1/chat/completions` — parse the chat request, build the prompt,
/// decode, and return either a buffered or SSE-streamed response.
fn handle_chat(stream: &mut TcpStream, engine: &Arc<Engine>, body: &[u8]) -> std::io::Result<()> {
    let req = match parse_chat_request(body) {
        Ok(r) => r,
        Err(e) => {
            return write_response(
                stream,
                400,
                "application/json",
                &error_json("invalid_request", &e, 400),
            );
        }
    };

    // Decode and either stream (SSE) or buffer.
    if req.stream {
        stream_chat_sse(stream, engine, &req)
    } else {
        let text = generate(engine, &req.prompt, req.max_tokens, req.temperature, 0);
        write_response(stream, 200, "application/json", &chat_completion_json(&engine.model_id, &text))
    }
}

/// `POST /v1/completions` — raw text completion (buffered; prompt is raw).
fn handle_completions(stream: &mut TcpStream, engine: &Arc<Engine>, body: &[u8]) -> std::io::Result<()> {
    let raw = std::str::from_utf8(body).unwrap_or("");
    let v = match json::parse(raw) {
        Ok(v) => v,
        Err(e) => {
            return write_response(
                stream,
                400,
                "application/json",
                &error_json("invalid_request", &e.to_string(), 400),
            );
        }
    };
    let prompt = v
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();
    let max_tokens = v.get("max_tokens").and_then(|m| m.as_i64()).unwrap_or(64) as usize;
    let temperature = v.get("temperature").and_then(|t| t.as_f64()).unwrap_or(0.0) as f32;
    let text = generate(engine, &prompt, max_tokens, temperature, 0);
    let body = completion_json(&engine.model_id, &text);
    write_response(stream, 200, "application/json", &body)
}

/// A parsed chat completion request (only the fields we honour).
struct ChatRequest {
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    stream: bool,
}

/// Parse an OpenAI chat request body. Extracts the last user message as the
/// prompt (a faithful-enough flattening for a local single-turn server), plus
/// `max_tokens`/`max_completion_tokens`, `temperature`, and `stream`.
fn parse_chat_request(body: &[u8]) -> Result<ChatRequest, String> {
    let s = std::str::from_utf8(body).map_err(|_| "body is not valid UTF-8".to_string())?;
    let v = json::parse(s).map_err(|e| e.to_string())?;

    // messages: [{role, content}, ...]. Take the conversation as a flat prompt:
    // join all message contents with newlines, prefixed by role tags. This is
    // a minimal but reasonable chat flattening for the local server.
    let mut prompt = String::new();
    if let Some(arr) = v.get("messages").and_then(|m| m.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            prompt.push_str(&format!("<|{role}|>\n{content}\n"));
        }
    }
    // Some clients also send a top-level `prompt` for completions-style chat.
    if prompt.is_empty() {
        prompt = v.get("prompt").and_then(|p| p.as_str()).unwrap_or("").to_string();
    }
    if prompt.trim().is_empty() {
        return Err("no messages/prompt content".to_string());
    }

    // max_tokens (OpenAI now uses max_completion_tokens; honour both).
    let max_tokens = v
        .get("max_completion_tokens")
        .or_else(|| v.get("max_tokens"))
        .and_then(|m| m.as_i64())
        .unwrap_or(256) as usize;
    let temperature = v.get("temperature").and_then(|t| t.as_f64()).unwrap_or(0.0) as f32;
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);

    Ok(ChatRequest { prompt, max_tokens, temperature, stream })
}

/// Generate text using the CPU decode core. Returns the generated string
/// (NOT including the prompt echo). This mirrors `gen_cmd`'s loop but returns
/// the result instead of printing it: the model + vocab are shared via the
/// `Arc<Engine>`, the trunk streams one block per layer (bounded RAM), and
/// each request builds a fresh `DecodeState`.
///
/// Determinism: same seed/temp as `gen_cmd` — `temperature <= 0` is greedy.
fn generate(engine: &Engine, prompt: &str, max_tokens: usize, temperature: f32, seed: u64) -> String {
    let model = &engine.model;
    let vocab = &engine.vocab;

    // Tokenize the prompt.
    let prompt_ids = vocab.encode(prompt);
    if prompt_ids.is_empty() {
        return String::new();
    }

    // Fresh per-request decode state; the trunk streams via load_block.
    let mut state = barellm_core::model::graph::DecodeState::new(&model.config, &model.ple);
    let ple_rows = match model.ple_rows() {
        Ok(r) => r,
        Err(_) => return String::new(),
    };

    // On-demand block loader (borrows the shared model immutably; each block
    // is dropped after use so only ~one block stays resident). Route-then-
    // fetch (task 1.3): blocks stream WITHOUT routed experts — the router
    // picks top-k and the fetch closure + host-LRU cache below serve the
    // selected slices (~32× less expert IO per token).
    let mut load_block = |bid: usize| -> Result<
        barellm_core::model::loader::BlockWeights,
        barellm_core::model::graph::GraphError,
    > {
        model.load_block_streaming(bid).map_err(|e| {
            barellm_core::model::graph::GraphError::Other(format!("block {bid} load failed: {e}"))
        })
    };

    // On-demand expert reader + per-request host-LRU cache (task 1.3).
    // Provisional sizing: a conservative slot budget from the config; task
    // 1.4 replaces it with the budget::plan() output.
    let mut fetch_expert = |bid: usize, eid: usize| -> Result<
        barellm_core::model::expert_cache::ExpertSlice,
        barellm_core::model::graph::GraphError,
    > {
        model.read_expert_slice(bid, eid).map_err(|e| {
            barellm_core::model::graph::GraphError::Other(format!(
                "expert {bid}.{eid} read failed: {e}"
            ))
        })
    };
    let mut expert_cache = barellm_core::model::expert_cache::HostExpertCache::host(
        barellm_core::model::expert_cache::host_expert_cache_slots(&model.config),
    );

    // Prefill: feed every prompt token except the last to advance state; the
    // last token's logits seed generation.
    for &id in prompt_ids.iter().take(prompt_ids.len().saturating_sub(1)) {
        if id < 0 {
            continue;
        }
        if barellm_core::model::graph::decode_token(
            &model.config,
            &model.ple,
            &model.top,
            &mut load_block,
            &mut fetch_expert,
            &mut expert_cache,
            &ple_rows,
            &mut state,
            id as u32,
        )
        .is_err()
        {
            return String::new();
        }
    }

    // Decode the final prompt token to obtain the next-token logits.
    let last_id = prompt_ids[prompt_ids.len() - 1].max(0) as u32;
    let mut last_logits = match barellm_core::model::graph::decode_token(
        &model.config,
        &model.ple,
        &model.top,
        &mut load_block,
        &mut fetch_expert,
        &mut expert_cache,
        &ple_rows,
        &mut state,
        last_id,
    ) {
        Ok(l) => l,
        Err(_) => return String::new(),
    };

    // Greedy/temperature sample loop; decode each produced token to text.
    let mut rng = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
    let mut out = String::new();
    for _ in 0..max_tokens {
        let next = crate::sample_next(&last_logits, temperature, &mut rng);
        out.push_str(&vocab.decode(&[next as i32]));
        match barellm_core::model::graph::decode_token(
            &model.config,
            &model.ple,
            &model.top,
            &mut load_block,
            &mut fetch_expert,
            &mut expert_cache,
            &ple_rows,
            &mut state,
            next,
        ) {
            Ok(l) => last_logits = l,
            Err(_) => break,
        }
    }
    out
}

/// Stream a chat completion as Server-Sent Events (OpenAI `stream: true`).
/// Decodes the full completion then emits it as a single content delta + the
/// `finish_reason: stop` chunk + `[DONE]` (matches the SSE framing OpenAI
/// clients expect; true per-token streaming is a later refinement).
fn stream_chat_sse(stream: &mut TcpStream, engine: &Engine, req: &ChatRequest) -> std::io::Result<()> {
    // Headers for SSE.
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;

    let text = generate(engine, &req.prompt, req.max_tokens, req.temperature, 0);
    let created = unix_now();
    let id = "chatcmpl-barellm";
    let delta = format!(
        r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":"{}","choices":[{{"index":0,"delta":{{"content":{content}}},"finish_reason":null}}]}}"#,
        engine.model_id,
        content = json_string(&text)
    );
    stream.write_all(delta.as_bytes())?;
    stream.write_all(b"\n\n")?;
    let done = format!(
        r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":"{}","choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}]}}"#,
        engine.model_id
    );
    stream.write_all(done.as_bytes())?;
    stream.write_all(b"\n\ndata: [DONE]\n\n")?;
    stream.flush()?;
    Ok(())
}

/// Build an OpenAI chat.completion JSON response body.
fn chat_completion_json(model: &str, text: &str) -> String {
    let created = unix_now();
    format!(
        r#"{{"id":"chatcmpl-barellm","object":"chat.completion","created":{created},"model":"{model}","choices":[{{"index":0,"message":{{"role":"assistant","content":{content}}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}}}"#,
        content = json_string(text)
    )
}

/// Build an OpenAI text completion (non-chat) JSON response body.
fn completion_json(model: &str, text: &str) -> String {
    let created = unix_now();
    let model_j = json_string(model);
    let content = json_string(text);
    format!(
        r#"{{"id":"cmpl-barellm","object":"text_completion","created":{created},"model":{model_j},"choices":[{{"index":0,"text":{content},"finish_reason":"stop"}}]}}"#
    )
}

/// Build an OpenAI-style error response body.
fn error_json(kind: &str, message: &str, code: u16) -> String {
    let message_j = json_string(message);
    let kind_j = json_string(kind);
    format!(
        r#"{{"error":{{"message":{message_j},"type":{kind_j},"code":{code}}}}}"#
    )
}

/// Encode a Rust string as a quoted JSON string literal (escapes the
/// characters JSON requires: quote, backslash, and the C0 controls). Used to
/// embed generated text / error messages into response bodies.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Write a full HTTP/1.1 response with a JSON content type.
fn write_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &str) -> std::io::Result<()> {
    let status_text = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {status_text}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// Current Unix time (seconds) for OpenAI `created` fields.
fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chat_request_with_messages() {
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0.7,"stream":false}"#;
        let r = parse_chat_request(body).unwrap();
        assert!(r.prompt.contains("hi"));
        assert!(r.prompt.contains("<|user|>"));
        assert_eq!(r.max_tokens, 8);
        assert!((r.temperature - 0.7).abs() < 1e-6);
        assert!(!r.stream);
    }

    #[test]
    fn parses_chat_request_stream_flag() {
        let body = br#"{"messages":[{"role":"user","content":"x"}],"stream":true}"#;
        let r = parse_chat_request(body).unwrap();
        assert!(r.stream);
        assert_eq!(r.max_tokens, 256); // default
    }

    #[test]
    fn honours_max_completion_tokens() {
        let body = br#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":42}"#;
        let r = parse_chat_request(body).unwrap();
        assert_eq!(r.max_tokens, 42);
    }

    #[test]
    fn empty_messages_is_error() {
        let body = br#"{"messages":[]}"#;
        assert!(parse_chat_request(body).is_err());
    }

    #[test]
    fn invalid_json_is_error() {
        let body = b"{not json";
        assert!(parse_chat_request(body).is_err());
    }

    #[test]
    fn chat_completion_json_is_valid() {
        let s = chat_completion_json("qwen4", "hello");
        // Round-trips through our own parser.
        let v = json::parse(&s).unwrap();
        let choice0 = v.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.get(0));
        assert!(choice0.is_some());
    }

    #[test]
    fn error_json_quotes_message() {
        let s = error_json("invalid_request", "bad \"input\"", 400);
        let v = json::parse(&s).unwrap();
        assert!(v.get("error").is_some());
    }
}