//! OpenAI-compatible `/v1` HTTP server — routing + wire framing only.
//!
//! A **zero-dependency** HTTP/1.1 server built directly on `std::net`
//! (`TcpListener` + hand-rolled request/response framing), reusing the
//! project's existing `json` parser. All inference goes through the shared
//! [`crate::api::core::Engine`] (todo #57): request bodies are translated
//! into [`ApiRequest`]s, the engine runs the SAME decode loop `barellm gen`
//! runs, and responses are translated back. The server itself never touches
//! the decode loop, sampling, or stop handling.
//!
//! Endpoints (OpenAI-standard request/response shapes):
//! - `GET  /v1/models`        — list the served model.
//! - `GET  /health`           — liveness/readiness probe.
//! - `POST /v1/chat/completions` — chat (streaming via SSE or buffered).
//! - `POST /v1/completions`   — raw text completion (buffered).
//!
//! The wire surface parsed here is deliberately minimal: Task 4 pins the
//! full request/response shapes (tools, stop, seed, content part arrays,
//! 16-hex ids, MAX_BODY) and moves the handlers into `api/openai_chat.rs`.
//!
//! NOTE: This module is intentionally `#![deny(missing_docs)`-clean and has
//! no `unsafe`. It does NOT launch a full LLM run on its own — the server only
//! decodes when a client actually sends a request. Starting the server is a
//! deliberate act by the operator (the `serve` subcommand), consistent with
//! the AGENTS.md rule about not launching LLM runs unprompted.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::api::core::{ApiRequest, ApiResponse, Engine};
use crate::chat_template::{ChatMessage, Role, StreamPiece};
use crate::json;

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

    // Minimal adapter (Task 4 pins the full wire surface): tools/seed/stop
    // are not parsed yet; thinking is on by default.
    let api_req = ApiRequest {
        messages: req.messages,
        tools: None,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        seed: 0,
        stop: Vec::new(),
        enable_thinking: true,
    };

    // Decode and either stream (SSE) or buffer.
    if req.stream {
        stream_chat_sse(stream, engine, &api_req)
    } else {
        match engine.generate(&api_req) {
            Ok(resp) => write_response(
                stream,
                200,
                "application/json",
                &chat_completion_json(&engine.model_id, &resp),
            ),
            Err(e) => {
                eprintln!("barellm serve: generation failed: {e}");
                write_response(
                    stream,
                    500,
                    "application/json",
                    &error_json("server_error", &e.to_string(), 500),
                )
            }
        }
    }
}

/// `POST /v1/completions` — raw text completion (buffered). Until Task 4
/// adds `raw_prompt` to `ApiRequest`, the prompt goes through the chat
/// template as a single user turn (reasoning stays separated into its own
/// field, so `text` is unaffected).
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
    let api_req = ApiRequest {
        messages: vec![ChatMessage {
            role: Role::User,
            content: prompt,
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: None,
        max_tokens,
        temperature,
        seed: 0,
        stop: Vec::new(),
        enable_thinking: true,
    };
    match engine.generate(&api_req) {
        Ok(resp) => {
            let body = completion_json(&engine.model_id, &resp);
            write_response(stream, 200, "application/json", &body)
        }
        Err(e) => {
            eprintln!("barellm serve: completion failed: {e}");
            write_response(
                stream,
                500,
                "application/json",
                &error_json("server_error", &e.to_string(), 500),
            )
        }
    }
}

/// A parsed chat request: the message list plus the knobs we honour.
struct ChatRequest {
    messages: Vec<ChatMessage>,
    max_tokens: usize,
    temperature: f32,
    stream: bool,
}

/// Parse an OpenAI chat request body into [`ChatMessage`]s for the real
/// chat-template renderer (Task 1). Roles map to the template's four; an
/// unknown role falls back to user (old server behaviour). Content part
/// arrays and the full tools/stop/seed surface land in Task 4 — for now
/// content must be a plain string and every other field is ignored.
fn parse_chat_request(body: &[u8]) -> Result<ChatRequest, String> {
    let s = std::str::from_utf8(body).map_err(|_| "body is not valid UTF-8".to_string())?;
    let v = json::parse(s).map_err(|e| e.to_string())?;

    let mut messages = Vec::new();
    if let Some(arr) = v.get("messages").and_then(|m| m.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let role = match role {
                "system" => Role::System,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => Role::User,
            };
            messages.push(ChatMessage {
                role,
                content: content.to_string(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            });
        }
    }
    // Some clients also send a top-level `prompt` for completions-style chat.
    if messages.is_empty() {
        let prompt = v.get("prompt").and_then(|p| p.as_str()).unwrap_or("");
        if !prompt.trim().is_empty() {
            messages.push(ChatMessage {
                role: Role::User,
                content: prompt.to_string(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            });
        }
    }
    if messages.is_empty() {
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

    Ok(ChatRequest {
        messages,
        max_tokens,
        temperature,
        stream,
    })
}

/// One SSE chunk line (without the trailing blank line) for a chat
/// completion stream. `delta` is a raw JSON object body; `finish` is the
/// `finish_reason` string for the closing chunk (`None` -> JSON null).
fn sse_chunk(id: &str, created: i64, model: &str, delta: &str, finish: Option<&str>) -> String {
    let finish_json = match finish {
        Some(f) => json_string(f),
        None => "null".to_string(),
    };
    format!(
        r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":"{model}","choices":[{{"index":0,"delta":{delta},"finish_reason":{finish_json}}}]}}"#
    )
}

/// Stream a chat completion as Server-Sent Events (OpenAI `stream: true`).
/// Every [`StreamPiece`] from the shared engine scanner becomes one SSE
/// chunk: a role chunk first, then reasoning/content/tool-call deltas in
/// generation order, then the finish chunk + `[DONE]`. Task 4 pins the
/// exact chunk byte shape (16-hex ids, argument delta splitting); this is
/// the interim delegation through `Engine::generate_stream`.
fn stream_chat_sse(stream: &mut TcpStream, engine: &Engine, req: &ApiRequest) -> std::io::Result<()> {
    // Headers for SSE.
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;

    let id = "chatcmpl-barellm";
    let created = unix_now();

    // Role chunk (OpenAI convention: the first delta carries the role).
    let role_chunk = sse_chunk(id, created, &engine.model_id, r#"{"role":"assistant"}"#, None);
    stream.write_all(role_chunk.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()?;

    // Current tool-call index: Name/Args pieces don't carry it, Begin does
    // (the scanner emits Begin/Name/Args/End as four pieces at block close).
    let mut current_tool: Option<usize> = None;
    let mut finish: Option<String> = None;

    let mut on_event = |piece: StreamPiece| {
        let delta = match piece {
            StreamPiece::ReasoningDelta(s) => {
                format!(r#"{{"reasoning_content":{}}}"#, json_string(&s))
            }
            StreamPiece::ContentDelta(s) => format!(r#"{{"content":{}}}"#, json_string(&s)),
            StreamPiece::ToolCallBegin(i) => {
                current_tool = Some(i);
                format!(
                    r#"{{"tool_calls":[{{"index":{i},"id":"call_{i}","type":"function","function":{{"name":"","arguments":""}}}}]}}"#
                )
            }
            StreamPiece::ToolCallName(n) => {
                let i = current_tool.unwrap_or(0);
                format!(
                    r#"{{"tool_calls":[{{"index":{i},"function":{{"name":{}}}}}]}}"#,
                    json_string(&n)
                )
            }
            StreamPiece::ToolCallArgs(a) => {
                let i = current_tool.unwrap_or(0);
                format!(
                    r#"{{"tool_calls":[{{"index":{i},"function":{{"arguments":{}}}}}]}}"#,
                    json_string(&a)
                )
            }
            // End carries no wire delta (the assembled args already went
            // out as one piece at block close).
            StreamPiece::ToolCallEnd(_) => return,
        };
        let chunk = sse_chunk(id, created, &engine.model_id, &delta, None);
        // A client that went away mid-stream cannot be served; the finish
        // chunk below simply fails silently too.
        let _ = stream
            .write_all(chunk.as_bytes())
            .and_then(|_| stream.write_all(b"\n\n"))
            .and_then(|_| stream.flush());
    };

    match engine.generate_stream(req, &mut on_event) {
        Ok(resp) => finish = Some(resp.finish_reason.as_str().to_string()),
        Err(e) => {
            // Headers are already out — the best we can do is log and close
            // the stream with a null finish_reason.
            eprintln!("barellm serve: stream generation failed: {e}");
        }
    }

    // Finish chunk + [DONE].
    let fin = sse_chunk(id, created, &engine.model_id, "{}", finish.as_deref());
    let _ = stream.write_all(fin.as_bytes());
    let _ = stream.write_all(b"\n\ndata: [DONE]\n\n");
    let _ = stream.flush();
    Ok(())
}

/// Build an OpenAI chat.completion JSON response body from an
/// [`ApiResponse`]. Interim delegation shape — Task 4 pins the full wire
/// surface (16-hex ids; `content` is null when tool calls are present and
/// the text is empty; reasoning omitted when empty).
fn chat_completion_json(model: &str, resp: &ApiResponse) -> String {
    let created = unix_now();
    let content_json = if resp.tool_calls.is_empty() || !resp.text.is_empty() {
        json_string(&resp.text)
    } else {
        "null".to_string()
    };
    let mut message = format!(r#""role":"assistant","content":{content_json}"#);
    if !resp.reasoning.is_empty() {
        message.push_str(&format!(
            r#","reasoning_content":{}"#,
            json_string(&resp.reasoning)
        ));
    }
    if !resp.tool_calls.is_empty() {
        let calls: Vec<String> = resp
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                format!(
                    r#"{{"id":"call_{i}","type":"function","function":{{"name":{},"arguments":{}}}}}"#,
                    json_string(&c.name),
                    json_string(&c.arguments)
                )
            })
            .collect();
        message.push_str(&format!(r#","tool_calls":[{}]"#, calls.join(",")));
    }
    format!(
        r#"{{"id":"chatcmpl-barellm","object":"chat.completion","created":{created},"model":"{model}","choices":[{{"index":0,"message":{{{message}}},"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
        resp.finish_reason.as_str(),
        resp.prompt_tokens,
        resp.completion_tokens,
        resp.prompt_tokens + resp.completion_tokens
    )
}

/// Build an OpenAI text completion (non-chat) JSON response body.
fn completion_json(model: &str, resp: &ApiResponse) -> String {
    let created = unix_now();
    let model_j = json_string(model);
    let content = json_string(&resp.text);
    format!(
        r#"{{"id":"cmpl-barellm","object":"text_completion","created":{created},"model":{model_j},"choices":[{{"index":0,"text":{content},"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
        resp.finish_reason.as_str(),
        resp.prompt_tokens,
        resp.completion_tokens,
        resp.prompt_tokens + resp.completion_tokens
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
        500 => "Internal Server Error",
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
    use crate::api::core::FinishReason;

    #[test]
    fn parses_chat_request_with_messages() {
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0.7,"stream":false}"#;
        let r = parse_chat_request(body).unwrap();
        assert_eq!(r.messages.len(), 1);
        assert_eq!(r.messages[0].role, Role::User);
        assert_eq!(r.messages[0].content, "hi");
        assert_eq!(r.max_tokens, 8);
        assert!((r.temperature - 0.7).abs() < 1e-6);
        assert!(!r.stream);
    }

    #[test]
    fn parses_chat_request_roles() {
        let body = br#"{"messages":[{"role":"system","content":"s"},{"role":"assistant","content":"a"},{"role":"tool","content":"t"},{"role":"weird","content":"w"}]}"#;
        let r = parse_chat_request(body).unwrap();
        assert_eq!(r.messages[0].role, Role::System);
        assert_eq!(r.messages[1].role, Role::Assistant);
        assert_eq!(r.messages[2].role, Role::Tool);
        // Unknown roles fall back to user (old server behaviour).
        assert_eq!(r.messages[3].role, Role::User);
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
        let resp = ApiResponse {
            prompt_tokens: 3,
            completion_tokens: 2,
            reasoning: String::new(),
            text: "hello".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        };
        let s = chat_completion_json("qwen4", &resp);
        // Round-trips through our own parser.
        let v = json::parse(&s).unwrap();
        let choice0 = v.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.get(0));
        assert!(choice0.is_some());
    }

    #[test]
    fn chat_completion_json_tool_calls_and_reasoning() {
        use crate::chat_template::ParsedToolCall;
        let resp = ApiResponse {
            prompt_tokens: 1,
            completion_tokens: 4,
            reasoning: "hmm".to_string(),
            text: String::new(),
            tool_calls: vec![ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: "{\"city\": \"Paris\"}".to_string(),
            }],
            finish_reason: FinishReason::ToolCalls,
        };
        let s = chat_completion_json("qwen4", &resp);
        let v = json::parse(&s).unwrap();
        let msg = v
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.get(0))
            .and_then(|c| c.get("message"));
        assert!(msg.is_some());
        // content is null when tool calls are present and text is empty.
        assert_eq!(msg.and_then(|m| m.get("content")).and_then(|c| c.as_str()), None);
        assert!(msg.and_then(|m| m.get("reasoning_content")).is_some());
        assert!(msg.and_then(|m| m.get("tool_calls")).is_some());
    }

    #[test]
    fn error_json_quotes_message() {
        let s = error_json("invalid_request", "bad \"input\"", 400);
        let v = json::parse(&s).unwrap();
        assert!(v.get("error").is_some());
    }
}