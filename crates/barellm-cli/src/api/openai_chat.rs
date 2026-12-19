//! OpenAI `/v1/chat/completions` + `/v1/completions` wire surface
//! (BareLLM v1.0, todo #58).
//!
//! Request parsing, response serialization, and SSE framing for the two
//! OpenAI-compatible endpoints. Inference itself lives in
//! [`crate::api::core::Engine`] — this module translates wire JSON into
//! [`ApiRequest`]s and [`ApiResponse`]/[`StreamPiece`]s back into wire JSON.
//!
//! Request surface (pinned, task-4 brief):
//! - `messages`: roles system/user/assistant/tool; `content` = string OR an
//!   array of `{type:"text",text}` parts; ANY other part type
//!   (`image_url`, `input_audio`, `file`, ...) -> 400 with the pinned
//!   "vision/audio input not supported in 1.0" message.
//! - `tools`: `[{type:"function",function:{name,description,parameters}}]`.
//! - `tool_choice`: `"auto"` (default) keeps tools; `"none"` strips them;
//!   anything else -> 400.
//! - `stop`: string or array of at most 4 (OpenAI's limit).
//! - `seed`, `temperature`, `max_tokens` OR `max_completion_tokens`
//!   (default 256), `stream`, `enable_thinking` (default true), `n`
//!   (>1 -> 400).
//! - ALL OTHER top-level fields are ignored silently (top_p, logprobs,
//!   response_format, penalties, ...); unknown message fields are ignored.
//!
//! `/v1/completions` keeps the raw-prompt path: the prompt is tokenized
//! directly, WITHOUT the chat template (`ApiRequest::raw_prompt`).
//!
//! Task 5 reuses `write_error` / `write_json` / `error_body` /
//! `json_string` / `unix_now` / `new_id` from here for the Responses +
//! Anthropic surfaces.

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::api::core::{ApiError, ApiRequest, ApiResponse, Engine};
use crate::chat_template::{ChatMessage, Role, StreamPiece, ToolCallMsg, ToolSpec};
use crate::json;

/// Hard cap on request bodies. Checked BEFORE allocation in server.rs's
/// body read: `Content-Length > MAX_BODY` -> 413 JSON error, connection
/// closed (pin: reject before allocating).
pub const MAX_BODY: usize = 8 * 1024 * 1024;

/// OpenAI's stop-sequence limit.
const MAX_STOP: usize = 4;

/// The pinned error message for any non-text content part.
pub const VISION_AUDIO_MSG: &str = "vision/audio input not supported in 1.0";

// ---------------------------------------------------------------------------
// Shared wire helpers (Task 5's Responses/Anthropic modules reuse these)
// ---------------------------------------------------------------------------

/// Current Unix time (seconds) for OpenAI `created` fields.
pub(crate) fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Encode a Rust string as a quoted JSON string literal (escapes quote,
/// backslash, and the C0 controls). Non-ASCII passes through raw
/// (json.dumps `ensure_ascii=False` parity).
pub(crate) fn json_string(s: &str) -> String {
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

/// 16-hex entropy for wire ids: time nanos ^ pid ^ an atomic counter,
/// mixed through the splitmix64 finalizer (the repo's deterministic-hash
/// pattern). Composed into ids by [`new_id`] (OpenAI surfaces) and by
/// the Anthropic surface (`msg_`/`toolu_` underscore prefixes).
pub(crate) fn id_hex() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = nanos ^ ((std::process::id() as u64) << 32) ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    format!("{z:016x}")
}

/// Response id: `<prefix>-<16 hex>` (OpenAI surfaces: chatcmpl/cmpl/
/// resp/msg/fc). Anthropic's underscore prefixes compose [`id_hex`]
/// directly.
pub(crate) fn new_id(prefix: &str) -> String {
    format!("{prefix}-{}", id_hex())
}

/// OpenAI-style error body (pinned shape, no `code` key):
/// `{"error":{"message":M,"type":"invalid_request_error"}}`.
pub fn error_body(message: &str) -> String {
    format!(
        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
        json_string(message)
    )
}

/// Server-side error body (same shape, `server_error` type).
pub(crate) fn server_error_body(message: &str) -> String {
    format!(
        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
        json_string(message)
    )
}

/// Map an engine error to its HTTP status + wire body: client-side
/// [`ApiError::Config`] (prompt past the context window, template
/// failure, empty tokenization) -> 400 `invalid_request_error`;
/// server-side [`ApiError::Decode`] -> 500 `server_error`.
fn api_error_response(err: &ApiError) -> (u16, String) {
    match err {
        ApiError::Config(msg) => (400, error_body(msg)),
        ApiError::Decode(msg) => (500, server_error_body(msg)),
    }
}

/// One SSE error event: the server_error JSON body as a `data:` line
/// (emitted when generation fails mid-stream, after the 200 headers are
/// already out, so clients see a terminal error instead of a silent
/// null-finish stream).
fn sse_error_event(message: &str) -> String {
    format!("data: {}", server_error_body(message))
}

/// Write a full HTTP/1.1 error response (JSON body, connection close).
pub fn write_error(stream: &mut TcpStream, status: u16, json_body: &str) -> std::io::Result<()> {
    write_typed(stream, status, "application/json", json_body)
}

// ---------------------------------------------------------------------------
// Request parsing (Step 1: interface + tests; implementation Step 2)
// ---------------------------------------------------------------------------

/// A parsed chat request: the core request plus the `stream` flag.
struct ParsedChat {
    api: ApiRequest,
    stream: bool,
}

/// Parse an OpenAI chat/completions request body against the pinned
/// surface (module docs). `Err(message)` -> 400 with [`error_body`].
fn parse_chat_request(body: &[u8]) -> Result<ParsedChat, String> {
    let s =
        std::str::from_utf8(body).map_err(|_| "request body is not valid UTF-8".to_string())?;
    let v = json::parse(s).map_err(|e| format!("request body is not valid JSON: {e}"))?;

    // -- messages (required, non-empty array) --------------------------------
    let arr = v
        .get("messages")
        .and_then(|m| m.as_arr())
        .ok_or("messages must be a non-empty array of {role, content}")?;
    if arr.is_empty() {
        return Err("messages must be a non-empty array of {role, content}".to_string());
    }
    let mut messages = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        messages.push(parse_message(i, m)?);
    }

    // -- tools + tool_choice ("auto" default keeps; "none" strips) -----------
    let tools_parsed = match v.get("tools") {
        None => None,
        Some(t) => Some(parse_tools(t)?),
    };
    let tools = match v.get("tool_choice") {
        None => tools_parsed,
        Some(json::Json::Str(choice)) => match choice.as_str() {
            "auto" => tools_parsed,
            "none" => None,
            other => {
                return Err(format!(
                    "tool_choice must be \"auto\" or \"none\" (got \"{other}\")"
                ))
            }
        },
        Some(_) => {
            return Err("tool_choice must be \"auto\" or \"none\"".to_string())
        }
    };

    // -- stop (string or array, at most MAX_STOP entries) ---------------------
    let stop = match v.get("stop") {
        None => Vec::new(),
        Some(json::Json::Str(s)) => vec![s.to_string()],
        Some(json::Json::Arr(items)) => {
            if items.len() > MAX_STOP {
                return Err(format!(
                    "stop array must contain at most {MAX_STOP} entries (OpenAI limit)"
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (i, it) in items.iter().enumerate() {
                match it {
                    json::Json::Str(s) => out.push(s.clone()),
                    _ => return Err(format!("stop[{i}] must be a string")),
                }
            }
            out
        }
        Some(_) => return Err("stop must be a string or an array of strings".to_string()),
    };

    // -- n (1.0 only; >1 and <1 are both rejected) ----------------------------
    if let Some(json::Json::Num(x)) = v.get("n") {
        if *x != 1.0 {
            return Err(format!("n must be 1 (got {x})"));
        }
    } else if v.get("n").is_some() {
        return Err("n must be a number".to_string());
    }

    // -- seed (non-negative integer) ------------------------------------------
    let seed = match v.get("seed") {
        None => 0,
        Some(json::Json::Num(x)) => {
            if *x < 0.0 || x.fract() != 0.0 {
                return Err(format!("seed must be a non-negative integer (got {x})"));
            }
            *x as u64
        }
        Some(_) => return Err("seed must be a non-negative integer".to_string()),
    };

    // -- temperature (default 0.0 = greedy: repo determinism) ------------------
    let temperature = match v.get("temperature") {
        None => 0.0,
        Some(json::Json::Num(x)) => *x as f32,
        Some(_) => return Err("temperature must be a number".to_string()),
    };

    // -- max_tokens / max_completion_tokens (the latter wins; default 256) ----
    let max_tokens =
        match v
            .get("max_completion_tokens")
            .or_else(|| v.get("max_tokens"))
        {
            None => 256,
            Some(json::Json::Num(x)) => {
                if *x < 1.0 || x.fract() != 0.0 {
                    return Err(format!("max_tokens must be a positive integer (got {x})"));
                }
                *x as usize
            }
            Some(_) => return Err("max_tokens must be a positive integer".to_string()),
        };

    // -- stream / enable_thinking (booleans) -----------------------------------
    let stream = match v.get("stream") {
        None => false,
        Some(json::Json::Bool(b)) => *b,
        Some(_) => return Err("stream must be a boolean".to_string()),
    };
    let enable_thinking = match v.get("enable_thinking") {
        None => true,
        Some(json::Json::Bool(b)) => *b,
        Some(_) => return Err("enable_thinking must be a boolean".to_string()),
    };

    Ok(ParsedChat {
        api: ApiRequest {
            messages,
            tools,
            max_tokens,
            temperature,
            seed,
            stop,
            enable_thinking,
            raw_prompt: false, // chat path: template rendering (pin)
        },
        stream,
    })
}

/// One message: role + content (string or text-parts array) + the
/// assistant/tool extras. Unknown fields are ignored (pin).
fn parse_message(i: usize, m: &json::Json) -> Result<ChatMessage, String> {
    let role = m
        .get("role")
        .and_then(|r| r.as_str())
        .ok_or_else(|| {
            format!("message {i}: role must be one of system/user/assistant/tool")
        })?;
    let role = match role {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => {
            return Err(format!(
                "message {i}: role must be one of system/user/assistant/tool (got \"{other}\")"
            ))
        }
    };

    // content: string OR array of {type:"text",text} parts; null/missing ->
    // "" (assistant tool_calls history sends null content). ANY other part
    // type -> the pinned vision/audio error.
    let content = match m.get("content") {
        None | Some(json::Json::Null) => String::new(),
        Some(json::Json::Str(s)) => s.clone(),
        Some(json::Json::Arr(parts)) => {
            let mut out = String::new();
            for (j, part) in parts.iter().enumerate() {
                let ptype = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if ptype != "text" {
                    return Err(VISION_AUDIO_MSG.to_string());
                }
                let text = part.get("text").and_then(|t| t.as_str()).ok_or_else(|| {
                    format!("message {i}: content part {j} must have a text field")
                })?;
                out.push_str(text);
            }
            out
        }
        Some(_) => {
            return Err(format!(
                "message {i}: content must be a string or an array of text parts"
            ))
        }
    };

    // assistant tool_calls history (flat {id?, function:{name, arguments}}).
    let tool_calls = match m.get("tool_calls") {
        None => Vec::new(),
        Some(json::Json::Arr(calls)) => {
            let mut out = Vec::with_capacity(calls.len());
            for (j, c) in calls.iter().enumerate() {
                let name = c
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .ok_or_else(|| {
                        format!(
                            "message {i}: tool_calls[{j}] must be {{function:{{name, arguments}}}}"
                        )
                    })?
                    .to_string();
                let arguments = c
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                    .unwrap_or("")
                    .to_string();
                let id = c.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                out.push(ToolCallMsg { id, name, arguments });
            }
            out
        }
        Some(_) => return Err(format!("message {i}: tool_calls must be an array")),
    };

    let tool_call_id = m
        .get("tool_call_id")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());

    Ok(ChatMessage {
        role,
        content,
        tool_calls,
        tool_call_id,
        reasoning_content: None,
    })
}

/// tools: `[{type:"function",function:{name,description?,parameters?}}]`.
/// `description` defaults to "" and `parameters` to "{}"; the wire
/// `parameters` object is re-serialized to JSON text ([`json_text`]).
fn parse_tools(t: &json::Json) -> Result<Vec<ToolSpec>, String> {
    let arr = t
        .as_arr()
        .ok_or("tools must be an array of {type:function, function:{...}}")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ttype = item.get("type").and_then(|x| x.as_str()).unwrap_or("");
        if ttype != "function" {
            return Err(format!("tools[{i}]: type must be \"function\""));
        }
        let f = item
            .get("function")
            .ok_or_else(|| format!("tools[{i}]: missing function object"))?;
        let name = f
            .get("name")
            .and_then(|n| n.as_str())
            .ok_or_else(|| format!("tools[{i}]: function must have a name"))?
            .to_string();
        let description = f
            .get("description")
            .and_then(|d| d.as_str())
            .unwrap_or("")
            .to_string();
        let parameters = match f.get("parameters") {
            None => "{}".to_string(),
            Some(p) => json_text(p),
        };
        out.push(ToolSpec {
            name,
            description,
            parameters,
        });
    }
    Ok(out)
}

/// Serialize a wire JSON value to JSON text (json.dumps-style separators
/// ", "/": "). The renderer re-parses + re-serializes with tojson parity
/// anyway; integral floats emit as integers so the renderer's `json_parse`
/// keeps Int-ness (`5`, not `5.0`) in the prompt. Reused by the Anthropic
/// surface (tool_use `input` objects <-> assistant tool-call arguments).
pub(crate) fn json_text(v: &json::Json) -> String {
    match v {
        json::Json::Null => "null".to_string(),
        json::Json::Bool(b) => b.to_string(),
        json::Json::Num(x) => {
            if x.fract() == 0.0 && x.is_finite() && x.abs() <= 9.007199254740992e15 {
                format!("{}", *x as i64)
            } else {
                format!("{}", x)
            }
        }
        json::Json::Str(s) => json_string(s),
        json::Json::Arr(items) => {
            let parts: Vec<String> = items.iter().map(json_text).collect();
            format!("[{}]", parts.join(", "))
        }
        json::Json::Obj(pairs) => {
            let parts: Vec<String> = pairs
                .iter()
                .map(|(k, val)| format!("{}: {}", json_string(k), json_text(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP response writing (server.rs routes + Task 5 modules reuse these)
// ---------------------------------------------------------------------------

/// HTTP status text for the statuses this server emits.
fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

/// Write a full HTTP/1.1 response: status line + content type + body.
fn write_typed(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status_text(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Write a full HTTP/1.1 JSON response (any status).
pub(crate) fn write_json(
    stream: &mut TcpStream,
    status: u16,
    json_body: &str,
) -> std::io::Result<()> {
    write_typed(stream, status, "application/json", json_body)
}

// ---------------------------------------------------------------------------
// Response serialization (pure: id/created injected for byte-level tests)
// ---------------------------------------------------------------------------

/// Buffered chat.completion JSON body (pinned key order). `content` is
/// null when tool calls are present and the text is empty;
/// `reasoning_content` is omitted when empty; tool ids are synthesized
/// `call_0`, `call_1`, ... per response.
fn chat_completion_json(id: &str, created: i64, model: &str, resp: &ApiResponse) -> String {
    let model_j = json_string(model);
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
        r#"{{"id":"{id}","object":"chat.completion","created":{created},"model":{model_j},"choices":[{{"index":0,"message":{{{message}}},"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
        resp.finish_reason.as_str(),
        resp.prompt_tokens,
        resp.completion_tokens,
        resp.prompt_tokens + resp.completion_tokens
    )
}

/// Buffered text_completion JSON body (`/v1/completions`; existing
/// behavior: text only — reasoning/tool parsing is chat-surface only).
fn completion_json(id: &str, created: i64, model: &str, resp: &ApiResponse) -> String {
    let model_j = json_string(model);
    let content = json_string(&resp.text);
    format!(
        r#"{{"id":"{id}","object":"text_completion","created":{created},"model":{model_j},"choices":[{{"index":0,"text":{content},"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
        resp.finish_reason.as_str(),
        resp.prompt_tokens,
        resp.completion_tokens,
        resp.prompt_tokens + resp.completion_tokens
    )
}

/// One SSE chunk: the full `data: {...}` line (no trailing newline).
/// `finish` is the `finish_reason` string for the closing chunk
/// (`None` -> JSON null).
fn sse_chunk(
    id: &str,
    created: i64,
    model: &str,
    delta: &str,
    finish: Option<&str>,
) -> String {
    let model_j = json_string(model);
    let finish_json = match finish {
        Some(f) => json_string(f),
        None => "null".to_string(),
    };
    format!(r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":{model_j},"choices":[{{"index":0,"delta":{delta},"finish_reason":{finish_json}}}]}}"#)
}

/// Map one [`StreamPiece`] to its wire delta JSON object body. `None` =
/// no chunk for this piece: Begin/End carry index bookkeeping only
/// (Task 4 pin: the FIRST tool-call delta — emitted at Name — carries
/// index+id+type+name; arguments go out as ONE delta at block close per
/// the Task 1 scanner contract). `current_tool` carries the index of
/// the tool call being streamed.
fn sse_delta(piece: &StreamPiece, current_tool: &mut Option<usize>) -> Option<String> {
    match piece {
        StreamPiece::ReasoningDelta(s) => Some(format!(r#"{{"reasoning_content":{}}}"#, json_string(s))),
        StreamPiece::ContentDelta(s) => Some(format!(r#"{{"content":{}}}"#, json_string(s))),
        StreamPiece::ToolCallBegin(i) => {
            // Index bookkeeping only — the wire delta goes out at Name.
            *current_tool = Some(*i);
            None
        }
        StreamPiece::ToolCallName(n) => {
            let i = current_tool.unwrap_or(0);
            Some(format!(r#"{{"tool_calls":[{{"index":{i},"id":"call_{i}","type":"function","function":{{"name":{}}}}}]}}"#, json_string(n)))
        }
        StreamPiece::ToolCallArgs(a) => {
            let i = current_tool.unwrap_or(0);
            Some(format!(r#"{{"tool_calls":[{{"index":{i},"function":{{"arguments":{}}}}}]}}"#, json_string(a)))
        }
        // End carries no wire delta (the assembled args already went out
        // as one piece at block close).
        StreamPiece::ToolCallEnd(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Handlers (routed from server.rs)
// ---------------------------------------------------------------------------

/// `POST /v1/chat/completions` — parse, then buffered or SSE response.
pub fn handle_chat_completions(
    stream: &mut TcpStream,
    engine: &Arc<Engine>,
    body: &[u8],
) -> std::io::Result<()> {
    let parsed = match parse_chat_request(body) {
        Ok(p) => p,
        Err(e) => return write_error(stream, 400, &error_body(&e)),
    };
    if parsed.stream {
        stream_chat_sse(stream, engine, &parsed.api)
    } else {
        match engine.generate(&parsed.api) {
            Ok(resp) => {
                let json = chat_completion_json(
                    &new_id("chatcmpl"),
                    unix_now(),
                    &engine.model_id,
                    &resp,
                );
                write_json(stream, 200, &json)
            }
            Err(e) => {
                crate::status_log::status(&format!("barellm serve: generation failed: {e}"));
                let (status, body) = api_error_response(&e);
                write_error(stream, status, &body)
            }
        }
    }
}

/// `POST /v1/completions` — raw prompt (NO template), buffered response.
pub fn handle_completions(
    stream: &mut TcpStream,
    engine: &Arc<Engine>,
    body: &[u8],
) -> std::io::Result<()> {
    let raw = std::str::from_utf8(body).unwrap_or("");
    let v = match json::parse(raw) {
        Ok(v) => v,
        Err(e) => return write_error(stream, 400, &error_body(&e.to_string())),
    };
    // Existing behavior (pin): prompt + max_tokens (default 64) +
    // temperature honoured; every other field ignored. The prompt skips
    // the chat template via ApiRequest::raw_prompt (Task 4 pin).
    let prompt = v
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();
    let max_tokens = v
        .get("max_tokens")
        .and_then(|m| m.as_i64())
        .unwrap_or(64) as usize;
    let temperature = v
        .get("temperature")
        .and_then(|t| t.as_f64())
        .unwrap_or(0.0) as f32;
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
        raw_prompt: true, // completions = raw prompt path (pin)
    };
    match engine.generate(&api_req) {
        Ok(resp) => {
            let json = completion_json(&new_id("cmpl"), unix_now(), &engine.model_id, &resp);
            write_json(stream, 200, &json)
        }
        Err(e) => {
            crate::status_log::status(&format!("barellm serve: completion failed: {e}"));
            let (status, body) = api_error_response(&e);
            write_error(stream, status, &body)
        }
    }
}

/// Stream a chat completion as Server-Sent Events (OpenAI `stream: true`).
/// Every [`StreamPiece`] from the shared engine scanner becomes one SSE
/// chunk: a role chunk first, then reasoning/content/tool-call deltas in
/// generation order, then the finish chunk + `[DONE]`.
fn stream_chat_sse(
    stream: &mut TcpStream,
    engine: &Engine,
    req: &ApiRequest,
) -> std::io::Result<()> {
    // Validate + tokenize ONCE BEFORE any 200 headers go out: a request
    // that cannot be rendered / tokenized / fits the context window gets
    // a real HTTP error response (400) instead of a broken SSE stream —
    // and the prompt is templated/tokenized exactly once (the ids feed
    // generate_stream_prepared below; no second prepare inside the
    // stream).
    let prompt_ids = match engine.prepare(req) {
        Ok(ids) => ids,
        Err(e) => {
            let (status, body) = api_error_response(&e);
            return write_error(stream, status, &body);
        }
    };

    // Headers for SSE.
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;

    let id = new_id("chatcmpl");
    let created = unix_now();

    // Role chunk (OpenAI convention: the first delta carries the role).
    let role_chunk = sse_chunk(&id, created, &engine.model_id, r#"{"role":"assistant"}"#, None);
    stream.write_all(role_chunk.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()?;

    // Current tool-call index: Name/Args pieces don't carry it, Begin does
    // (the scanner emits Begin/Name/Args/End as four pieces at block
    // close, so the index is always known before the first delta).
    let mut current_tool: Option<usize> = None;

    let mut on_event = |piece: StreamPiece| {
        if let Some(delta) = sse_delta(&piece, &mut current_tool) {
            let chunk = sse_chunk(&id, created, &engine.model_id, &delta, None);
            // A client that went away mid-stream cannot be served; the
            // finish chunk below simply fails silently too.
            let _ = stream
                .write_all(chunk.as_bytes())
                .and_then(|_| stream.write_all(b"\n\n"))
                .and_then(|_| stream.flush());
        }
    };

    match engine.generate_stream_prepared(&prompt_ids, req, &mut on_event) {
        Ok(resp) => {
            // Finish chunk carries the real finish_reason, then [DONE].
            let fin = sse_chunk(
                &id,
                created,
                &engine.model_id,
                "{}",
                Some(resp.finish_reason.as_str()),
            );
            let _ = stream.write_all(fin.as_bytes());
            let _ = stream.write_all(b"\n\ndata: [DONE]\n\n");
            let _ = stream.flush();
        }
        Err(e) => {
            // Headers are already out — log and emit ONE SSE error
            // event, then end the stream cleanly with [DONE]. NO closing
            // chat.completion.chunk with finish_reason "error": OpenAI's
            // spec only allows stop / length / tool_calls /
            // content_filter / function_call — never "error".
            crate::status_log::status(&format!("barellm serve: stream generation failed: {e}"));
            let err_ev = sse_error_event(&e.to_string());
            let _ = stream
                .write_all(err_ev.as_bytes())
                .and_then(|_| stream.write_all(b"\n\ndata: [DONE]\n\n"))
                .and_then(|_| stream.flush());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests — Step 1: the full request-parsing matrix (RED until Step 2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::core::FinishReason;
    use crate::chat_template::{ParsedToolCall, Role};

    /// Shorthand: parse a body, expect success, return the ParsedChat.
    fn ok(body: &str) -> ParsedChat {
        parse_chat_request(body.as_bytes()).unwrap_or_else(|e| {
            panic!("expected parse success, got Err({e}) for {body}")
        })
    }

    /// Shorthand: parse a body, expect the exact error message.
    fn err(body: &str) -> String {
        match parse_chat_request(body.as_bytes()) {
            Ok(_) => panic!("expected parse failure for {body}"),
            Err(e) => e,
        }
    }

    #[test]
    fn parse_minimal_valid() {
        let r = ok(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].role, Role::User);
        assert_eq!(r.api.messages[0].content, "hi");
        assert_eq!(r.api.max_tokens, 256); // default
        assert_eq!(r.api.temperature, 0.0); // default: greedy (repo determinism)
        assert_eq!(r.api.seed, 0);
        assert!(r.api.stop.is_empty());
        assert!(r.api.tools.is_none());
        assert!(r.api.enable_thinking); // default
        assert!(!r.api.raw_prompt); // chat path renders through the template
        assert!(!r.stream);
    }

    #[test]
    fn parse_system_user_roles() {
        let r = ok(
            r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}]}"#,
        );
        assert_eq!(r.api.messages[0].role, Role::System);
        assert_eq!(r.api.messages[1].role, Role::User);
    }

    #[test]
    fn parse_assistant_tool_calls_history() {
        let r = ok(
            r#"{"messages":[{"role":"assistant","content":null,"tool_calls":[
                {"id":"call_abc","type":"function",
                 "function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}]}]}"#,
        );
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Assistant);
        assert_eq!(m.content, ""); // null content -> empty string
        assert_eq!(m.tool_calls.len(), 1);
        assert_eq!(m.tool_calls[0].id, "call_abc");
        assert_eq!(m.tool_calls[0].name, "get_weather");
        assert_eq!(m.tool_calls[0].arguments, "{\"city\": \"Paris\"}");
    }

    #[test]
    fn parse_tool_message_with_call_id() {
        let r = ok(
            r#"{"messages":[{"role":"tool","content":"sunny","tool_call_id":"call_abc"}]}"#,
        );
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Tool);
        assert_eq!(m.content, "sunny");
        assert_eq!(m.tool_call_id.as_deref(), Some("call_abc"));
    }

    #[test]
    fn parse_tool_message_without_call_id_is_allowed() {
        // Task 1: a missing tool_call_id never falls back — the unresolved
        // run keeps input order at render time. Not a parse error.
        let r = ok(r#"{"messages":[{"role":"tool","content":"sunny"}]}"#);
        assert_eq!(r.api.messages[0].tool_call_id, None);
    }

    #[test]
    fn parse_content_text_parts_concatenate() {
        let r = ok(
            r#"{"messages":[{"role":"user","content":[
                {"type":"text","text":"hello "},{"type":"text","text":"world"}]}]}"#,
        );
        assert_eq!(r.api.messages[0].content, "hello world");
    }

    #[test]
    fn parse_content_image_part_is_pinned_error() {
        let e = err(
            r#"{"messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}"#,
        );
        assert_eq!(e, VISION_AUDIO_MSG);
        // Audio too (any non-text part type).
        let e = err(
            r#"{"messages":[{"role":"user","content":[
                {"type":"input_audio","input_audio":{"data":"AA"}}]}]}"#,
        );
        assert_eq!(e, VISION_AUDIO_MSG);
    }

    #[test]
    fn parse_tools_array() {
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{
                    "name":"get_weather",
                    "description":"Weather now",
                    "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#,
        );
        let tools = r.api.tools.expect("tools present");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].description, "Weather now");
        // parameters: the wire object is re-serialized to JSON text; the
        // renderer normalizes it (tojson parity), so only validity + shape
        // are pinned here.
        let v = crate::json::parse(&tools[0].parameters).expect("parameters JSON text");
        assert_eq!(v.get("type").and_then(|t| t.as_str()), Some("object"));
        assert!(v.get("properties").is_some());
    }

    #[test]
    fn parse_tools_defaults() {
        // description/parameters missing -> "" / "{}".
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{"name":"f"}}]}"#,
        );
        let tools = r.api.tools.expect("tools present");
        assert_eq!(tools[0].description, "");
        assert_eq!(tools[0].parameters, "{}");
    }

    #[test]
    fn parse_tool_choice_auto_keeps_tools() {
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"auto",
                "tools":[{"type":"function","function":{"name":"f"}}]}"#,
        );
        assert!(r.api.tools.is_some());
    }

    #[test]
    fn parse_tool_choice_none_strips_tools() {
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"none",
                "tools":[{"type":"function","function":{"name":"f"}}]}"#,
        );
        assert!(r.api.tools.is_none());
    }

    #[test]
    fn parse_tool_choice_invalid_is_error() {
        let e = err(
            r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
        );
        assert!(e.contains("tool_choice"), "got: {e}");
    }

    #[test]
    fn parse_stop_string_and_array() {
        let r = ok(r#"{"messages":[{"role":"user","content":"hi"}],"stop":"END"}"#);
        assert_eq!(r.api.stop, vec!["END".to_string()]);
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],"stop":["A","B"]}"#,
        );
        assert_eq!(r.api.stop, vec!["A".to_string(), "B".to_string()]);
    }

    #[test]
    fn parse_stop_too_many_is_error() {
        // OpenAI's limit: at most 4.
        let e = err(
            r#"{"messages":[{"role":"user","content":"hi"}],"stop":["1","2","3","4","5"]}"#,
        );
        assert!(e.contains("stop"), "got: {e}");
        // Exactly 4 is fine.
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],"stop":["1","2","3","4"]}"#,
        );
        assert_eq!(r.api.stop.len(), 4);
    }

    #[test]
    fn parse_n_gt1_is_error() {
        let e = err(r#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#);
        assert!(e.contains("n"), "got: {e}");
    }

    #[test]
    fn parse_missing_or_empty_messages_is_error() {
        assert!(err(r#"{"max_tokens":8}"#).contains("messages"));
        assert!(err(r#"{"messages":[]}"#).contains("messages"));
        assert!(err(r#"{"messages":"not an array"}"#).contains("messages"));
    }

    #[test]
    fn parse_bad_json_is_error() {
        assert!(err("{not json").contains("JSON"));
        assert!(err("").contains("JSON"));
    }

    #[test]
    fn parse_unknown_role_is_error() {
        let e = err(r#"{"messages":[{"role":"oracle","content":"hi"}]}"#);
        assert!(e.contains("role"), "got: {e}");
    }

    #[test]
    fn parse_unknown_fields_are_ignored() {
        // Pin: ALL OTHER fields ignored silently (top_p, logprobs,
        // response_format, penalties, ...); unknown MESSAGE fields too.
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi","extra":123}],
                "top_p":0.9,"logprobs":true,"response_format":{"type":"json_object"},
                "frequency_penalty":0.5,"presence_penalty":1.0,"foo":"bar"}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].content, "hi");
    }

    #[test]
    fn parse_max_tokens_precedence_and_types() {
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],
                "max_tokens":10,"max_completion_tokens":42}"#,
        );
        assert_eq!(r.api.max_tokens, 42); // max_completion_tokens wins
        let r = ok(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":7}"#);
        assert_eq!(r.api.max_tokens, 7);
        assert!(err(
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":"lots"}"#
        )
        .contains("max_tokens"));
        assert!(err(
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#
        )
        .contains("max_tokens"));
    }

    #[test]
    fn parse_seed_and_temperature_and_thinking_and_stream() {
        let r = ok(
            r#"{"messages":[{"role":"user","content":"hi"}],"seed":42,
                "temperature":0.7,"enable_thinking":false,"stream":true}"#,
        );
        assert_eq!(r.api.seed, 42);
        assert!((r.api.temperature - 0.7).abs() < 1e-6);
        assert!(!r.api.enable_thinking);
        assert!(r.stream);
        assert!(err(
            r#"{"messages":[{"role":"user","content":"hi"}],"seed":-1}"#
        )
        .contains("seed"));
        assert!(err(
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":"yes"}"#
        )
        .contains("stream"));
        assert!(err(
            r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":1}"#
        )
        .contains("enable_thinking"));
    }

    // -- Shared helpers (real code from Step 1 — these PASS immediately) ----

    #[test]
    fn max_body_constant() {
        assert_eq!(MAX_BODY, 8 * 1024 * 1024);
    }

    #[test]
    fn new_id_shape_and_uniqueness() {
        let a = new_id("chatcmpl");
        let b = new_id("chatcmpl");
        assert!(a.starts_with("chatcmpl-"), "{a}");
        let hex = &a["chatcmpl-".len()..];
        assert_eq!(hex.len(), 16, "{a}");
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()), "{a}");
        assert_ne!(a, b);
    }

    #[test]
    fn error_body_pinned_shape() {
        let s = error_body("vision/audio input not supported in 1.0");
        assert_eq!(
            s,
            r#"{"error":{"message":"vision/audio input not supported in 1.0","type":"invalid_request_error"}}"#
        );
    }

    #[test]
    fn write_error_413_status_line() {
        // Real socket, no threads: write one end, read the other (the body
        // is small enough to sit in the socket buffer).
        use std::io::Read;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = std::net::TcpStream::connect(addr).unwrap();
        let (mut server, _peer) = listener.accept().unwrap();
        write_error(&mut server, 413, &error_body("too large")).unwrap();
        let mut buf = [0u8; 512];
        let n = client.read(&mut buf).unwrap();
        let head = String::from_utf8_lossy(&buf[..n]);
        assert!(
            head.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "{head}"
        );
        assert!(head.contains(r#"{"error":{"message":"too large""#), "{head}");
    }

    // -- Serve robustness: engine-error mapping (Step 2) ---------------------

    #[test]
    fn api_error_response_maps_config_to_400_and_decode_to_500() {
        let (status, body) = api_error_response(&ApiError::Config("boom".to_string()));
        assert_eq!(status, 400);
        assert_eq!(
            body,
            r#"{"error":{"message":"boom","type":"invalid_request_error"}}"#
        );
        let (status, body) = api_error_response(&ApiError::Decode("kaboom".to_string()));
        assert_eq!(status, 500);
        assert_eq!(
            body,
            r#"{"error":{"message":"kaboom","type":"server_error"}}"#
        );
    }

    #[test]
    fn sse_error_event_carries_server_error_json() {
        assert_eq!(
            sse_error_event("kaboom"),
            r#"data: {"error":{"message":"kaboom","type":"server_error"}}"#
        );
    }

    // -- Serialization (Step 3: RED until Step 4) ---------------------------

    /// Buffered chat.completion, plain text answer: pinned key order and
    /// the full byte shape (id/created injected for determinism).
    #[test]
    fn chat_completion_json_plain_bytes() {
        let resp = ApiResponse {
            prompt_tokens: 3,
            completion_tokens: 2,
            reasoning: String::new(),
            text: "hello".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        };
        let s = chat_completion_json("chatcmpl-0000000000abcdef", 1700000000, "qwen4", &resp);
        assert_eq!(
            s,
            r#"{"id":"chatcmpl-0000000000abcdef","object":"chat.completion","created":1700000000,"model":"qwen4","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#
        );
    }

    /// Buffered chat.completion with reasoning + two tool calls:
    /// `content` null when tool calls present and text empty;
    /// `reasoning_content` present; tool ids synthesized call_0/call_1;
    /// arguments embedded as a JSON-escaped string.
    #[test]
    fn chat_completion_json_reasoning_tools_and_call_ids() {
        let resp = ApiResponse {
            prompt_tokens: 7,
            completion_tokens: 11,
            reasoning: "hmm\n".to_string(),
            text: String::new(),
            tool_calls: vec![
                ParsedToolCall {
                    name: "get_weather".to_string(),
                    arguments: "{\"city\": \"Paris\"}".to_string(),
                },
                ParsedToolCall {
                    name: "f2".to_string(),
                    arguments: "{}".to_string(),
                },
            ],
            finish_reason: FinishReason::ToolCalls,
        };
        let s = chat_completion_json("chatcmpl-0000000000abcdef", 1700000000, "qwen4", &resp);
        assert_eq!(
            s,
            r#"{"id":"chatcmpl-0000000000abcdef","object":"chat.completion","created":1700000000,"model":"qwen4","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"hmm\n","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}},{"id":"call_1","type":"function","function":{"name":"f2","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":11,"total_tokens":18}}"#
        );
    }

    /// Buffered chat.completion, length finish with BOTH reasoning and
    /// text present (reasoning_content kept, no omission).
    #[test]
    fn chat_completion_json_length_and_reasoning_with_text() {
        let resp = ApiResponse {
            prompt_tokens: 1,
            completion_tokens: 256,
            reasoning: "r".to_string(),
            text: "t".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Length,
        };
        let s = chat_completion_json("chatcmpl-ffffffffffffffff", 42, "m", &resp);
        assert_eq!(
            s,
            r#"{"id":"chatcmpl-ffffffffffffffff","object":"chat.completion","created":42,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"t","reasoning_content":"r"},"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":256,"total_tokens":257}}"#
        );
    }

    /// `/v1/completions` buffered body (existing shape, cmpl- id).
    #[test]
    fn completion_json_bytes() {
        let resp = ApiResponse {
            prompt_tokens: 3,
            completion_tokens: 2,
            reasoning: String::new(),
            text: "hi".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        };
        let s = completion_json("cmpl-0000000000abcdef", 1700000000, "qwen4", &resp);
        assert_eq!(
            s,
            r#"{"id":"cmpl-0000000000abcdef","object":"text_completion","created":1700000000,"model":"qwen4","choices":[{"index":0,"text":"hi","finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#
        );
    }

    /// SSE chunk framing: role delta (finish null) + finish chunk.
    #[test]
    fn sse_chunk_bytes_role_and_finish() {
        let role = sse_chunk("chatcmpl-x", 1700000000, "qwen4", r#"{"role":"assistant"}"#, None);
        assert_eq!(
            role,
            r#"data: {"id":"chatcmpl-x","object":"chat.completion.chunk","created":1700000000,"model":"qwen4","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#
        );
        let fin = sse_chunk("chatcmpl-x", 1700000000, "qwen4", "{}", Some("tool_calls"));
        assert_eq!(
            fin,
            r#"data: {"id":"chatcmpl-x","object":"chat.completion.chunk","created":1700000000,"model":"qwen4","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#
        );
    }

    /// Fake StreamPiece sequence -> exact wire deltas, incl. the tool-call
    /// contract: Begin/End carry no delta; the FIRST tool-call delta
    /// (Name) carries index+id+type+name; arguments go out as ONE delta
    /// at block close (Task 1 scanner contract).
    #[test]
    fn sse_delta_sequence_tool_call_pieces() {
        let mut current: Option<usize> = None;
        let pieces = [
            StreamPiece::ReasoningDelta("h".to_string()),
            StreamPiece::ReasoningDelta("i".to_string()),
            StreamPiece::ContentDelta("hello".to_string()),
            StreamPiece::ToolCallBegin(0),
            StreamPiece::ToolCallName("get_weather".to_string()),
            StreamPiece::ToolCallArgs("{\"city\": \"Paris\"}".to_string()),
            StreamPiece::ToolCallEnd(0),
            StreamPiece::ToolCallBegin(1),
            StreamPiece::ToolCallName("f2".to_string()),
            StreamPiece::ToolCallArgs("{}".to_string()),
            StreamPiece::ToolCallEnd(1),
        ];
        let deltas: Vec<Option<String>> = pieces
            .iter()
            .map(|p| sse_delta(p, &mut current))
            .collect();
        assert_eq!(deltas.len(), 11);
        assert_eq!(deltas[0].as_deref(), Some(r#"{"reasoning_content":"h"}"#));
        assert_eq!(deltas[1].as_deref(), Some(r#"{"reasoning_content":"i"}"#));
        assert_eq!(deltas[2].as_deref(), Some(r#"{"content":"hello"}"#));
        // Begin: index bookkeeping only — no wire delta.
        assert_eq!(deltas[3], None);
        assert_eq!(
            deltas[4].as_deref(),
            Some(r#"{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"get_weather"}}]}"#)
        );
        assert_eq!(
            deltas[5].as_deref(),
            Some(r#"{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\": \"Paris\"}"}}]}"#)
        );
        // End: no wire delta.
        assert_eq!(deltas[6], None);
        assert_eq!(deltas[7], None);
        assert_eq!(
            deltas[8].as_deref(),
            Some(r#"{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"f2"}}]}"#)
        );
        assert_eq!(
            deltas[9].as_deref(),
            Some(r#"{"tool_calls":[{"index":1,"function":{"arguments":"{}"}}]}"#)
        );
        assert_eq!(deltas[10], None);
    }

    /// finish_reason wire mapping (OpenAI spelling).
    #[test]
    fn finish_reason_wire_strings() {
        assert_eq!(FinishReason::Stop.as_str(), "stop");
        assert_eq!(FinishReason::ToolCalls.as_str(), "tool_calls");
        assert_eq!(FinishReason::Length.as_str(), "length");
    }
}