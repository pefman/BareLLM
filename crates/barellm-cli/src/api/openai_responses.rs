//! OpenAI Responses API `/v1/responses` wire surface (BareLLM v1.0, todo #59).
//!
//! Request parsing, response serialization, and SSE framing for the
//! Responses endpoint. Inference lives in [`crate::api::core::Engine`];
//! this module translates wire JSON into [`ApiRequest`]s and back.
//!
//! Request surface (pin, task-5 brief):
//! - `model`: any value, ignored — responses echo the served `model_id`.
//! - `input`: string | array of items: `{role, content(string|parts)}`
//!   (roles system/developer/user/assistant; `developer` maps to System),
//!   `{type:"function_call", call_id, name, arguments}`,
//!   `{type:"function_call_output", call_id, output}`. Consecutive
//!   function_call items group into ONE assistant message (tool_calls);
//!   consecutive function_call_output items become consecutive Tool
//!   messages (template-compatibility ruling). ANY non-text content part
//!   -> the Task-4 pinned vision/audio error.
//! - `tools`: FLAT `[{type:"function",name,description?,parameters?}]`
//!   (note: not nested like chat).
//! - `max_output_tokens` (positive int, default 256), `temperature`
//!   (default 0.0), `seed` (non-negative int, default 0), `stream` (bool).
//! - `previous_response_id`: non-null -> 400 "stateless in 1.0" (pin).
//! - `instructions`: optional string -> one System message prepended
//!   (ruling: core Responses field; absent from the pin's enumeration).
//! - ALL OTHER top-level fields are ignored silently (chat precedent);
//!   unknown item roles/types are 400s.
//!
//! Buffered response (pin): `{"id":"resp-<16hex>","object":"response",
//! "status":"completed","model":<model_id>,"output":[message item,
//! function_call items...],"usage":{"input_tokens","output_tokens",
//! "total_tokens"},"finish_reason":...}` — the message item carries its
//! own `id: msg-<16hex>`; reasoning goes in the message content as a
//! `{"type":"reasoning_text","text":...}` part BEFORE output_text when
//! non-empty; output_text is omitted when the text is empty and tool
//! calls are present; function_call items carry `id: fc-<16hex>` and
//! `call_id` `call_<n>` (per-response synthesis, chat precedent).
//!
//! SSE events (names verified against the developers.openai.com
//! streaming-events reference; pin minimum set): `response.created`,
//! `response.in_progress`, `response.output_item.added`,
//! `response.content_part.added`, `response.output_text.delta`,
//! `response.output_text.done`, `response.content_part.done`,
//! `response.output_item.done`, `response.completed`; tool args:
//! `response.function_call_arguments.delta` (single delta at block close
//! per Task 1 contract) + `.done`. Reasoning uses `response.
//! reasoning_text.delta`/`.done` (additive ruling — the minimum set does
//! not name one, but reasoning must stream; part lifecycle mirrors
//! output_text; the part type is the API's real `ReasoningText`).
//!
//! Task 5 reuses `write_error` / `write_json` / `error_body` / `json_string`
//! / `unix_now` / `new_id` / `id_hex` from `openai_chat`.

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;

use crate::api::core::{ApiError, ApiRequest, ApiResponse, Engine};
use crate::api::openai_chat::{
    error_body, id_hex, json_string, new_id, server_error_body, write_error, write_json,
    VISION_AUDIO_MSG,
};
use crate::chat_template::{ChatMessage, Role, StreamPiece, ToolCallMsg, ToolSpec};
use crate::json;

/// A parsed Responses request: the core request plus the `stream` flag.
struct ParsedResponses {
    api: ApiRequest,
    stream: bool,
}

/// Parse a `/v1/responses` request body against the pinned surface
/// (module docs). `Err(message)` -> 400 with the OpenAI error shape.
fn parse_responses_request(body: &[u8]) -> Result<ParsedResponses, String> {
    let s =
        std::str::from_utf8(body).map_err(|_| "request body is not valid UTF-8".to_string())?;
    let v = json::parse(s).map_err(|e| format!("request body is not valid JSON: {e}"))?;

    // -- previous_response_id pin: stateless in 1.0 --------------------------
    // (null is OpenAI's "new conversation" value — ignored.)
    match v.get("previous_response_id") {
        None | Some(json::Json::Null) => {}
        Some(_) => return Err("stateless in 1.0".to_string()),
    }

    // -- input (required): string | non-empty array of items -----------------
    // A bare string is one user message; an array mixes role messages with
    // function_call / function_call_output items (see module docs).
    let items: Vec<json::Json> = match v.get("input") {
        None => return Err("missing required field: input".to_string()),
        Some(json::Json::Str(s)) => vec![json::Json::Obj(vec![
            ("role".to_string(), json::Json::Str("user".to_string())),
            ("content".to_string(), json::Json::Str(s.clone())),
        ])],
        Some(json::Json::Arr(a)) if !a.is_empty() => a.clone(),
        Some(json::Json::Arr(_)) => {
            return Err("input array must not be empty".to_string())
        }
        Some(_) => {
            return Err("input must be a string or an array of items".to_string())
        }
    };

    // -- instructions (optional string -> leading System message) -------------
    let mut messages: Vec<ChatMessage> = Vec::new();
    match v.get("instructions") {
        None | Some(json::Json::Null) => {}
        Some(json::Json::Str(inst)) => messages.push(ChatMessage {
            role: Role::System,
            content: inst.clone(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }),
        Some(_) => return Err("instructions must be a string".to_string()),
    }

    // -- input items: role messages + grouped function_call runs -------------
    // Consecutive function_call items collapse into ONE assistant message
    // (template history shape); a function_call_output (or any role message)
    // flushes the pending group first.
    let mut fc_group: Option<ChatMessage> = None;
    for (i, item) in items.iter().enumerate() {
        if let Some(ty) = item.get("type").and_then(|t| t.as_str()) {
            match ty {
                "function_call" => {
                    let call = parse_function_call(i, item)?;
                    fc_group
                        .get_or_insert_with(|| ChatMessage {
                            role: Role::Assistant,
                            content: String::new(),
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            reasoning_content: None,
                        })
                        .tool_calls
                        .push(call);
                }
                "function_call_output" => {
                    if let Some(g) = fc_group.take() {
                        messages.push(g);
                    }
                    messages.push(parse_function_call_output(i, item)?);
                }
                other => {
                    return Err(format!("input item {i}: unknown type \"{other}\""));
                }
            }
        } else {
            if let Some(g) = fc_group.take() {
                messages.push(g);
            }
            messages.push(parse_role_item(i, item)?);
        }
    }
    if let Some(g) = fc_group.take() {
        messages.push(g);
    }

    // -- tools (FLAT: [{type:"function",name,description?,parameters?}]) -----
    let tools = match v.get("tools") {
        None | Some(json::Json::Null) => None,
        Some(json::Json::Arr(arr)) => {
            let mut out = Vec::new();
            for (i, t) in arr.iter().enumerate() {
                out.push(parse_tool(i, t)?);
            }
            Some(out)
        }
        Some(_) => {
            return Err("tools must be an array of flat {type,name,...} objects".to_string())
        }
    };

    // -- scalars (defaults per module docs) -----------------------------------
    let max_tokens = match v.get("max_output_tokens") {
        None | Some(json::Json::Null) => 256,
        Some(json::Json::Num(n)) if *n >= 1.0 && n.fract() == 0.0 => *n as usize,
        Some(_) => return Err("max_output_tokens must be a positive integer".to_string()),
    };
    let temperature = match v.get("temperature") {
        None | Some(json::Json::Null) => 0.0,
        Some(json::Json::Num(n)) => *n as f32,
        Some(_) => return Err("temperature must be a number".to_string()),
    };
    let seed = match v.get("seed") {
        None | Some(json::Json::Null) => 0,
        Some(json::Json::Num(n)) if *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("seed must be a non-negative integer".to_string()),
    };
    let stream = match v.get("stream") {
        None | Some(json::Json::Null) => false,
        Some(json::Json::Bool(b)) => *b,
        Some(_) => return Err("stream must be a boolean".to_string()),
    };
    let enable_thinking = match v.get("enable_thinking") {
        None | Some(json::Json::Null) => true,
        Some(json::Json::Bool(b)) => *b,
        Some(_) => return Err("enable_thinking must be a boolean".to_string()),
    };

    Ok(ParsedResponses {
        api: ApiRequest {
            messages,
            tools,
            max_tokens,
            temperature,
            seed,
            stop: Vec::new(),
            enable_thinking,
            raw_prompt: false, // responses path: template rendering (pin)
        },
        stream,
    })
}

/// One role message item: `{role, content(string|text-parts)}`.
/// `developer` maps to System (Responses API naming); any other part
/// type -> the Task-4 pinned vision/audio error.
fn parse_role_item(i: usize, item: &json::Json) -> Result<ChatMessage, String> {
    let role = item.get("role").and_then(|r| r.as_str()).ok_or_else(|| {
        format!("input item {i}: role messages need a role field")
    })?;
    let role = match role {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        other => {
            return Err(format!(
                "input item {i}: role must be one of system/developer/user/assistant (got \"{other}\")"
            ))
        }
    };
    let content = match item.get("content") {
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
                    format!("input item {i}: content part {j} must have a text field")
                })?;
                out.push_str(text);
            }
            out
        }
        Some(_) => {
            return Err(format!(
                "input item {i}: content must be a string or an array of text parts"
            ))
        }
    };
    Ok(ChatMessage {
        role,
        content,
        tool_calls: Vec::new(),
        tool_call_id: None,
        reasoning_content: None,
    })
}

/// One `{type:"function_call", call_id, name, arguments}` item -> a
/// history tool call. `arguments` defaults to "{}" when absent.
fn parse_function_call(i: usize, item: &json::Json) -> Result<ToolCallMsg, String> {
    let call_id = item.get("call_id").and_then(|c| c.as_str()).ok_or_else(|| {
        format!("function_call item {i}: missing call_id")
    })?;
    let name = item.get("name").and_then(|n| n.as_str()).ok_or_else(|| {
        format!("function_call item {i}: missing name")
    })?;
    let arguments = item
        .get("arguments")
        .and_then(|a| a.as_str())
        .unwrap_or("{}")
        .to_string();
    Ok(ToolCallMsg {
        id: call_id.to_string(),
        name: name.to_string(),
        arguments,
    })
}

/// One `{type:"function_call_output", call_id, output}` item -> a Tool
/// message (template history shape: one message per output).
fn parse_function_call_output(i: usize, item: &json::Json) -> Result<ChatMessage, String> {
    let call_id = item.get("call_id").and_then(|c| c.as_str()).ok_or_else(|| {
        format!("function_call_output item {i}: missing call_id")
    })?;
    let output = item.get("output").and_then(|o| o.as_str()).unwrap_or("").to_string();
    Ok(ChatMessage {
        role: Role::Tool,
        content: output,
        tool_calls: Vec::new(),
        tool_call_id: Some(call_id.to_string()),
        reasoning_content: None,
    })
}

/// One FLAT tool definition: `{type:"function", name, description?,
/// parameters?}`. `parameters` serializes to JSON text via the chat
/// surface's `json_text` (tojson-parity separators).
fn parse_tool(i: usize, t: &json::Json) -> Result<ToolSpec, String> {
    let ty = t.get("type").and_then(|x| x.as_str()).unwrap_or("");
    if ty != "function" {
        return Err(format!(
            "tool {i}: type must be \"function\" (got \"{ty}\")"
        ));
    }
    let name = t
        .get("name")
        .and_then(|n| n.as_str())
        .ok_or_else(|| format!("tool {i}: missing name"))?;
    let description = t
        .get("description")
        .and_then(|d| d.as_str())
        .unwrap_or("")
        .to_string();
    let parameters = match t.get("parameters") {
        None | Some(json::Json::Null) => "{}".to_string(),
        Some(p) => crate::api::openai_chat::json_text(p),
    };
    Ok(ToolSpec {
        name: name.to_string(),
        description,
        parameters,
    })
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

/// Usage object (Responses: input_tokens/output_tokens/total_tokens).
fn usage_json(resp: &ApiResponse) -> String {
    format!(
        r#"{{"input_tokens":{},"output_tokens":{},"total_tokens":{}}}"#,
        resp.prompt_tokens,
        resp.completion_tokens,
        resp.prompt_tokens + resp.completion_tokens
    )
}

/// Zero usage — mid-stream failure closes the stream with no counts.
fn zero_usage_json() -> String {
    r#"{"input_tokens":0,"output_tokens":0,"total_tokens":0}"#.to_string()
}

/// Message output item JSON (pinned shape). `parts` are serialized
/// content part JSON strings, in order.
fn message_item_json(msg_id: &str, parts: &[String]) -> String {
    format!(
        r#"{{"type":"message","id":{},"role":"assistant","content":[{}]}}"#,
        json_string(msg_id),
        parts.join(",")
    )
}

/// Message content parts from a finished [`ApiResponse`] (pin: a
/// `reasoning_text` part goes BEFORE output_text when reasoning is
/// non-empty; output_text is omitted when the text is empty and tool
/// calls are present).
fn message_parts(resp: &ApiResponse) -> Vec<String> {
    let mut parts = Vec::new();
    if !resp.reasoning.is_empty() {
        parts.push(format!(
            r#"{{"type":"reasoning_text","text":{}}}"#,
            json_string(&resp.reasoning)
        ));
    }
    if !resp.text.is_empty() || resp.tool_calls.is_empty() {
        parts.push(format!(
            r#"{{"type":"output_text","text":{}}}"#,
            json_string(&resp.text)
        ));
    }
    parts
}

/// function_call output item JSON (pinned shape).
fn function_call_item_json(fc_id: &str, call_id: &str, name: &str, arguments: &str) -> String {
    format!(
        r#"{{"type":"function_call","id":{},"call_id":{},"name":{},"arguments":{}}}"#,
        json_string(fc_id),
        json_string(call_id),
        json_string(name),
        json_string(arguments)
    )
}

/// One SSE event: `event: <name>\ndata: <data>\n\n`. (Shared with the
/// Anthropic surface — identical framing.)
pub(crate) fn sse_event(name: &str, data: &str) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

/// Map an engine error to its HTTP status + OpenAI error body: client-
/// side [`ApiError::Config`] (prompt past the context window, template
/// failure, empty tokenization) -> 400 `invalid_request_error`;
/// server-side [`ApiError::Decode`] -> 500 `server_error`.
fn responses_api_error(err: &ApiError) -> (u16, String) {
    match err {
        ApiError::Config(msg) => (400, error_body(msg)),
        ApiError::Decode(msg) => (500, server_error_body(msg)),
    }
}

/// Native Responses mid-stream SSE error event (headers already out):
/// `event: error` with the OpenAI error payload shape — the terminal
/// event when generation fails after the stream opened (NO fake
/// `response.completed` follows).
fn responses_error_event(message: &str) -> String {
    sse_event(
        "error",
        &format!(
            r#"{{"type":"error","error":{{"type":"server_error","message":{}}}}}"#,
            json_string(message)
        ),
    )
}

/// Buffered `/v1/responses` body (pinned key order). function_call item
/// ids synthesize `fc-<16hex>` per call; `call_id`s are `call_<n>` in
/// order (chat precedent).
fn response_json(resp_id: &str, msg_id: &str, model: &str, resp: &ApiResponse) -> String {
    let mut output = vec![message_item_json(msg_id, &message_parts(resp))];
    for (i, c) in resp.tool_calls.iter().enumerate() {
        output.push(function_call_item_json(
            &format!("fc-{}", id_hex()),
            &format!("call_{i}"),
            &c.name,
            &c.arguments,
        ));
    }
    format!(
        r#"{{"id":{},"object":"response","status":"completed","model":{},"output":[{}],"usage":{},"finish_reason":{}}}"#,
        json_string(resp_id),
        json_string(model),
        output.join(","),
        usage_json(resp),
        json_string(resp.finish_reason.as_str())
    )
}

// ---------------------------------------------------------------------------
// SSE streamer (stateful piece -> event-line mapper)
// ---------------------------------------------------------------------------

/// Which content part of the message item is currently open.
#[derive(Clone, Copy, PartialEq)]
enum PartKind {
    Reasoning,
    Text,
}

/// The open content part: kind + content index + accumulated text.
struct OpenPart {
    kind: PartKind,
    index: usize,
    text: String,
}

/// The open function_call output item (ids synthesized at Begin; the
/// name arrives with the Name piece; args assemble at block close).
struct OpenCall {
    fc_id: String,
    call_id: String,
    name: String,
    output_index: usize,
    args: String,
}

/// Stateful mapper: a [`StreamPiece`] stream + the final [`ApiResponse`]
/// become the pinned Responses SSE event lines (module docs). The
/// message item (output_index 0) spans the whole generation — reasoning
/// and text parts open/close lazily as pieces arrive; each tool call is
/// its own output item (Begin opens, Name is stored silently — the
/// minimum event set has no name event — Args emits the single delta +
/// done at block close, End completes the item).
struct ResponsesStreamer {
    resp_id: String,
    msg_id: String,
    model: String,
    out_index: usize,
    call_n: usize,
    parts: Vec<String>,
    open_part: Option<OpenPart>,
    open_call: Option<OpenCall>,
    call_items: Vec<String>,
}

impl ResponsesStreamer {
    fn new(resp_id: String, msg_id: String, model: String) -> Self {
        Self {
            resp_id,
            msg_id,
            model,
            out_index: 1, // 0 = the message item
            call_n: 0,
            parts: Vec::new(),
            open_part: None,
            open_call: None,
            call_items: Vec::new(),
        }
    }

    /// Response skeleton for the created/in_progress events.
    fn skeleton(&self) -> String {
        format!(
            r#"{{"id":{},"object":"response","status":"in_progress","model":{},"output":[]}}"#,
            json_string(&self.resp_id),
            json_string(&self.model)
        )
    }

    /// `response.created` + `response.in_progress` + the message item's
    /// `response.output_item.added`.
    fn start(&self) -> Vec<String> {
        let sk = self.skeleton();
        vec![
            sse_event(
                "response.created",
                &format!(r#"{{"type":"response.created","response":{sk}}}"#),
            ),
            sse_event(
                "response.in_progress",
                &format!(r#"{{"type":"response.in_progress","response":{sk}}}"#),
            ),
            sse_event(
                "response.output_item.added",
                &format!(
                    r#"{{"type":"response.output_item.added","output_index":0,"item":{}}}"#,
                    message_item_json(&self.msg_id, &[])
                ),
            ),
        ]
    }

    /// Events produced by one streamed piece.
    fn feed(&mut self, piece: &StreamPiece) -> Vec<String> {
        match piece {
            StreamPiece::ReasoningDelta(s) => self.on_reasoning(s),
            StreamPiece::ContentDelta(s) => self.on_content(s),
            StreamPiece::ToolCallBegin(_) => self.on_call_begin(),
            StreamPiece::ToolCallName(n) => {
                // No name event in the pinned minimum set — the name
                // rides along in the item's output_item.done.
                if let Some(c) = self.open_call.as_mut() {
                    c.name = n.clone();
                }
                Vec::new()
            }
            StreamPiece::ToolCallArgs(a) => self.on_call_args(a),
            StreamPiece::ToolCallEnd(_) => self.on_call_end(),
        }
    }

    /// Close the open content part: `.done` events + the part JSON into
    /// `parts` (content index = position in the message content array).
    fn close_part(&mut self) -> Vec<String> {
        let Some(op) = self.open_part.take() else {
            return Vec::new();
        };
        let (done_name, part_type) = match op.kind {
            PartKind::Reasoning => ("response.reasoning_text.done", "reasoning_text"),
            PartKind::Text => ("response.output_text.done", "output_text"),
        };
        let part = format!(
            r#"{{"type":{},"text":{}}}"#,
            json_string(part_type),
            json_string(&op.text)
        );
        let out = vec![
            sse_event(
                done_name,
                &format!(
                    r#"{{"type":{},"item_id":{},"output_index":0,"content_index":{},"text":{}}}"#,
                    json_string(done_name),
                    json_string(&self.msg_id),
                    op.index,
                    json_string(&op.text)
                ),
            ),
            sse_event(
                "response.content_part.done",
                &format!(
                    r#"{{"type":"response.content_part.done","item_id":{},"output_index":0,"content_index":{},"part":{}}}"#,
                    json_string(&self.msg_id),
                    op.index,
                    part
                ),
            ),
        ];
        self.parts.push(part);
        out
    }

    fn on_reasoning(&mut self, s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let open = matches!(
            self.open_part.as_ref().map(|p| p.kind),
            Some(PartKind::Reasoning)
        );
        if !open {
            out.extend(self.close_part());
            let index = self.parts.len();
            self.open_part = Some(OpenPart {
                kind: PartKind::Reasoning,
                index,
                text: String::new(),
            });
            out.push(sse_event(
                "response.content_part.added",
                &format!(
                    r#"{{"type":"response.content_part.added","item_id":{},"output_index":0,"content_index":{},"part":{{"type":"reasoning_text","text":""}}}}"#,
                    json_string(&self.msg_id),
                    index
                ),
            ));
        }
        let op = self.open_part.as_mut().expect("reasoning part open");
        out.push(sse_event(
            "response.reasoning_text.delta",
            &format!(
                r#"{{"type":"response.reasoning_text.delta","item_id":{},"output_index":0,"content_index":{},"delta":{}}}"#,
                json_string(&self.msg_id),
                op.index,
                json_string(s)
            ),
        ));
        op.text.push_str(s);
        out
    }

    fn on_content(&mut self, s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let open = matches!(
            self.open_part.as_ref().map(|p| p.kind),
            Some(PartKind::Text)
        );
        if !open {
            // Closes a reasoning part if one is open (the scanner only
            // emits content after reasoning).
            out.extend(self.close_part());
            let index = self.parts.len();
            self.open_part = Some(OpenPart {
                kind: PartKind::Text,
                index,
                text: String::new(),
            });
            out.push(sse_event(
                "response.content_part.added",
                &format!(
                    r#"{{"type":"response.content_part.added","item_id":{},"output_index":0,"content_index":{},"part":{{"type":"output_text","text":""}}}}"#,
                    json_string(&self.msg_id),
                    index
                ),
            ));
        }
        let op = self.open_part.as_mut().expect("text part open");
        out.push(sse_event(
            "response.output_text.delta",
            &format!(
                r#"{{"type":"response.output_text.delta","item_id":{},"output_index":0,"content_index":{},"delta":{}}}"#,
                json_string(&self.msg_id),
                op.index,
                json_string(s)
            ),
        ));
        op.text.push_str(s);
        out
    }

    fn on_call_begin(&mut self) -> Vec<String> {
        let mut out = self.close_part();
        let fc_id = format!("fc-{}", id_hex());
        let call_id = format!("call_{}", self.call_n);
        self.call_n += 1;
        let output_index = self.out_index;
        self.out_index += 1;
        self.open_call = Some(OpenCall {
            fc_id: fc_id.clone(),
            call_id: call_id.clone(),
            name: String::new(),
            output_index,
            args: String::new(),
        });
        out.push(sse_event(
            "response.output_item.added",
            &format!(
                r#"{{"type":"response.output_item.added","output_index":{},"item":{}}}"#,
                output_index,
                function_call_item_json(&fc_id, &call_id, "", "")
            ),
        ));
        out
    }

    fn on_call_args(&mut self, a: &str) -> Vec<String> {
        // The Task 1 scanner emits Args ONCE with the fully assembled
        // JSON at block close: delta = the whole arguments string, then
        // .done. (Multiple pieces would still stream per-piece deltas;
        // .done carries the accumulated total.)
        let Some(c) = self.open_call.as_mut() else {
            return Vec::new(); // defensive: scanner forbids args without begin
        };
        c.args.push_str(a);
        let fc_id = c.fc_id.clone();
        let output_index = c.output_index;
        let total = c.args.clone();
        vec![
            sse_event(
                "response.function_call_arguments.delta",
                &format!(
                    r#"{{"type":"response.function_call_arguments.delta","item_id":{},"output_index":{},"delta":{}}}"#,
                    json_string(&fc_id),
                    output_index,
                    json_string(a)
                ),
            ),
            sse_event(
                "response.function_call_arguments.done",
                &format!(
                    r#"{{"type":"response.function_call_arguments.done","item_id":{},"output_index":{},"arguments":{}}}"#,
                    json_string(&fc_id),
                    output_index,
                    json_string(&total)
                ),
            ),
        ]
    }

    fn on_call_end(&mut self) -> Vec<String> {
        let Some(c) = self.open_call.take() else {
            return Vec::new(); // defensive: scanner always pairs end with begin
        };
        let item = function_call_item_json(&c.fc_id, &c.call_id, &c.name, &c.args);
        self.call_items.push(item.clone());
        vec![sse_event(
            "response.output_item.done",
            &format!(
                r#"{{"type":"response.output_item.done","output_index":{},"item":{}}}"#,
                c.output_index, item
            ),
        )]
    }

    /// Closing events: open part done + message item done + completed.
    /// `None` resp: the completed event carries `finish_reason: null` +
    /// zero usage. (Handlers no longer take this path — a mid-stream
    /// failure emits the native `event: error` SSE event and ends the
    /// stream instead; the None arm stays pinned by the streamer unit
    /// test as a defensive close.)
    fn finish(&mut self, resp: Option<&ApiResponse>) -> Vec<String> {
        let mut out = self.close_part();
        // Message item done (spans the whole generation — closes last
        // even though output_index 0; the completed object still lists
        // it first, per the pin).
        let msg_item = message_item_json(&self.msg_id, &self.parts);
        out.push(sse_event(
            "response.output_item.done",
            &format!(
                r#"{{"type":"response.output_item.done","output_index":0,"item":{}}}"#,
                msg_item
            ),
        ));
        let mut output = vec![msg_item];
        output.extend(self.call_items.iter().cloned());
        let (usage, finish_reason) = match resp {
            Some(r) => (usage_json(r), json_string(r.finish_reason.as_str())),
            None => (zero_usage_json(), "null".to_string()),
        };
        let final_obj = format!(
            r#"{{"id":{},"object":"response","status":"completed","model":{},"output":[{}],"usage":{},"finish_reason":{}}}"#,
            json_string(&self.resp_id),
            json_string(&self.model),
            output.join(","),
            usage,
            finish_reason
        );
        out.push(sse_event(
            "response.completed",
            &format!(r#"{{"type":"response.completed","response":{final_obj}}}"#),
        ));
        out
    }
}

// ---------------------------------------------------------------------------
// Handlers (wired into server.rs routing)
// ---------------------------------------------------------------------------

/// `POST /v1/responses` — parse, then buffered or SSE response.
pub fn handle_responses(
    stream: &mut TcpStream,
    engine: &Arc<Engine>,
    body: &[u8],
) -> std::io::Result<()> {
    let parsed = match parse_responses_request(body) {
        Ok(p) => p,
        Err(e) => return write_error(stream, 400, &error_body(&e)),
    };
    if parsed.stream {
        stream_responses_sse(stream, engine, &parsed.api)
    } else {
        match engine.generate(&parsed.api) {
            Ok(resp) => {
                let json = response_json(
                    &new_id("resp"),
                    &format!("msg-{}", id_hex()),
                    &engine.model_id,
                    &resp,
                );
                write_json(stream, 200, &json)
            }
            Err(e) => {
                crate::status_log::status(&format!(
                    "barellm serve: responses generation failed: {e}"
                ));
                let (status, body) = responses_api_error(&e);
                write_error(stream, status, &body)
            }
        }
    }
}

/// Stream a responses request as Server-Sent Events (Responses event
/// framing; see module docs). The request is prepared (rendered +
/// tokenized) ONCE before the SSE 200 headers go out — a client error
/// becomes a real HTTP response instead of a broken stream — then the
/// streamer's event lines follow; a mid-stream failure logs and emits a
/// native `event: error` SSE event, ending the stream cleanly (no fake
/// `response.completed`).
fn stream_responses_sse(
    stream: &mut TcpStream,
    engine: &Engine,
    req: &ApiRequest,
) -> std::io::Result<()> {
    // Prepare + tokenize BEFORE any 200 headers go out.
    let prompt_ids = match engine.prepare(req) {
        Ok(ids) => ids,
        Err(e) => {
            let (status, body) = responses_api_error(&e);
            return write_error(stream, status, &body);
        }
    };

    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;

    let mut streamer = ResponsesStreamer::new(
        new_id("resp"),
        format!("msg-{}", id_hex()),
        engine.model_id.clone(),
    );
    for line in streamer.start() {
        stream.write_all(line.as_bytes())?;
        stream.flush()?;
    }

    let mut on_event = |piece: StreamPiece| {
        for line in streamer.feed(&piece) {
            // A client that went away mid-stream cannot be served; the
            // closing events below simply fail silently too.
            let _ = stream.write_all(line.as_bytes()).and_then(|_| stream.flush());
        }
    };
    let resp = match engine.generate_stream_prepared(&prompt_ids, req, &mut on_event) {
        Ok(r) => Some(r),
        Err(e) => {
            // Headers are already out — log and emit a native Responses
            // SSE error event, then end the stream cleanly (NO fake
            // response.completed with a null finish_reason).
            crate::status_log::status(&format!("barellm serve: responses stream failed: {e}"));
            let err_ev = responses_error_event(&e.to_string());
            let _ = stream.write_all(err_ev.as_bytes()).and_then(|_| stream.flush());
            return Ok(());
        }
    };
    for line in streamer.finish(resp.as_ref()) {
        let _ = stream.write_all(line.as_bytes());
    }
    let _ = stream.flush();
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests — Step 1 (parse matrix) + Step 3 (serialization/SSE sequences)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::core::{ApiError, FinishReason};
    use crate::api::openai_chat::{id_hex, new_id};
    use crate::chat_template::ParsedToolCall;

    #[test]
    fn responses_api_error_maps_config_to_400_and_decode_to_500() {
        let (status, body) = responses_api_error(&ApiError::Config("boom".to_string()));
        assert_eq!(status, 400);
        assert_eq!(
            body,
            r#"{"error":{"message":"boom","type":"invalid_request_error"}}"#
        );
        let (status, body) = responses_api_error(&ApiError::Decode("kaboom".to_string()));
        assert_eq!(status, 500);
        assert_eq!(
            body,
            r#"{"error":{"message":"kaboom","type":"server_error"}}"#
        );
    }

    #[test]
    fn responses_error_event_pinned_shape() {
        // event: error + the native Responses error payload, message
        // JSON-escaped (newline + quote round-trip).
        assert_eq!(
            responses_error_event("kaboom\n\"x\""),
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"server_error\",\"message\":\"kaboom\\n\\\"x\\\"\"}}\n\n"
        );
    }

    /// Shorthand: parse a body, expect success, return the ParsedResponses.
    fn ok(body: &str) -> ParsedResponses {
        parse_responses_request(body.as_bytes()).unwrap_or_else(|e| {
            panic!("expected parse success, got Err({e}) for {body}")
        })
    }

    /// Shorthand: parse a body, expect the exact error message.
    fn err(body: &str) -> String {
        match parse_responses_request(body.as_bytes()) {
            Ok(_) => panic!("expected parse failure for {body}"),
            Err(e) => e,
        }
    }

    #[test]
    fn parse_input_string_and_defaults() {
        let r = ok(r#"{"model":"whatever","input":"hi"}"#);
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].role, Role::User);
        assert_eq!(r.api.messages[0].content, "hi");
        assert_eq!(r.api.max_tokens, 256); // default
        assert_eq!(r.api.temperature, 0.0); // default: greedy (repo determinism)
        assert_eq!(r.api.seed, 0);
        assert!(r.api.stop.is_empty());
        assert!(r.api.tools.is_none());
        assert!(r.api.enable_thinking); // default
        assert!(!r.api.raw_prompt); // template rendering
        assert!(!r.stream);
    }

    #[test]
    fn parse_input_items_roles() {
        let r = ok(
            r#"{"input":[
                {"role":"system","content":"s"},
                {"role":"user","content":"u"},
                {"role":"assistant","content":"a"}]}"#,
        );
        assert_eq!(r.api.messages[0].role, Role::System);
        assert_eq!(r.api.messages[1].role, Role::User);
        assert_eq!(r.api.messages[2].role, Role::Assistant);
    }

    #[test]
    fn parse_input_developer_role_maps_to_system() {
        let r = ok(r#"{"input":[{"role":"developer","content":"dev"}]}"#);
        assert_eq!(r.api.messages[0].role, Role::System);
    }

    #[test]
    fn parse_input_assistant_content_parts() {
        let r = ok(
            r#"{"input":[{"role":"assistant","content":[
                {"type":"text","text":"he"},{"type":"text","text":"llo"}]}]}"#,
        );
        assert_eq!(r.api.messages[0].role, Role::Assistant);
        assert_eq!(r.api.messages[0].content, "hello");
    }

    #[test]
    fn parse_input_image_part_is_pinned_error() {
        let e = err(
            r#"{"input":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}"#,
        );
        assert_eq!(e, VISION_AUDIO_MSG);
    }

    #[test]
    fn parse_function_call_item() {
        let r = ok(
            r#"{"input":[{"type":"function_call","call_id":"call_abc",
                "name":"get_weather","arguments":"{\"city\": \"Paris\"}"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Assistant);
        assert_eq!(m.content, ""); // function_call items carry no text
        assert_eq!(m.tool_calls.len(), 1);
        assert_eq!(m.tool_calls[0].id, "call_abc");
        assert_eq!(m.tool_calls[0].name, "get_weather");
        assert_eq!(m.tool_calls[0].arguments, "{\"city\": \"Paris\"}");
    }

    #[test]
    fn parse_consecutive_function_calls_group_into_one_message() {
        let r = ok(
            r#"{"input":[
                {"type":"function_call","call_id":"c1","name":"f1","arguments":"{}"},
                {"type":"function_call","call_id":"c2","name":"f2","arguments":"{}"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Assistant);
        assert_eq!(m.tool_calls.len(), 2);
        assert_eq!(m.tool_calls[0].id, "c1");
        assert_eq!(m.tool_calls[1].id, "c2");
    }

    #[test]
    fn parse_function_call_output_mapping() {
        let r = ok(
            r#"{"input":[{"type":"function_call_output","call_id":"call_abc",
                "output":"sunny"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Tool);
        assert_eq!(m.content, "sunny");
        assert_eq!(m.tool_call_id.as_deref(), Some("call_abc"));
    }

    #[test]
    fn parse_consecutive_outputs_become_separate_tool_messages() {
        let r = ok(
            r#"{"input":[
                {"type":"function_call_output","call_id":"c1","output":"one"},
                {"type":"function_call_output","call_id":"c2","output":"two"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 2);
        assert_eq!(r.api.messages[0].role, Role::Tool);
        assert_eq!(r.api.messages[0].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(r.api.messages[1].role, Role::Tool);
        assert_eq!(r.api.messages[1].tool_call_id.as_deref(), Some("c2"));
    }

    #[test]
    fn parse_full_history_shape() {
        // instructions + user + grouped fc run + grouped output run + user.
        let r = ok(
            r#"{"instructions":"be brief","input":[
                {"role":"user","content":"weather?"},
                {"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{}"},
                {"type":"function_call_output","call_id":"c1","output":"sunny"},
                {"role":"user","content":"thanks"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 5);
        assert_eq!(r.api.messages[0].role, Role::System);
        assert_eq!(r.api.messages[0].content, "be brief");
        assert_eq!(r.api.messages[1].role, Role::User);
        assert_eq!(r.api.messages[2].role, Role::Assistant);
        assert_eq!(r.api.messages[2].tool_calls.len(), 1);
        assert_eq!(r.api.messages[3].role, Role::Tool);
        assert_eq!(r.api.messages[4].role, Role::User);
    }

    #[test]
    fn parse_instructions_must_be_string() {
        assert!(err(r#"{"input":"hi","instructions":5}"#).contains("instructions"));
    }

    #[test]
    fn parse_flat_tools() {
        let r = ok(
            r#"{"input":"hi","tools":[{"type":"function","name":"get_weather",
                "description":"Weather now",
                "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}"#,
        );
        let tools = r.api.tools.expect("tools present");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].description, "Weather now");
        let v = crate::json::parse(&tools[0].parameters).expect("parameters JSON text");
        assert_eq!(v.get("type").and_then(|t| t.as_str()), Some("object"));
        assert!(v.get("properties").is_some());
    }

    #[test]
    fn parse_tools_defaults_and_type_required() {
        let r = ok(r#"{"input":"hi","tools":[{"type":"function","name":"f"}]}"#);
        let tools = r.api.tools.expect("tools present");
        assert_eq!(tools[0].description, "");
        assert_eq!(tools[0].parameters, "{}");
        assert!(err(r#"{"input":"hi","tools":[{"name":"f"}]}"#).contains("function"));
    }

    #[test]
    fn parse_previous_response_id_is_stateless_error() {
        let e = err(r#"{"input":"hi","previous_response_id":"resp_abc"}"#);
        assert_eq!(e, "stateless in 1.0");
        // null is the OpenAI "new conversation" value — ignored.
        assert!(ok(r#"{"input":"hi","previous_response_id":null}"#).api.messages.len() == 1);
    }

    #[test]
    fn parse_missing_or_empty_input_is_error() {
        assert!(err(r#"{"max_output_tokens":8}"#).contains("input"));
        assert!(err(r#"{"input":[]}"#).contains("input"));
    }

    #[test]
    fn parse_bad_json_is_error() {
        assert!(err("{not json").contains("JSON"));
        assert!(err("").contains("JSON"));
    }

    #[test]
    fn parse_unknown_item_is_error() {
        let e = err(r#"{"input":[{"role":"oracle","content":"hi"}]}"#);
        assert!(e.contains("role"), "got: {e}");
        let e = err(r#"{"input":[{"type":"weird"}]}"#);
        assert!(e.contains("item"), "got: {e}");
    }

    #[test]
    fn parse_missing_call_id_or_name_is_error() {
        assert!(err(r#"{"input":[{"type":"function_call","name":"f"}]}"#).contains("call_id"));
        assert!(err(r#"{"input":[{"type":"function_call","call_id":"c"}]}"#).contains("name"));
        assert!(err(r#"{"input":[{"type":"function_call_output","output":"x"}]}"#).contains("call_id"));
    }

    #[test]
    fn parse_unknown_fields_are_ignored() {
        // Pin: ALL OTHER fields ignored silently (chat precedent); the
        // request's `model` is ignored (responses echo the served model).
        let r = ok(
            r#"{"model":"gpt-x","input":"hi","top_p":0.9,"truncation":"auto",
                "parallel_tool_calls":false,"store":true,"foo":"bar"}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].content, "hi");
    }

    #[test]
    fn parse_max_output_tokens_types() {
        let r = ok(r#"{"input":"hi","max_output_tokens":42}"#);
        assert_eq!(r.api.max_tokens, 42);
        assert!(err(r#"{"input":"hi","max_output_tokens":0}"#).contains("max_output_tokens"));
        assert!(err(r#"{"input":"hi","max_output_tokens":"lots"}"#).contains("max_output_tokens"));
    }

    #[test]
    fn parse_seed_temperature_and_stream_strict() {
        let r = ok(r#"{"input":"hi","seed":42,"temperature":0.7,"stream":true}"#);
        assert_eq!(r.api.seed, 42);
        assert!((r.api.temperature - 0.7).abs() < 1e-6);
        assert!(r.stream);
        assert!(err(r#"{"input":"hi","seed":-1}"#).contains("seed"));
        assert!(err(r#"{"input":"hi","stream":"yes"}"#).contains("stream"));
        assert!(err(r#"{"input":"hi","temperature":"hot"}"#).contains("temperature"));
    }

    // -------------------------------------------------------------------------
    // Step 3: serialization + SSE event sequences
    // -------------------------------------------------------------------------

    /// First `fc-<16hex>` id in a line. The streamer synthesizes ids at
    /// runtime (entropy source without deps); byte-exact sequences reuse
    /// the synthesized id, and the id-shape test pins the format.
    fn first_fc_id(line: &str) -> String {
        let b = line.as_bytes();
        assert!(b.len() >= 19, "line too short for an fc id: {line}");
        for i in 0..=(b.len() - 19) {
            if &b[i..i + 3] == b"fc-" && b[i + 3..i + 19].iter().all(|c| c.is_ascii_hexdigit()) {
                return line[i..i + 19].to_string();
            }
        }
        panic!("no fc-<16hex> id in line: {line}");
    }

    #[test]
    fn sse_event_framing() {
        assert_eq!(
            sse_event("response.created", "{\"a\":1}"),
            "event: response.created\ndata: {\"a\":1}\n\n"
        );
    }

    #[test]
    fn message_item_json_bytes() {
        let parts = vec![
            r#"{"type":"reasoning_text","text":"r"}"#.to_string(),
            r#"{"type":"output_text","text":"t"}"#.to_string(),
        ];
        assert_eq!(
            message_item_json("msg-y", &parts),
            r#"{"type":"message","id":"msg-y","role":"assistant","content":[{"type":"reasoning_text","text":"r"},{"type":"output_text","text":"t"}]}"#
        );
        assert_eq!(
            message_item_json("msg-y", &[]),
            r#"{"type":"message","id":"msg-y","role":"assistant","content":[]}"#
        );
    }

    #[test]
    fn function_call_item_json_bytes() {
        assert_eq!(
            function_call_item_json("fc-1", "call_0", "get_weather", r#"{"city": "Paris"}"#),
            r#"{"type":"function_call","id":"fc-1","call_id":"call_0","name":"get_weather","arguments":"{\"city\": \"Paris\"}"}"#
        );
    }

    #[test]
    fn response_json_plain_bytes() {
        let resp = ApiResponse {
            prompt_tokens: 5,
            completion_tokens: 7,
            reasoning: String::new(),
            text: "Hello!".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        };
        assert_eq!(
            response_json("resp-0000000000000001", "msg-0000000000000002", "test-model", &resp),
            r#"{"id":"resp-0000000000000001","object":"response","status":"completed","model":"test-model","output":[{"type":"message","id":"msg-0000000000000002","role":"assistant","content":[{"type":"output_text","text":"Hello!"}]}],"usage":{"input_tokens":5,"output_tokens":7,"total_tokens":12},"finish_reason":"stop"}"#
        );
    }

    #[test]
    fn response_json_structure_and_call_id_synthesis() {
        // Tool calls present + empty text -> output_text omitted, message
        // content carries reasoning only; fc ids are fc-<16hex>, call_ids
        // call_<n> in order. (Byte-exactness lives in the item builders;
        // composition is pinned structurally + by the SSE sequences.)
        let resp = ApiResponse {
            prompt_tokens: 3,
            completion_tokens: 9,
            reasoning: "think".to_string(),
            text: String::new(),
            tool_calls: vec![ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city": "Paris"}"#.to_string(),
            }],
            finish_reason: FinishReason::ToolCalls,
        };
        let json = response_json("resp-x", "msg-y", "test-model", &resp);
        let v = json::parse(&json).expect("valid JSON");
        assert_eq!(v.get("id").and_then(|i| i.as_str()), Some("resp-x"));
        assert_eq!(v.get("object").and_then(|o| o.as_str()), Some("response"));
        assert_eq!(v.get("status").and_then(|s| s.as_str()), Some("completed"));
        assert_eq!(v.get("model").and_then(|m| m.as_str()), Some("test-model"));
        let out = v.get("output").and_then(|o| o.as_arr()).expect("output array");
        assert_eq!(out.len(), 2);
        // Message item: reasoning part only (text empty + tool calls).
        let msg = &out[0];
        assert_eq!(msg.get("type").and_then(|t| t.as_str()), Some("message"));
        assert_eq!(msg.get("id").and_then(|i| i.as_str()), Some("msg-y"));
        let content = msg.get("content").and_then(|c| c.as_arr()).expect("content");
        assert_eq!(content.len(), 1);
        assert_eq!(content[0].get("type").and_then(|t| t.as_str()), Some("reasoning_text"));
        assert_eq!(content[0].get("text").and_then(|t| t.as_str()), Some("think"));
        // function_call item.
        let fc = &out[1];
        assert_eq!(fc.get("type").and_then(|t| t.as_str()), Some("function_call"));
        let id = fc.get("id").and_then(|i| i.as_str()).expect("fc id");
        assert!(id.starts_with("fc-") && id.len() == 19, "{id}");
        assert!(id[3..].chars().all(|c| c.is_ascii_hexdigit()), "{id}");
        assert_eq!(fc.get("call_id").and_then(|c| c.as_str()), Some("call_0"));
        assert_eq!(fc.get("name").and_then(|n| n.as_str()), Some("get_weather"));
        assert_eq!(fc.get("arguments").and_then(|a| a.as_str()), Some(r#"{"city": "Paris"}"#));
        // usage + finish_reason.
        let usage = v.get("usage").expect("usage");
        assert_eq!(usage.get("input_tokens").and_then(|u| u.as_i64()), Some(3));
        assert_eq!(usage.get("output_tokens").and_then(|u| u.as_i64()), Some(9));
        assert_eq!(usage.get("total_tokens").and_then(|u| u.as_i64()), Some(12));
        assert_eq!(v.get("finish_reason").and_then(|f| f.as_str()), Some("tool_calls"));
    }

    #[test]
    fn response_json_length_finish() {
        let resp = ApiResponse {
            prompt_tokens: 1,
            completion_tokens: 2,
            reasoning: String::new(),
            text: "partial".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Length,
        };
        let json = response_json("r", "m", "test-model", &resp);
        assert!(json.contains(r#""finish_reason":"length""#), "{json}");
        assert!(!json.contains("reasoning_text"), "{json}");
    }

    #[test]
    fn id_synthesis_shapes() {
        let rid = new_id("resp");
        assert!(rid.starts_with("resp-") && rid.len() == 21, "{rid}");
        let mid = format!("msg-{}", id_hex());
        assert!(mid.starts_with("msg-") && mid.len() == 20, "{mid}");
        let fid = format!("fc-{}", id_hex());
        assert!(fid.starts_with("fc-") && fid.len() == 19, "{fid}");
        assert!(fid[3..].chars().all(|c| c.is_ascii_hexdigit()), "{fid}");
        // Anthropic's underscore prefixes compose id_hex directly (task 5
        // second module; pinned here because the scheme lives in openai_chat).
        let amsg = format!("msg_{}", id_hex());
        assert!(amsg.starts_with("msg_") && amsg.len() == 20, "{amsg}");
        let toolu = format!("toolu_{}", id_hex());
        assert!(toolu.starts_with("toolu_") && toolu.len() == 22, "{toolu}");
    }

    /// Plain text: created/in_progress -> message item -> one text part
    /// (added, deltas, done, part done) -> item done -> completed.
    #[test]
    fn sse_sequence_plain_text() {
        let mut s = ResponsesStreamer::new("resp-x".to_string(), "msg-y".to_string(), "test-model".to_string());
        let mut ev = s.start();
        ev.extend(s.feed(&StreamPiece::ContentDelta("Hi".to_string())));
        ev.extend(s.feed(&StreamPiece::ContentDelta("!".to_string())));
        ev.extend(s.finish(Some(&ApiResponse {
            prompt_tokens: 2,
            completion_tokens: 3,
            reasoning: String::new(),
            text: "Hi!".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        })));
        assert_eq!(
            ev,
            vec![
                "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"test-model\",\"output\":[]}}\n\n",
                "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"test-model\",\"output\":[]}}\n\n",
                "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[]}}\n\n",
                "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n",
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hi\"}\n\n",
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"delta\":\"!\"}\n\n",
                "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"text\":\"Hi!\"}\n\n",
                "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"Hi!\"}}\n\n",
                "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hi!\"}]}}\n\n",
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"test-model\",\"output\":[{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hi!\"}]}],\"usage\":{\"input_tokens\":2,\"output_tokens\":3,\"total_tokens\":5},\"finish_reason\":\"stop\"}}\n\n",
            ]
        );
    }

    /// Reasoning streams as its own content part (index 0) with the
    /// reasoning_text lifecycle; the text part follows at index 1.
    #[test]
    fn sse_sequence_reasoning_then_text() {
        let mut s = ResponsesStreamer::new("resp-x".to_string(), "msg-y".to_string(), "test-model".to_string());
        let mut ev = s.start();
        ev.extend(s.feed(&StreamPiece::ReasoningDelta("Hmm".to_string())));
        ev.extend(s.feed(&StreamPiece::ReasoningDelta("ing".to_string())));
        ev.extend(s.feed(&StreamPiece::ContentDelta("ok".to_string())));
        ev.extend(s.finish(Some(&ApiResponse {
            prompt_tokens: 4,
            completion_tokens: 5,
            reasoning: "Hmming".to_string(),
            text: "ok".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        })));
        assert_eq!(
            ev,
            vec![
                "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"test-model\",\"output\":[]}}\n\n",
                "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"test-model\",\"output\":[]}}\n\n",
                "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[]}}\n\n",
                "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"reasoning_text\",\"text\":\"\"}}\n\n",
                "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hmm\"}\n\n",
                "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"delta\":\"ing\"}\n\n",
                "event: response.reasoning_text.done\ndata: {\"type\":\"response.reasoning_text.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"text\":\"Hmming\"}\n\n",
                "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"reasoning_text\",\"text\":\"Hmming\"}}\n\n",
                "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":1,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n",
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":1,\"delta\":\"ok\"}\n\n",
                "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":1,\"text\":\"ok\"}\n\n",
                "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":1,\"part\":{\"type\":\"output_text\",\"text\":\"ok\"}}\n\n",
                "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"Hmming\"},{\"type\":\"output_text\",\"text\":\"ok\"}]}}\n\n",
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"test-model\",\"output\":[{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"Hmming\"},{\"type\":\"output_text\",\"text\":\"ok\"}]}],\"usage\":{\"input_tokens\":4,\"output_tokens\":5,\"total_tokens\":9},\"finish_reason\":\"stop\"}}\n\n",
            ]
        );
    }

    /// Text then one tool call: the text part closes at the call's Begin;
    /// the call is its own output item (added -> args delta+done (single
    /// delta at block close) -> item done with name filled); the message
    /// item closes last, completed lists message first then the call.
    #[test]
    fn sse_sequence_with_tool_calls() {
        let mut s = ResponsesStreamer::new("resp-x".to_string(), "msg-y".to_string(), "test-model".to_string());
        let mut ev = s.start();
        ev.extend(s.feed(&StreamPiece::ContentDelta("A".to_string())));
        ev.extend(s.feed(&StreamPiece::ToolCallBegin(0)));
        ev.extend(s.feed(&StreamPiece::ToolCallName("get_weather".to_string())));
        ev.extend(s.feed(&StreamPiece::ToolCallArgs(r#"{"city": "Paris"}"#.to_string())));
        ev.extend(s.feed(&StreamPiece::ToolCallEnd(0)));
        ev.extend(s.finish(Some(&ApiResponse {
            prompt_tokens: 1,
            completion_tokens: 6,
            reasoning: String::new(),
            text: "A".to_string(),
            tool_calls: vec![ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city": "Paris"}"#.to_string(),
            }],
            finish_reason: FinishReason::ToolCalls,
        })));
        // The synthesized fc id (runtime entropy) — reuse it in the pin.
        let added = ev[7].clone();
        let f = first_fc_id(&added);
        assert!(added.contains(r#""name":""#), "added item carries empty name: {added}");
        let args = r#"{"city": "Paris"}"#;
        let args_j = format!(r#""{}""#, args.replace('"', "\\\""));
        assert_eq!(
            ev,
            vec![
                "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"test-model\",\"output\":[]}}\n\n".to_string(),
                "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"test-model\",\"output\":[]}}\n\n".to_string(),
                "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[]}}\n\n".to_string(),
                "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n".to_string(),
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"delta\":\"A\"}\n\n".to_string(),
                "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"text\":\"A\"}\n\n".to_string(),
                "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg-y\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"A\"}}\n\n".to_string(),
                format!("event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{{\"type\":\"function_call\",\"id\":\"{f}\",\"call_id\":\"call_0\",\"name\":\"\",\"arguments\":\"\"}}}}\n\n"),
                format!("event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"{f}\",\"output_index\":1,\"delta\":{args_j}}}\n\n"),
                format!("event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"{f}\",\"output_index\":1,\"arguments\":{args_j}}}\n\n"),
                format!("event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{{\"type\":\"function_call\",\"id\":\"{f}\",\"call_id\":\"call_0\",\"name\":\"get_weather\",\"arguments\":{args_j}}}}}\n\n"),
                "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"A\"}]}}\n\n".to_string(),
                format!("event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp-x\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"test-model\",\"output\":[{{\"type\":\"message\",\"id\":\"msg-y\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"A\"}}]}},{{\"type\":\"function_call\",\"id\":\"{f}\",\"call_id\":\"call_0\",\"name\":\"get_weather\",\"arguments\":{args_j}}}],\"usage\":{{\"input_tokens\":1,\"output_tokens\":6,\"total_tokens\":7}},\"finish_reason\":\"tool_calls\"}}}}\n\n"),
            ]
        );
    }

    /// Mid-stream failure (headers already sent): completed carries
    /// finish_reason null + zero usage (chat-SSE precedent).
    #[test]
    fn sse_finish_none_emits_null_finish_reason() {
        let mut s = ResponsesStreamer::new("resp-x".to_string(), "msg-y".to_string(), "test-model".to_string());
        let mut ev = s.start();
        ev.extend(s.feed(&StreamPiece::ContentDelta("x".to_string())));
        ev.extend(s.finish(None));
        let last = ev.last().expect("completed event");
        assert!(last.starts_with("event: response.completed\n"), "{last}");
        assert!(last.contains(r#""finish_reason":null"#), "{last}");
        assert!(
            last.contains(r#""usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0}"#),
            "{last}"
        );
    }
}
