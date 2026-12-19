//! Anthropic `/v1/messages` wire surface (BareLLM v1.0, todo #59).
//!
//! Request parsing, response serialization, and SSE framing for the
//! Anthropic Messages endpoint. Inference lives in
//! [`crate::api::core::Engine`]; this module translates wire JSON into
//! [`ApiRequest`]s and back.
//!
//! Request surface (pin, task-5 brief):
//! - `model`: any value, ignored — responses echo the served `model_id`.
//! - `max_tokens`: REQUIRED positive int -> 400 when missing/invalid.
//! - `system`: string | `[{type:"text",text}]` -> flattened to ONE
//!   leading System message (any non-text part -> the Task-4 pinned
//!   vision/audio error).
//! - `messages`: roles user/assistant; content string | blocks:
//!   `{type:"text"}`, `{type:"tool_use",id,name,input}` (input object ->
//!   arguments JSON text; consecutive tool_use blocks group into ONE
//!   assistant message), `{type:"tool_result",tool_use_id,content}`
//!   (-> Tool messages; the role message's own text/tool_calls come
//!   first, then one Tool message per tool_result block, in order).
//!   `{type:"image",...}` -> the Task-4 pinned vision/audio error;
//!   other unknown block types -> 400.
//! - `tools`: `[{name,description?,input_schema?}]` (input_schema
//!   serializes to the parameters JSON text; default `{}`).
//! - `tool_choice`: `auto` only (missing/null = auto); `any`/`tool`/
//!   anything else -> 400.
//! - `stop_sequences`: array of strings -> stop (no cap; the pin sets
//!   none).
//! - `temperature`: default 1.0 (Anthropic API default — ruling; the
//!   engine's default seed 0 keeps runs reproducible).
//! - `stream`: bool, default false.
//! - `enable_thinking`: bool, default true; the Anthropic-style
//!   `thinking: {type:"enabled"|"disabled"}` object is also accepted
//!   and WINS when both are present (ruling); other types -> 400.
//! - Auth: `x-api-key` / `anthropic-version` headers are accepted and
//!   ignored (documented — no auth in 1.0; the server reads only
//!   Content-Length anyway).
//! - ALL OTHER top-level fields are ignored silently (chat precedent).
//!
//! Buffered response (pin): `{"id":"msg_<16hex>","type":"message",
//! "role":"assistant","model":<model_id>,"content":[thinking, text,
//! tool_use blocks],"stop_reason":"end_turn"|"tool_use"|"max_tokens",
//! "usage":{"input_tokens","output_tokens"}}` — the thinking block
//! (`{"type":"thinking","thinking":...,"signature":""}`) is omitted when
//! reasoning is empty; the text block is omitted when the text is empty
//! AND tool_use blocks are present; tool_use blocks carry
//! `id: toolu_<16hex>` and `input` = the parsed arguments object
//! (unparseable arguments -> `{}`, ruling).
//!
//! SSE (pin event lines + data): `event: message_start` (message
//! object), `event: content_block_start` (per block: thinking/text/
//! tool_use with index), `event: content_block_delta` (`thinking_delta`
//! / `text_delta` / `input_json_delta` — args single delta at close),
//! `event: content_block_stop`, `event: message_delta` (stop_reason +
//! usage), `event: message_stop`. Tool-use blocks emit their three
//! events atomically at the scanner's block close (Begin/Name/Args/End
//! arrive together — ruling: this keeps the tool NAME on the wire,
//! which content_block_start must carry). message_start usage is
//! zeroes (prompt counts are unknown until generation ends);
//! message_delta carries the final usage (ruling). Mid-stream failure
//! (headers already out): a native `event: error` SSE error event
//! (`type: api_error`), then the stream ends cleanly — no fake
//! message_delta/message_stop. The request is prepared (rendered +
//! tokenized) ONCE BEFORE the SSE 200 headers, so a client error is a
//! real HTTP response instead of a broken stream.
//!
//! Errors (pin): `{"type":"error","error":{"type":"invalid_request_
//! error","message":...}}` (400s); 500s use type `api_error` (ruling).
//!
//! Task 5 reuses `write_error` / `write_json` / `json_string` /
//! `id_hex` from `openai_chat`.

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;

use crate::api::core::{ApiError, ApiRequest, ApiResponse, Engine, FinishReason};
use crate::api::openai_chat::{id_hex, json_string, write_error, write_json, VISION_AUDIO_MSG};
use crate::api::openai_responses::sse_event;
use crate::chat_template::{ChatMessage, Role, StreamPiece, ToolCallMsg, ToolSpec};
use crate::json;

/// A parsed `/v1/messages` request: the core request plus the `stream`
/// flag.
struct ParsedMessages {
    api: ApiRequest,
    stream: bool,
}

/// Parse a `/v1/messages` request body against the pinned surface
/// (module docs). `Err(message)` -> 400 with the Anthropic error shape.
fn parse_messages_request(body: &[u8]) -> Result<ParsedMessages, String> {
    let s =
        std::str::from_utf8(body).map_err(|_| "request body is not valid UTF-8".to_string())?;
    let v = json::parse(s).map_err(|e| format!("request body is not valid JSON: {e}"))?;

    // -- max_tokens (REQUIRED, positive int) ---------------------------------
    let max_tokens = match v.get("max_tokens") {
        None => return Err("max_tokens is required".to_string()),
        Some(json::Json::Num(n)) if *n >= 1.0 && n.fract() == 0.0 => *n as usize,
        Some(_) => return Err("max_tokens must be a positive integer".to_string()),
    };

    // -- system (string | text blocks -> one leading System message) ---------
    let mut messages: Vec<ChatMessage> = Vec::new();
    match v.get("system") {
        None | Some(json::Json::Null) => {}
        Some(json::Json::Str(sys)) => messages.push(ChatMessage {
            role: Role::System,
            content: sys.clone(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }),
        Some(json::Json::Arr(blocks)) => {
            let mut text = String::new();
            for (i, b) in blocks.iter().enumerate() {
                let btype = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if btype != "text" {
                    if btype == "image" {
                        return Err(VISION_AUDIO_MSG.to_string());
                    }
                    return Err(format!("system block {i}: unknown type \"{btype}\""));
                }
                let t = b.get("text").and_then(|t| t.as_str()).ok_or_else(|| {
                    format!("system block {i}: text blocks need a text field")
                })?;
                text.push_str(t);
            }
            messages.push(ChatMessage {
                role: Role::System,
                content: text,
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            });
        }
        Some(_) => {
            return Err("system must be a string or an array of text blocks".to_string())
        }
    }

    // -- messages (required, non-empty) --------------------------------------
    let arr = v
        .get("messages")
        .and_then(|m| m.as_arr())
        .filter(|a| !a.is_empty())
        .ok_or("messages must be a non-empty array of {role, content}")?;
    for (i, m) in arr.iter().enumerate() {
        parse_message(i, m, &mut messages)?;
    }

    // -- tools ({name,description?,input_schema?}) ----------------------------
    let tools = match v.get("tools") {
        None | Some(json::Json::Null) => None,
        Some(json::Json::Arr(arr)) => {
            let mut out = Vec::new();
            for (i, t) in arr.iter().enumerate() {
                let name = t
                    .get("name")
                    .and_then(|n| n.as_str())
                    .ok_or_else(|| format!("tool {i}: missing name"))?;
                let description = t
                    .get("description")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string();
                let parameters = match t.get("input_schema") {
                    None | Some(json::Json::Null) => "{}".to_string(),
                    Some(p) => crate::api::openai_chat::json_text(p),
                };
                out.push(ToolSpec {
                    name: name.to_string(),
                    description,
                    parameters,
                });
            }
            Some(out)
        }
        Some(_) => {
            return Err(
                "tools must be an array of {name,description,input_schema} objects".to_string(),
            )
        }
    };

    // -- tool_choice: auto only (pin) ------------------------------------------
    match v.get("tool_choice") {
        None | Some(json::Json::Null) => {}
        Some(json::Json::Str(c)) if c == "auto" => {}
        Some(_) => return Err("tool_choice must be \"auto\" in 1.0".to_string()),
    }

    // -- stop_sequences (array of strings; no cap — the pin sets none) --------
    let stop = match v.get("stop_sequences") {
        None | Some(json::Json::Null) => Vec::new(),
        Some(json::Json::Arr(arr)) => {
            let mut out = Vec::new();
            for (i, s) in arr.iter().enumerate() {
                match s {
                    json::Json::Str(s) => out.push(s.clone()),
                    _ => return Err(format!("stop_sequences {i} must be a string")),
                }
            }
            out
        }
        Some(_) => return Err("stop_sequences must be an array of strings".to_string()),
    };

    // -- scalars ---------------------------------------------------------------
    let temperature = match v.get("temperature") {
        None | Some(json::Json::Null) => 1.0, // Anthropic API default (ruling)
        Some(json::Json::Num(n)) => *n as f32,
        Some(_) => return Err("temperature must be a number".to_string()),
    };
    let stream = match v.get("stream") {
        None | Some(json::Json::Null) => false,
        Some(json::Json::Bool(b)) => *b,
        Some(_) => return Err("stream must be a boolean".to_string()),
    };
    // thinking object WINS over enable_thinking when present (ruling).
    let enable_thinking = match v.get("thinking") {
        Some(json::Json::Obj(_)) => match v
            .get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(|t| t.as_str())
        {
            Some("enabled") => true,
            Some("disabled") => false,
            Some(other) => {
                return Err(format!(
                    "thinking.type must be \"enabled\" or \"disabled\" (got \"{other}\")"
                ))
            }
            None => return Err("thinking object needs a type field".to_string()),
        },
        _ => match v.get("enable_thinking") {
            None | Some(json::Json::Null) => true,
            Some(json::Json::Bool(b)) => *b,
            Some(_) => return Err("enable_thinking must be a boolean".to_string()),
        },
    };

    Ok(ParsedMessages {
        api: ApiRequest {
            messages,
            tools,
            max_tokens,
            temperature,
            seed: 0, // no seed in the Anthropic surface (pin)
            stop,
            enable_thinking,
            raw_prompt: false, // anthropic path: template rendering (pin)
        },
        stream,
    })
}

/// One `messages` entry: role (user/assistant) + content (string |
/// blocks). Text blocks concatenate into the message content;
/// tool_use blocks become tool_calls (grouped into the ONE message);
/// tool_result blocks each become a Tool message. The role message
/// (when it has text or calls) is emitted first, then the Tool
/// messages in block order (ruling — keeps assistant(tool_calls) ->
/// tool(...) template ordering).
fn parse_message(i: usize, m: &json::Json, out: &mut Vec<ChatMessage>) -> Result<(), String> {
    let role = m
        .get("role")
        .and_then(|r| r.as_str())
        .ok_or_else(|| format!("message {i}: role must be user or assistant"))?;
    let role = match role {
        "user" => Role::User,
        "assistant" => Role::Assistant,
        other => {
            return Err(format!(
                "message {i}: role must be user or assistant (got \"{other}\")"
            ))
        }
    };

    let mut text = String::new();
    let mut calls: Vec<ToolCallMsg> = Vec::new();
    let mut tool_msgs: Vec<ChatMessage> = Vec::new();

    match m.get("content") {
        None => {}
        Some(json::Json::Str(s)) => text = s.clone(),
        Some(json::Json::Arr(blocks)) => {
            for (j, b) in blocks.iter().enumerate() {
                let btype = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match btype {
                    "text" => {
                        let t = b.get("text").and_then(|t| t.as_str()).ok_or_else(|| {
                            format!("message {i} block {j}: text blocks need a text field")
                        })?;
                        text.push_str(t);
                    }
                    "tool_use" => {
                        let id = b.get("id").and_then(|x| x.as_str()).ok_or_else(|| {
                            format!("message {i} block {j}: tool_use needs an id")
                        })?;
                        let name = b.get("name").and_then(|x| x.as_str()).ok_or_else(|| {
                            format!("message {i} block {j}: tool_use needs a name")
                        })?;
                        let arguments = match b.get("input") {
                            None | Some(json::Json::Null) => "{}".to_string(),
                            Some(inp) => {
                                if !matches!(inp, json::Json::Obj(_)) {
                                    return Err(format!(
                                        "message {i} block {j}: tool_use input must be an object"
                                    ));
                                }
                                crate::api::openai_chat::json_text(inp)
                            }
                        };
                        calls.push(ToolCallMsg {
                            id: id.to_string(),
                            name: name.to_string(),
                            arguments,
                        });
                    }
                    "tool_result" => {
                        let tid = b
                            .get("tool_use_id")
                            .and_then(|x| x.as_str())
                            .ok_or_else(|| {
                                format!(
                                    "message {i} block {j}: tool_result needs a tool_use_id"
                                )
                            })?;
                        let content = match b.get("content") {
                            None | Some(json::Json::Null) => String::new(),
                            Some(json::Json::Str(s)) => s.clone(),
                            Some(json::Json::Arr(parts)) => {
                                let mut ptext = String::new();
                                for (k, p) in parts.iter().enumerate() {
                                    let ptype =
                                        p.get("type").and_then(|t| t.as_str()).unwrap_or("");
                                    if ptype != "text" {
                                        if ptype == "image" {
                                            return Err(VISION_AUDIO_MSG.to_string());
                                        }
                                        return Err(format!(
                                            "message {i} block {j} part {k}: unknown type \"{ptype}\""
                                        ));
                                    }
                                    let t = p.get("text").and_then(|t| t.as_str()).ok_or_else(
                                        || {
                                            format!(
                                                "message {i} block {j} part {k}: needs a text field"
                                            )
                                        },
                                    )?;
                                    ptext.push_str(t);
                                }
                                ptext
                            }
                            Some(_) => {
                                return Err(format!(
                                    "message {i} block {j}: tool_result content must be a string or text blocks"
                                ))
                            }
                        };
                        tool_msgs.push(ChatMessage {
                            role: Role::Tool,
                            content,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(tid.to_string()),
                            reasoning_content: None,
                        });
                    }
                    "image" => return Err(VISION_AUDIO_MSG.to_string()),
                    other => {
                        return Err(format!(
                            "message {i} block {j}: unknown content block type \"{other}\""
                        ))
                    }
                }
            }
        }
        Some(_) => {
            return Err(format!(
                "message {i}: content must be a string or an array of blocks"
            ))
        }
    }

    // Role message first (when it has text or calls), then Tool messages.
    if !text.is_empty() || !calls.is_empty() {
        out.push(ChatMessage {
            role,
            content: text,
            tool_calls: calls,
            tool_call_id: None,
            reasoning_content: None,
        });
    }
    out.extend(tool_msgs);
    Ok(())
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

/// Anthropic error body (pin): `{"type":"error","error":{"type":...,"message":...}}`.
/// 400s use `invalid_request_error`; 500s use `api_error` (ruling).
fn anthropic_error_body(message: &str, error_type: &str) -> String {
    format!(
        r#"{{"type":"error","error":{{"type":{},"message":{}}}}}"#,
        json_string(error_type),
        json_string(message)
    )
}

/// Map an engine error to its HTTP status + Anthropic error body: client-
/// side [`ApiError::Config`] (prompt past the context window, template
/// failure, empty tokenization) -> 400 `invalid_request_error`;
/// server-side [`ApiError::Decode`] -> 500 `api_error`.
fn anthropic_api_error(err: &ApiError) -> (u16, String) {
    match err {
        ApiError::Config(msg) => (400, anthropic_error_body(msg, "invalid_request_error")),
        ApiError::Decode(msg) => (500, anthropic_error_body(msg, "api_error")),
    }
}

/// Native Anthropic mid-stream SSE error event (headers already out):
/// `event: error` with the Anthropic error payload shape — the terminal
/// event when generation fails after the stream opened (NO fake
/// message_delta/message_stop follows).
fn anthropic_error_event(message: &str) -> String {
    sse_event(
        "error",
        &format!(
            r#"{{"type":"error","error":{{"type":"api_error","message":{}}}}}"#,
            json_string(message)
        ),
    )
}

/// `stop_reason` wire string for a [`FinishReason`] (pin).
fn stop_reason_str(finish: FinishReason) -> &'static str {
    match finish {
        FinishReason::Stop => "end_turn",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Length => "max_tokens",
    }
}

/// Usage object (Anthropic: input_tokens/output_tokens — no total).
fn usage_json(resp: &ApiResponse) -> String {
    format!(
        r#"{{"input_tokens":{},"output_tokens":{}}}"#,
        resp.prompt_tokens, resp.completion_tokens
    )
}

/// Zero usage (graceful close after a mid-stream failure; counts unknown).
fn zero_usage_json() -> String {
    r#"{"input_tokens":0,"output_tokens":0}"#.to_string()
}

/// `{"type":"thinking","thinking":...,"signature":""}` block.
fn thinking_block_json(thinking: &str) -> String {
    format!(
        r#"{{"type":"thinking","thinking":{},"signature":""}}"#,
        json_string(thinking)
    )
}

/// `{"type":"text","text":...}` block.
fn text_block_json(text: &str) -> String {
    format!(r#"{{"type":"text","text":{}}}"#, json_string(text))
}

/// tool_use `input` = the parsed arguments object; unparseable (or
/// non-object) arguments degrade to `{}` (ruling — never 500 on a
/// model's malformed arguments).
fn tool_use_input_json(arguments: &str) -> String {
    match json::parse(arguments) {
        Ok(v @ json::Json::Obj(_)) => crate::api::openai_chat::json_text(&v),
        _ => "{}".to_string(),
    }
}

/// `{"type":"tool_use","id":...,"name":...,"input":...}` block.
fn tool_use_block_json(id: &str, name: &str, arguments: &str) -> String {
    format!(
        r#"{{"type":"tool_use","id":{},"name":{},"input":{}}}"#,
        json_string(id),
        json_string(name),
        tool_use_input_json(arguments)
    )
}

/// Buffered `/v1/messages` body (pin). `msg_id` is injected for
/// byte-level tests; tool_use ids synthesize `toolu_<16hex>` per call.
/// Block order (pin): thinking (omitted when reasoning empty), text
/// (omitted when the text is empty AND tool_use present), tool_use
/// blocks in call order.
fn message_json(msg_id: &str, model: &str, resp: &ApiResponse) -> String {
    let mut blocks: Vec<String> = Vec::new();
    if !resp.reasoning.is_empty() {
        blocks.push(thinking_block_json(&resp.reasoning));
    }
    if !resp.text.is_empty() || resp.tool_calls.is_empty() {
        blocks.push(text_block_json(&resp.text));
    }
    for c in &resp.tool_calls {
        blocks.push(tool_use_block_json(
            &format!("toolu_{}", id_hex()),
            &c.name,
            &c.arguments,
        ));
    }
    format!(
        r#"{{"id":{},"type":"message","role":"assistant","model":{},"content":[{}],"stop_reason":{},"usage":{}}}"#,
        json_string(msg_id),
        json_string(model),
        blocks.join(","),
        json_string(stop_reason_str(resp.finish_reason)),
        usage_json(resp)
    )
}

// ---------------------------------------------------------------------------
// SSE streamer (stateful piece -> event-line mapper)
// ---------------------------------------------------------------------------

/// A tool_use block pending at Begin: name + args assemble across
/// pieces; the three block events fire atomically at End (ruling: the
/// tool NAME must be on the wire in content_block_start, and the Task
/// 1 scanner delivers Begin/Name/Args/End together at block close).
struct PendingCall {
    name: String,
    args: String,
}

/// Stateful mapper: a [`StreamPiece`] stream + the final [`ApiResponse`]
/// become the pinned Anthropic SSE event lines (module docs).
struct AnthropicStreamer {
    msg_id: String,
    model: String,
    next_index: usize,
    open_thinking: Option<usize>,
    open_text: Option<usize>,
    pending_call: Option<PendingCall>,
}

impl AnthropicStreamer {
    fn new(msg_id: String, model: String) -> Self {
        Self {
            msg_id,
            model,
            next_index: 0,
            open_thinking: None,
            open_text: None,
            pending_call: None,
        }
    }

    /// The `message_start` event (usage zeroes — prompt counts are
    /// unknown until generation ends; ruling).
    fn start(&self) -> Vec<String> {
        let msg = format!(
            r#"{{"id":{},"type":"message","role":"assistant","model":{},"content":[],"stop_reason":null,"usage":{}}}"#,
            json_string(&self.msg_id),
            json_string(&self.model),
            zero_usage_json()
        );
        vec![sse_event(
            "message_start",
            &format!(r#"{{"type":"message_start","message":{msg}}}"#),
        )]
    }

    /// Events produced by one streamed piece.
    fn feed(&mut self, piece: &StreamPiece) -> Vec<String> {
        match piece {
            StreamPiece::ReasoningDelta(s) => self.on_reasoning(s),
            StreamPiece::ContentDelta(s) => self.on_content(s),
            StreamPiece::ToolCallBegin(_) => self.on_call_begin(),
            StreamPiece::ToolCallName(n) => {
                if let Some(c) = self.pending_call.as_mut() {
                    c.name = n.clone();
                }
                Vec::new()
            }
            StreamPiece::ToolCallArgs(a) => {
                if let Some(c) = self.pending_call.as_mut() {
                    c.args.push_str(a);
                }
                Vec::new()
            }
            StreamPiece::ToolCallEnd(_) => self.on_call_end(),
        }
    }

    /// content_block_start + index bookkeeping. Returns (index, event).
    fn open_block(&mut self, content_block: &str) -> (usize, String) {
        let index = self.next_index;
        self.next_index += 1;
        (
            index,
            sse_event(
                "content_block_start",
                &format!(
                    r#"{{"type":"content_block_start","index":{},"content_block":{}}}"#,
                    index, content_block
                ),
            ),
        )
    }

    fn stop_block(&self, index: usize) -> String {
        sse_event(
            "content_block_stop",
            &format!(r#"{{"type":"content_block_stop","index":{}}}"#, index),
        )
    }

    fn on_reasoning(&mut self, s: &str) -> Vec<String> {
        let mut out = Vec::new();
        if self.open_thinking.is_none() {
            // A text block cannot precede thinking (scanner order);
            // close one defensively if open anyway.
            if let Some(i) = self.open_text.take() {
                out.push(self.stop_block(i));
            }
            let (idx, ev) =
                self.open_block(r#"{"type":"thinking","thinking":"","signature":""}"#);
            self.open_thinking = Some(idx);
            out.push(ev);
        }
        let idx = self.open_thinking.expect("thinking block open");
        out.push(sse_event(
            "content_block_delta",
            &format!(
                r#"{{"type":"content_block_delta","index":{},"delta":{{"type":"thinking_delta","thinking":{}}}}}"#,
                idx,
                json_string(s)
            ),
        ));
        out
    }

    fn on_content(&mut self, s: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(i) = self.open_thinking.take() {
            out.push(self.stop_block(i));
        }
        if self.open_text.is_none() {
            let (idx, ev) = self.open_block(r#"{"type":"text","text":""}"#);
            self.open_text = Some(idx);
            out.push(ev);
        }
        let idx = self.open_text.expect("text block open");
        out.push(sse_event(
            "content_block_delta",
            &format!(
                r#"{{"type":"content_block_delta","index":{},"delta":{{"type":"text_delta","text":{}}}}}"#,
                idx,
                json_string(s)
            ),
        ));
        out
    }

    fn on_call_begin(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(i) = self.open_thinking.take() {
            out.push(self.stop_block(i));
        }
        if let Some(i) = self.open_text.take() {
            out.push(self.stop_block(i));
        }
        // The tool_use block's events fire atomically at End (ruling).
        self.pending_call = Some(PendingCall {
            name: String::new(),
            args: String::new(),
        });
        out
    }

    fn on_call_end(&mut self) -> Vec<String> {
        let Some(c) = self.pending_call.take() else {
            return Vec::new(); // defensive: scanner always pairs end with begin
        };
        let id = format!("toolu_{}", id_hex());
        let mut out = Vec::new();
        let (idx, ev) = self.open_block(&format!(
            r#"{{"type":"tool_use","id":{},"name":{},"input":{{}}}}"#,
            json_string(&id),
            json_string(&c.name)
        ));
        out.push(ev);
        // input_json_delta: ONE delta with the assembled arguments
        // (Task 1 scanner contract: Args arrives once at block close).
        out.push(sse_event(
            "content_block_delta",
            &format!(
                r#"{{"type":"content_block_delta","index":{},"delta":{{"type":"input_json_delta","partial_json":{}}}}}"#,
                idx,
                json_string(&c.args)
            ),
        ));
        out.push(self.stop_block(idx));
        out
    }

    /// `message_delta` (stop_reason + usage) + `message_stop`. `None`
    /// resp: end_turn + zero usage — graceful close. (Handlers no longer
    /// take this path — a mid-stream failure emits the native
    /// `event: error` SSE event and ends the stream instead; the None
    /// arm stays pinned by the streamer unit test as a defensive close.)
    fn finish(&mut self, resp: Option<&ApiResponse>) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(i) = self.open_thinking.take() {
            out.push(self.stop_block(i));
        }
        if let Some(i) = self.open_text.take() {
            out.push(self.stop_block(i));
        }
        let (stop_reason, usage) = match resp {
            Some(r) => (stop_reason_str(r.finish_reason), usage_json(r)),
            None => ("end_turn", zero_usage_json()),
        };
        out.push(sse_event(
            "message_delta",
            &format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":{}}},"usage":{}}}"#,
                json_string(stop_reason),
                usage
            ),
        ));
        out.push(sse_event("message_stop", r#"{"type":"message_stop"}"#));
        out
    }
}

// ---------------------------------------------------------------------------
// Handlers (wired into server.rs routing)
// ---------------------------------------------------------------------------

/// `POST /v1/messages` — parse, then buffered or SSE response.
pub fn handle_messages(
    stream: &mut TcpStream,
    engine: &Arc<Engine>,
    body: &[u8],
) -> std::io::Result<()> {
    let parsed = match parse_messages_request(body) {
        Ok(p) => p,
        Err(e) => {
            return write_error(stream, 400, &anthropic_error_body(&e, "invalid_request_error"))
        }
    };
    if parsed.stream {
        stream_messages_sse(stream, engine, &parsed.api)
    } else {
        match engine.generate(&parsed.api) {
            Ok(resp) => {
                let json = message_json(&format!("msg_{}", id_hex()), &engine.model_id, &resp);
                write_json(stream, 200, &json)
            }
            Err(e) => {
                crate::status_log::status(&format!(
                    "barellm serve: anthropic generation failed: {e}"
                ));
                let (status, body) = anthropic_api_error(&e);
                write_error(stream, status, &body)
            }
        }
    }
}

/// Stream a messages request as Server-Sent Events (Anthropic event
/// framing; see module docs). The request is prepared (rendered +
/// tokenized) ONCE before the SSE 200 headers go out — a client error
/// becomes a real HTTP response instead of a broken stream — then the
/// streamer's event lines follow; a mid-stream failure logs and emits a
/// native `event: error` SSE error event, ending the stream cleanly
/// (no fake message_delta/message_stop).
fn stream_messages_sse(
    stream: &mut TcpStream,
    engine: &Engine,
    req: &ApiRequest,
) -> std::io::Result<()> {
    // Prepare + tokenize BEFORE any 200 headers go out.
    let prompt_ids = match engine.prepare(req) {
        Ok(ids) => ids,
        Err(e) => {
            let (status, body) = anthropic_api_error(&e);
            return write_error(stream, status, &body);
        }
    };

    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;

    let mut streamer =
        AnthropicStreamer::new(format!("msg_{}", id_hex()), engine.model_id.clone());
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
            // Headers are already out — log and emit a native Anthropic
            // SSE error event, then end the stream cleanly (NO fake
            // message_delta + message_stop).
            crate::status_log::status(&format!("barellm serve: anthropic stream failed: {e}"));
            let err_ev = anthropic_error_event(&e.to_string());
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
    use crate::api::openai_chat::id_hex;
    use crate::chat_template::ParsedToolCall;

    #[test]
    fn anthropic_api_error_maps_config_to_400_and_decode_to_500() {
        let (status, body) = anthropic_api_error(&ApiError::Config("boom".to_string()));
        assert_eq!(status, 400);
        assert_eq!(
            body,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"boom"}}"#
        );
        let (status, body) = anthropic_api_error(&ApiError::Decode("kaboom".to_string()));
        assert_eq!(status, 500);
        assert_eq!(
            body,
            r#"{"type":"error","error":{"type":"api_error","message":"kaboom"}}"#
        );
    }

    #[test]
    fn anthropic_error_event_pinned_shape() {
        // event: error + the native Anthropic error payload, message
        // JSON-escaped (newline + quote round-trip).
        assert_eq!(
            anthropic_error_event("kaboom\n\"x\""),
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"kaboom\\n\\\"x\\\"\"}}\n\n"
        );
    }

    /// Shorthand: parse a body, expect success, return the ParsedMessages.
    fn ok(body: &str) -> ParsedMessages {
        parse_messages_request(body.as_bytes()).unwrap_or_else(|e| {
            panic!("expected parse success, got Err({e}) for {body}")
        })
    }

    /// Shorthand: parse a body, expect the exact error message.
    fn err(body: &str) -> String {
        match parse_messages_request(body.as_bytes()) {
            Ok(_) => panic!("expected parse failure for {body}"),
            Err(e) => e,
        }
    }

    #[test]
    fn parse_minimal_request_defaults() {
        let r = ok(
            r#"{"model":"claude-x","max_tokens":64,
                "messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].role, Role::User);
        assert_eq!(r.api.messages[0].content, "hi");
        assert_eq!(r.api.max_tokens, 64);
        assert!((r.api.temperature - 1.0).abs() < 1e-6); // Anthropic default (ruling)
        assert_eq!(r.api.seed, 0);
        assert!(r.api.stop.is_empty());
        assert!(r.api.tools.is_none());
        assert!(r.api.enable_thinking); // default
        assert!(!r.api.raw_prompt); // template rendering (pin)
        assert!(!r.stream);
    }

    #[test]
    fn parse_max_tokens_required() {
        assert!(err(r#"{"messages":[{"role":"user","content":"hi"}]}"#).contains("max_tokens"));
        let base = r#"{"messages":[{"role":"user","content":"hi"}]"#;
        assert!(err(&format!(r#"{{"max_tokens":0,{}}}"#, &base[1..])).contains("max_tokens"));
        assert!(err(&format!(r#"{{"max_tokens":"lots",{}}}"#, &base[1..])).contains("max_tokens"));
    }

    #[test]
    fn parse_system_string_and_blocks() {
        let r = ok(
            r#"{"max_tokens":8,"system":"be brief",
                "messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(r.api.messages.len(), 2);
        assert_eq!(r.api.messages[0].role, Role::System);
        assert_eq!(r.api.messages[0].content, "be brief");

        let r = ok(
            r#"{"max_tokens":8,"system":[{"type":"text","text":"a "},
                {"type":"text","text":"b"}],
                "messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(r.api.messages[0].role, Role::System);
        assert_eq!(r.api.messages[0].content, "a b");

        // missing/null system -> no System message
        let r = ok(r#"{"max_tokens":8,"system":null,
            "messages":[{"role":"user","content":"hi"}]}"#);
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].role, Role::User);
    }

    #[test]
    fn parse_system_image_block_is_pinned_error() {
        let e = err(
            r#"{"max_tokens":8,"system":[{"type":"image","source":{}}],
                "messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(e, VISION_AUDIO_MSG);
    }

    #[test]
    fn parse_message_content_string_and_text_blocks() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[
                {"role":"user","content":"u"},
                {"role":"assistant","content":[{"type":"text","text":"he"},
                    {"type":"text","text":"llo"}]}]}"#,
        );
        assert_eq!(r.api.messages[0].role, Role::User);
        assert_eq!(r.api.messages[0].content, "u");
        assert_eq!(r.api.messages[1].role, Role::Assistant);
        assert_eq!(r.api.messages[1].content, "hello");
    }

    #[test]
    fn parse_tool_use_blocks_group_into_one_assistant_message() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"tu_1","name":"get_weather",
                     "input":{"city":"Paris"}},
                    {"type":"tool_use","id":"tu_2","name":"get_time",
                     "input":{}}]}]}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Assistant);
        assert_eq!(m.content, ""); // tool_use blocks carry no text
        assert_eq!(m.tool_calls.len(), 2);
        assert_eq!(m.tool_calls[0].id, "tu_1");
        assert_eq!(m.tool_calls[0].name, "get_weather");
        assert_eq!(m.tool_calls[0].arguments, r#"{"city": "Paris"}"#);
        assert_eq!(m.tool_calls[1].id, "tu_2");
        assert_eq!(m.tool_calls[1].arguments, "{}");
    }

    #[test]
    fn parse_tool_result_blocks_become_tool_messages() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"tu_1","content":"sunny"},
                    {"type":"tool_result","tool_use_id":"tu_2","content":[
                        {"type":"text","text":"3pm"}]}]}]}"#,
        );
        assert_eq!(r.api.messages.len(), 2);
        assert_eq!(r.api.messages[0].role, Role::Tool);
        assert_eq!(r.api.messages[0].content, "sunny");
        assert_eq!(r.api.messages[0].tool_call_id.as_deref(), Some("tu_1"));
        assert_eq!(r.api.messages[1].role, Role::Tool);
        assert_eq!(r.api.messages[1].content, "3pm");
        assert_eq!(r.api.messages[1].tool_call_id.as_deref(), Some("tu_2"));
    }

    #[test]
    fn parse_mixed_text_and_tool_result_ordering() {
        // Role message (text) first, then one Tool message per
        // tool_result block, in order (ruling).
        let r = ok(
            r#"{"max_tokens":8,"messages":[
                {"role":"user","content":[
                    {"type":"text","text":"thanks "},
                    {"type":"text","text":"again"},
                    {"type":"tool_result","tool_use_id":"tu_1","content":"ok"}]}]}"#,
        );
        assert_eq!(r.api.messages.len(), 2);
        assert_eq!(r.api.messages[0].role, Role::User);
        assert_eq!(r.api.messages[0].content, "thanks again");
        assert_eq!(r.api.messages[1].role, Role::Tool);
        assert_eq!(r.api.messages[1].content, "ok");
    }

    #[test]
    fn parse_tool_use_with_text_in_same_message() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[
                {"role":"assistant","content":[
                    {"type":"text","text":"let me check"},
                    {"type":"tool_use","id":"tu_1","name":"f","input":{}}]}]}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        let m = &r.api.messages[0];
        assert_eq!(m.role, Role::Assistant);
        assert_eq!(m.content, "let me check");
        assert_eq!(m.tool_calls.len(), 1);
    }

    #[test]
    fn parse_image_block_is_pinned_error() {
        let e = err(
            r#"{"max_tokens":8,"messages":[
                {"role":"user","content":[
                    {"type":"image","source":{"type":"base64","data":"AA"}}]}]}"#,
        );
        assert_eq!(e, VISION_AUDIO_MSG);
    }

    #[test]
    fn parse_unknown_block_type_is_error() {
        let e = err(
            r#"{"max_tokens":8,"messages":[
                {"role":"user","content":[{"type":"document","source":{}}]}]}"#,
        );
        assert!(e.contains("document") || e.contains("block"), "{e}");
    }

    #[test]
    fn parse_tool_result_missing_id_is_error() {
        let e = err(
            r#"{"max_tokens":8,"messages":[
                {"role":"user","content":[{"type":"tool_result","content":"x"}]}]}"#,
        );
        assert!(e.contains("tool_use_id"), "{e}");
    }

    #[test]
    fn parse_tools_input_schema() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "tools":[{"name":"get_weather","description":"Weather now",
                    "input_schema":{"type":"object",
                        "properties":{"city":{"type":"string"}}}}]}"#,
        );
        let tools = r.api.tools.expect("tools present");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].description, "Weather now");
        let v = json::parse(&tools[0].parameters).expect("parameters JSON text");
        assert_eq!(v.get("type").and_then(|t| t.as_str()), Some("object"));

        // defaults: description "" + parameters "{}"; missing name -> 400
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "tools":[{"name":"f"}]}"#,
        );
        let tools = r.api.tools.expect("tools present");
        assert_eq!(tools[0].description, "");
        assert_eq!(tools[0].parameters, "{}");
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "tools":[{"description":"no name"}]}"#)
                .contains("name")
        );
    }

    #[test]
    fn parse_tool_choice_auto_only() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "tool_choice":"auto"}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        assert!(err(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "tool_choice":"any"}"#
        )
        .contains("tool_choice"));
        assert!(err(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "tool_choice":{"type":"tool","name":"f"}}"#
        )
        .contains("tool_choice"));
    }

    #[test]
    fn parse_stop_sequences() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "stop_sequences":["END","STOP"]}"#,
        );
        assert_eq!(r.api.stop, vec!["END".to_string(), "STOP".to_string()]);
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "stop_sequences":"END"}"#)
                .contains("stop_sequences")
        );
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "stop_sequences":[1]}"#)
                .contains("stop_sequences")
        );
    }

    #[test]
    fn parse_temperature_and_stream_strict() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "temperature":0.5,"stream":true}"#,
        );
        assert!((r.api.temperature - 0.5).abs() < 1e-6);
        assert!(r.stream);
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "temperature":"hot"}"#)
                .contains("temperature")
        );
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "stream":"yes"}"#)
                .contains("stream")
        );
    }

    #[test]
    fn parse_enable_thinking_and_thinking_object() {
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "enable_thinking":false}"#,
        );
        assert!(!r.api.enable_thinking);
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "thinking":{"type":"enabled"}}"#,
        );
        assert!(r.api.enable_thinking);
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "thinking":{"type":"disabled"}}"#,
        );
        assert!(!r.api.enable_thinking);
        // thinking object WINS over enable_thinking (ruling).
        let r = ok(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                "enable_thinking":true,"thinking":{"type":"disabled"}}"#,
        );
        assert!(!r.api.enable_thinking);
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "thinking":{"type":"maybe"}}"#)
                .contains("thinking")
        );
        assert!(
            err(r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}],
                    "enable_thinking":"yes"}"#)
                .contains("enable_thinking")
        );
    }

    #[test]
    fn parse_unknown_message_role_is_error() {
        let e = err(
            r#"{"max_tokens":8,"messages":[{"role":"system","content":"hi"}]}"#,
        );
        assert!(e.contains("role"), "{e}");
    }

    #[test]
    fn parse_messages_required_nonempty() {
        assert!(err(r#"{"max_tokens":8}"#).contains("messages"));
        assert!(err(r#"{"max_tokens":8,"messages":[]}"#).contains("messages"));
    }

    #[test]
    fn parse_bad_json_is_error() {
        assert!(err("{not json").contains("JSON"));
        assert!(err("").contains("JSON"));
    }

    #[test]
    fn parse_unknown_fields_are_ignored() {
        // Pin: ALL OTHER fields ignored silently (chat precedent); the
        // request's `model` is ignored (responses echo the served model).
        let r = ok(
            r#"{"model":"claude-x","max_tokens":8,
                "messages":[{"role":"user","content":"hi"}],
                "top_p":0.9,"top_k":40,"metadata":{"user_id":"x"},"foo":"bar"}"#,
        );
        assert_eq!(r.api.messages.len(), 1);
        assert_eq!(r.api.messages[0].content, "hi");
    }

    // -------------------------------------------------------------------------
    // Step 3: serialization + SSE event sequences
    // -------------------------------------------------------------------------

    /// First `toolu_<16hex>` id in a line (runtime entropy; the byte
    /// pins reuse the synthesized id, the shape test pins the format).
    fn first_toolu_id(line: &str) -> String {
        let b = line.as_bytes();
        assert!(b.len() >= 22, "line too short for a toolu id: {line}");
        for i in 0..=(b.len() - 22) {
            if &b[i..i + 6] == b"toolu_" && b[i + 6..i + 22].iter().all(|c| c.is_ascii_hexdigit())
            {
                return line[i..i + 22].to_string();
            }
        }
        panic!("no toolu_<16hex> id in line: {line}");
    }

    #[test]
    fn anthropic_error_body_pinned_shape() {
        assert_eq!(
            anthropic_error_body("boom", "invalid_request_error"),
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"boom"}}"#
        );
    }

    #[test]
    fn stop_reason_mapping() {
        assert_eq!(stop_reason_str(FinishReason::Stop), "end_turn");
        assert_eq!(stop_reason_str(FinishReason::ToolCalls), "tool_use");
        assert_eq!(stop_reason_str(FinishReason::Length), "max_tokens");
    }

    #[test]
    fn anthropic_usage_and_blocks_bytes() {
        let resp = ApiResponse {
            prompt_tokens: 5,
            completion_tokens: 7,
            reasoning: String::new(),
            text: String::new(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        };
        assert_eq!(
            usage_json(&resp),
            r#"{"input_tokens":5,"output_tokens":7}"#
        );
        assert_eq!(
            thinking_block_json("deep"),
            r#"{"type":"thinking","thinking":"deep","signature":""}"#
        );
        assert_eq!(text_block_json("hi"), r#"{"type":"text","text":"hi"}"#);
        assert_eq!(
            tool_use_block_json("toolu_x", "f", r#"{"a": 1}"#),
            r#"{"type":"tool_use","id":"toolu_x","name":"f","input":{"a": 1}}"#
        );
    }

    #[test]
    fn tool_use_input_unparseable_is_empty_object() {
        // Ruling: arguments must parse to a JSON object; anything else
        // (bad JSON, scalars, arrays) degrades to {} rather than 500ing.
        assert_eq!(tool_use_input_json("not json"), "{}");
        assert_eq!(tool_use_input_json("5"), "{}");
        assert_eq!(tool_use_input_json(r#"[1,2]"#), "{}");
        assert_eq!(tool_use_input_json(r#"{"city": "Paris"}"#), r#"{"city": "Paris"}"#);
    }

    #[test]
    fn message_json_plain_bytes() {
        let resp = ApiResponse {
            prompt_tokens: 5,
            completion_tokens: 7,
            reasoning: String::new(),
            text: "Hello!".to_string(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
        };
        assert_eq!(
            message_json("msg_0000000000000002", "test-model", &resp),
            r#"{"id":"msg_0000000000000002","type":"message","role":"assistant","model":"test-model","content":[{"type":"text","text":"Hello!"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":7}}"#
        );
    }

    #[test]
    fn message_json_structure_and_toolu_synthesis() {
        // thinking first (text omitted: empty + tool_use present);
        // toolu ids are toolu_<16hex>; stop_reason tool_use.
        let resp = ApiResponse {
            prompt_tokens: 3,
            completion_tokens: 9,
            reasoning: "r".to_string(),
            text: String::new(),
            tool_calls: vec![ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city": "Paris"}"#.to_string(),
            }],
            finish_reason: FinishReason::ToolCalls,
        };
        let json = message_json("msg-x", "test-model", &resp);
        let v = json::parse(&json).expect("valid JSON");
        assert_eq!(v.get("id").and_then(|i| i.as_str()), Some("msg-x"));
        assert_eq!(v.get("type").and_then(|t| t.as_str()), Some("message"));
        assert_eq!(v.get("role").and_then(|r| r.as_str()), Some("assistant"));
        assert_eq!(v.get("model").and_then(|m| m.as_str()), Some("test-model"));
        let content = v.get("content").and_then(|c| c.as_arr()).expect("content");
        assert_eq!(content.len(), 2);
        assert_eq!(content[0].get("type").and_then(|t| t.as_str()), Some("thinking"));
        assert_eq!(content[0].get("thinking").and_then(|t| t.as_str()), Some("r"));
        assert_eq!(content[0].get("signature").and_then(|s| s.as_str()), Some(""));
        let tu = &content[1];
        assert_eq!(tu.get("type").and_then(|t| t.as_str()), Some("tool_use"));
        let id = tu.get("id").and_then(|i| i.as_str()).expect("toolu id");
        assert!(id.starts_with("toolu_") && id.len() == 22, "{id}");
        assert!(id[6..].chars().all(|c| c.is_ascii_hexdigit()), "{id}");
        assert_eq!(tu.get("name").and_then(|n| n.as_str()), Some("get_weather"));
        let input = tu.get("input").expect("input object");
        assert_eq!(input.get("city").and_then(|c| c.as_str()), Some("Paris"));
        assert_eq!(v.get("stop_reason").and_then(|s| s.as_str()), Some("tool_use"));
        let usage = v.get("usage").expect("usage");
        assert_eq!(usage.get("input_tokens").and_then(|u| u.as_i64()), Some(3));
        assert_eq!(usage.get("output_tokens").and_then(|u| u.as_i64()), Some(9));
        // id synthesis shapes (the handler composes these at runtime).
        let mid = format!("msg_{}", id_hex());
        assert!(mid.starts_with("msg_") && mid.len() == 20, "{mid}");
    }

    /// Plain text: message_start -> text block (start, deltas, stop)
    /// -> message_delta (end_turn + usage) -> message_stop.
    #[test]
    fn anthropic_sse_sequence_plain_text() {
        let mut s = AnthropicStreamer::new("msg-x".to_string(), "test-model".to_string());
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
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg-x\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n".to_string(),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n".to_string(),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n".to_string(),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"!\"}}\n\n".to_string(),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n".to_string(),
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":2,\"output_tokens\":3}}\n\n".to_string(),
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string(),
            ]
        );
    }

    /// thinking block (index 0) -> text block (index 1, closes at the
    /// tool call's Begin) -> tool_use block (index 2) as an atomic
    /// start/delta/stop burst at the scanner's block close (the tool
    /// NAME rides in content_block_start).
    #[test]
    fn anthropic_sse_sequence_thinking_and_tool_use() {
        let mut s = AnthropicStreamer::new("msg-x".to_string(), "test-model".to_string());
        let mut ev = s.start();
        ev.extend(s.feed(&StreamPiece::ReasoningDelta("r1".to_string())));
        ev.extend(s.feed(&StreamPiece::ReasoningDelta("r2".to_string())));
        ev.extend(s.feed(&StreamPiece::ContentDelta("A".to_string())));
        ev.extend(s.feed(&StreamPiece::ToolCallBegin(0)));
        ev.extend(s.feed(&StreamPiece::ToolCallName("get_weather".to_string())));
        ev.extend(s.feed(&StreamPiece::ToolCallArgs(r#"{"city": "Paris"}"#.to_string())));
        ev.extend(s.feed(&StreamPiece::ToolCallEnd(0)));
        ev.extend(s.finish(Some(&ApiResponse {
            prompt_tokens: 1,
            completion_tokens: 6,
            reasoning: "r1r2".to_string(),
            text: "A".to_string(),
            tool_calls: vec![ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city": "Paris"}"#.to_string(),
            }],
            finish_reason: FinishReason::ToolCalls,
        })));
        // The synthesized toolu id (runtime entropy) — reuse it in the pin.
        let t = first_toolu_id(&ev[8]);
        let args = r#"{"city": "Paris"}"#;
        let args_j = format!("\"{}\"", args.replace('"', "\\\""));
        assert_eq!(
            ev,
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg-x\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n".to_string(),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n".to_string(),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"r1\"}}\n\n".to_string(),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"r2\"}}\n\n".to_string(),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n".to_string(),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n".to_string(),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"A\"}}\n\n".to_string(),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n".to_string(),
                format!("event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":2,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{t}\",\"name\":\"get_weather\",\"input\":{{}}}}}}\n\n"),
                format!("event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":2,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{args_j}}}}}\n\n"),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n".to_string(),
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"input_tokens\":1,\"output_tokens\":6}}\n\n".to_string(),
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string(),
            ]
        );
    }

    /// Mid-stream failure (headers already sent): graceful close —
    /// message_delta (end_turn + zero usage) + message_stop.
    #[test]
    fn anthropic_sse_finish_none_closes_gracefully() {
        let mut s = AnthropicStreamer::new("msg-x".to_string(), "test-model".to_string());
        let mut ev = s.start();
        ev.extend(s.feed(&StreamPiece::ContentDelta("x".to_string())));
        ev.extend(s.finish(None));
        let n = ev.len();
        assert!(ev[n - 3].starts_with("event: content_block_stop\n"), "{}", ev[n - 3]);
        assert!(
            ev[n - 2].contains(r#""stop_reason":"end_turn""#)
                && ev[n - 2].contains(r#""usage":{"input_tokens":0,"output_tokens":0}"#),
            "{}",
            ev[n - 2]
        );
        assert!(ev[n - 1].starts_with("event: message_stop\n"), "{}", ev[n - 1]);
    }
}
