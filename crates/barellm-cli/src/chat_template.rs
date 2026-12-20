//! Qwen4 chat-template renderer + model-output parsers (BareLLM v1.0, todo #55).
//!
//! Ported from the checkpoint-shipped Jinja template:
//!   source:   models/nvfp4-official/tokenizer-compat/chat_template.jinja (227 lines)
//!   repo:     nvidia/Qwen4-35B-A3B-NVFP4
//!   revision: 00b1f612ea8c24739c2fc38d010d92ce54349e22
//!   goldens:  tools/chat_template_goldens.py (transformers render_jinja_template
//!             path — the exact renderer apply_chat_template uses internally)
//!
//! Template semantics ported verbatim, including its quirks (header lines 2-7):
//!   - tool-result runs reorder only when every explicit tool_call_id resolves;
//!     unresolved runs keep input order. A missing/null tool_call_id never falls
//!     back to the call id (newer HF strips null fields before rendering).
//!   - tool_calls[].function.arguments is only ever read as a mapping; other
//!     types raise. The Rust contract mirrors this: `ToolCallMsg::arguments` is
//!     a JSON-object *string*; empty/whitespace renders no parameters without
//!     raising; anything else that is not a JSON object is
//!     `TemplateError::Unsupported`.
//!   - assistant history reasoning is `| trim`ed and concatenates directly
//!     against `</think>` + content (no separator).
//!
//! Unreachable branches (documented, not ported):
//!   - vision/audio content parts: `ChatMessage::content` is a plain String;
//!     the API adapters (tasks 4/5) reject image/audio parts with a clean 400
//!     before render is ever reached.
//!   - `preserve_thinking=false` (reasoning dropped before the last user turn):
//!     not exposed in 1.0; the port always uses the template default (true).
//!   - `reasoning_effort` levels beyond on/off: 1.0 exposes `enable_thinking`
//!     only (true -> effort 'high', false -> effort 'off'); the conflicting-
//!     setting branches are unreachable.
//!   - `developer` role: API adapters map it to `Role::System` (the template
//!     renders it as 'system' anyway).
//!   - the `reasoning` / `thinking` key aliases and `continue_final_message`:
//!     not part of the 1.0 API surface.
//!
//! The `{% generation %}` block (template lines 207-213) is an HF loss-mask
//! annotation; for text rendering (tokenize=False) it contributes only its
//! body, which is ported directly.

/// Message role as carried by the BareLLM API adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One assistant tool call in history (flat form — the template reads
/// `tool_call.get('name')` / `tool_call.get('arguments')` when there is no
/// nested `function` mapping).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallMsg {
    pub id: String,
    pub name: String,
    /// JSON-object string, e.g. `{"city":"Paris"}`. Empty/whitespace renders
    /// no `<parameter>` blocks (template line 88 branch).
    pub arguments: String,
}

/// One chat message. Fields mirror what the template reads per role:
/// `tool_calls` assistant-only, `tool_call_id` tool-role-only,
/// `reasoning_content` assistant-history-only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    pub tool_calls: Vec<ToolCallMsg>,
    pub tool_call_id: Option<String>,
    pub reasoning_content: Option<String>,
}

/// One function signature for the `<tools>` block. `parameters` is a
/// JSON-schema string; the renderer re-serializes it with HF `tojson`
/// semantics (json.dumps: ensure_ascii=False, ", "/": " separators,
/// insertion order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: String,
}

/// Template branches with no input representation in the BareLLM API.
#[derive(Debug)]
pub enum TemplateError {
    Unsupported(String),
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemplateError::Unsupported(msg) => write!(f, "unsupported template input: {msg}"),
        }
    }
}

impl std::error::Error for TemplateError {}

// ---------------------------------------------------------------------------
// Ordered JSON: HF `tojson` parity.
//
// The template renders tool specs and tool-call arguments through HF's
// `tojson` = `json.dumps(x, ensure_ascii=False, separators=(", ", ": "),
// sort_keys=False)` (transformers/utils/chat_template_utils.py:623). Python
// dicts preserve document order, so the port needs a parser that keeps object
// key order (serde_json's Map is a sorted BTreeMap — wrong bytes) and a
// serializer with json.dumps semantics.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JValue>),
    /// Object key order = document order; duplicate keys keep the FIRST
    /// position with the LAST value (Python dict semantics).
    Object(Vec<(String, JValue)>),
}

/// Strict JSON parse (Python `json.loads` parity: full consumption required,
/// raw control characters < 0x20 inside strings rejected, \u escapes with
/// surrogate pairs decoded).
fn json_parse(s: &str) -> Result<JValue, String> {
    let mut p = JsonParser::new(s);
    let v = p.value()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(format!("trailing content at byte {}", p.i));
    }
    Ok(v)
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            b: s.as_bytes(),
            i: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn value(&mut self) -> Result<JValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.literal("null")?;
                Ok(JValue::Null)
            }
            Some(b't') => {
                self.literal("true")?;
                Ok(JValue::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(JValue::Bool(false))
            }
            Some(b'"') => Ok(JValue::Str(self.string()?)),
            Some(b'[') => {
                self.i += 1;
                self.array()
            }
            Some(b'{') => {
                self.i += 1;
                self.object()
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(c) => Err(format!("unexpected character {:?} at byte {}", c as char, self.i)),
            None => Err("unexpected end of input".into()),
        }
    }

    fn literal(&mut self, lit: &'static str) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {lit}"))
        }
    }

    fn string(&mut self) -> Result<String, String> {
        debug_assert_eq!(self.peek(), Some(b'"'));
        self.i += 1;
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err("unterminated string".into());
            };
            match c {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 1;
                    let Some(e) = self.peek() else {
                        return Err("unterminated escape".into());
                    };
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => out.push(char::from_u32(self.surrogate_pair()?).ok_or("invalid unicode escape")?),
                        other => return Err(format!("invalid escape \\{}", other as char)),
                    }
                }
                _ => {
                    if c < 0x20 {
                        return Err(format!("invalid control character {c:#04x} in string"));
                    }
                    let start = self.i;
                    let n = utf8_seq_len(c).ok_or("invalid UTF-8 lead byte")?;
                    if start + n > self.b.len() {
                        return Err("truncated UTF-8 sequence".into());
                    }
                    self.i = start + n;
                    out.push_str(
                        std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "invalid UTF-8 in string")?,
                    );
                }
            }
        }
    }

    /// \uXXXX escape, combining a surrogate pair when present. `self.i` sits
    /// just past the leading `\u`.
    fn surrogate_pair(&mut self) -> Result<u32, String> {
        let hi = self.hex4()?;
        if (0xD800..0xDC00).contains(&hi) {
            if self.peek() == Some(b'\\') && self.b.get(self.i + 1) == Some(&b'u') {
                self.i += 2;
                let lo = self.hex4()?;
                if (0xDC00..0xE000).contains(&lo) {
                    return Ok(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00));
                }
                return Err("invalid low surrogate".into());
            }
            return Err("lone high surrogate".into());
        }
        if (0xDC00..0xE000).contains(&hi) {
            return Err("lone low surrogate".into());
        }
        Ok(hi)
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".into());
        }
        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "invalid \\u escape")?;
        let v = u32::from_str_radix(hex, 16).map_err(|_| format!("invalid \\u escape {hex:?}"))?;
        self.i += 4;
        Ok(v)
    }

    fn number(&mut self) -> Result<JValue, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        self.digits()?;
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.i += 1;
            self.digits()?;
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            self.digits()?;
        }
        let text = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "invalid number")?;
        if !is_float {
            if let Ok(n) = text.parse::<i64>() {
                return Ok(JValue::Int(n));
            }
        }
        // Integer beyond i64 or explicit float: f64 (Python keeps bignum
        // precision; unrealistic for tool schemas — documented limitation).
        text.parse::<f64>()
            .map(JValue::Float)
            .map_err(|_| format!("invalid number {text:?}"))
    }

    fn digits(&mut self) -> Result<(), String> {
        let mut n = 0;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
            n += 1;
        }
        if n == 0 {
            return Err("invalid number".into());
        }
        Ok(())
    }

    fn array(&mut self) -> Result<JValue, String> {
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JValue::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JValue::Array(items));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }

    fn object(&mut self) -> Result<JValue, String> {
        let mut pairs: Vec<(String, JValue)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JValue::Object(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("object key must be a string".into());
            }
            let key = self.string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':'".into());
            }
            self.i += 1;
            let value = self.value()?;
            match pairs.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => pairs.push((key, value)),
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JValue::Object(pairs));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
}

fn utf8_seq_len(lead: u8) -> Option<usize> {
    match lead {
        0x00..=0x7F => Some(1),
        0xC0..=0xDF => Some(2),
        0xE0..=0xEF => Some(3),
        0xF0..=0xF7 => Some(4),
        _ => None,
    }
}

/// Serialize with HF `tojson` semantics: json.dumps(ensure_ascii=False,
/// separators=(", ", ": "), sort_keys=False). Floats follow Python `repr`
/// (shortest round-trip; scientific when the decimal exponent is < -4 or
/// >= 16; integral floats keep a ".0").
fn json_dumps(v: &JValue) -> String {
    let mut out = String::new();
    write_json(v, &mut out);
    out
}

fn write_json(v: &JValue, out: &mut String) {
    match v {
        JValue::Null => out.push_str("null"),
        JValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JValue::Int(n) => out.push_str(&n.to_string()),
        JValue::Float(x) => out.push_str(&json_fmt_float(*x)),
        JValue::Str(s) => write_json_string(s, out),
        JValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        JValue::Object(pairs) => {
            out.push('{');
            for (i, (k, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_string(k, out);
                out.push_str(": ");
                write_json(val, out);
            }
            out.push('}');
        }
    }
}

fn write_json_string(s: &str, out: &mut String) {
    // json.dumps(ensure_ascii=False): escape only `"`, `\`, and control
    // characters < 0x20 (\n \r \t \b \f short forms, others \u00xx lowercase).
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_fmt_float(x: f64) -> String {
    if x != x {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sci = format!("{:e}", x);
    let (mantissa, exp) = sci
        .split_once('e')
        .expect("{:e} always emits an exponent");
    let exp: i32 = exp.parse().expect("exponent parses");
    if exp < -4 || exp >= 16 {
        let (sign, digits) = if exp < 0 { ('-', -exp) } else { ('+', exp) };
        format!("{mantissa}e{sign}{digits:02}")
    } else {
        let fixed = format!("{x}");
        if fixed.contains('.') {
            fixed
        } else {
            format!("{fixed}.0")
        }
    }
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

/// Render the Qwen4 chat prompt.
///
/// `enable_thinking` maps to the template's effort: true -> 'high'
/// (the template default when `reasoning_effort` is unset), false -> 'off'.
pub fn render(
    messages: &[ChatMessage],
    tools: Option<&[ToolSpec]>,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> Result<String, TemplateError> {
    let effort = if enable_thinking { "high" } else { "off" };
    let mut out = String::with_capacity(512);

    // System preamble (template line 120) — unconditional, effort line included.
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');

    // Tools block (template lines 121-124 -> render_tools macro). An empty
    // slice is falsy in the template's `{%- if tools -%}`: no block.
    if let Some(ts) = tools {
        if !ts.is_empty() {
            out.push_str("\n\n");
            out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for spec in ts {
                out.push_str(&render_tool_spec(spec)?);
                out.push('\n');
            }
            out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
    }
    out.push_str("<|im_end|>\n");

    // Message loop with the template's tool-result reorder pass.
    for message in reorder_tool_results(messages) {
        match message.role {
            Role::System | Role::User => {
                out.push_str("<|im_start|>");
                out.push_str(if message.role == Role::System { "system" } else { "user" });
                out.push('\n');
                out.push_str(&message.content);
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                // reasoning: 'reasoning_content' key present -> render | trim;
                // else '' (template lines 191-197).
                let reasoning = message
                    .reasoning_content
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("");
                // Template lines 201-213: the effort=off+empty-reasoning
                // branch emits '</think>' with an empty think_completion; the
                // else branch emits reasoning + '</think>' from the generation
                // block. For text rendering both reduce to the same bytes:
                // reasoning + '</think>' + content (content is trimmed, line
                // 198; no separator between them).
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(message.content.trim());
                if !message.tool_calls.is_empty() {
                    render_tool_calls_into(&mut out, &message.tool_calls)?;
                }
                out.push_str("<|im_end|>\n");
            }
            Role::Tool => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&message.content);
                out.push_str("\n<|im_end|>\n");
            }
        }
    }

    // Generation prompt (template lines 221-227).
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    Ok(out)
}

/// Template lines 126-174: sort text-only tool-result runs by their matching
/// assistant tool_call position — but ONLY when every explicit tool_call_id
/// in the run resolves; an unresolved run (unknown id, missing id) keeps
/// input order. `call_ids` comes from the most recent assistant message and
/// is reset only by assistant messages (the template's exact semantics).
fn reorder_tool_results<'a>(messages: &'a [ChatMessage]) -> Vec<&'a ChatMessage> {
    let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &ChatMessage)> = Vec::new();
    let mut unresolved = false;
    for message in messages {
        if message.role != Role::Tool {
            flush_pending(&mut ordered, &mut pending, unresolved);
            unresolved = false;
            if message.role == Role::Assistant {
                call_ids.clear();
                call_ids.extend(message.tool_calls.iter().map(|c| c.id.clone()));
            }
            ordered.push(message);
        } else {
            let position = message
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|c| c == cid));
            if position.is_none() {
                unresolved = true;
            }
            pending.push((position, message));
        }
    }
    // The template's `messages + [none]` sentinel: flush the final run.
    flush_pending(&mut ordered, &mut pending, unresolved);
    ordered
}

fn flush_pending<'a>(
    ordered: &mut Vec<&'a ChatMessage>,
    pending: &mut Vec<(Option<usize>, &'a ChatMessage)>,
    unresolved: bool,
) {
    if !unresolved {
        // Rust's sort_by_key is stable — Python's `sort(attribute=...)` is
        // too; duplicate positions keep input order.
        pending.sort_by_key(|item| item.0);
    }
    ordered.extend(pending.drain(..).map(|item| item.1));
}

/// render_tools macro (template lines 55-71), flat-spec branch (line 65):
/// `{'type': 'function', 'function': tool}` through HF tojson.
fn render_tool_spec(spec: &ToolSpec) -> Result<String, TemplateError> {
    let parameters = json_parse(&spec.parameters).map_err(|e| {
        TemplateError::Unsupported(format!(
            "tool {:?} parameters must be valid JSON: {e}",
            spec.name
        ))
    })?;
    let spec_json = JValue::Object(vec![
        (
            "type".to_string(),
            JValue::Str("function".to_string()),
        ),
        (
            "function".to_string(),
            JValue::Object(vec![
                ("name".to_string(), JValue::Str(spec.name.clone())),
                (
                    "description".to_string(),
                    JValue::Str(spec.description.clone()),
                ),
                ("parameters".to_string(), parameters),
            ]),
        ),
    ]);
    Ok(json_dumps(&spec_json))
}

/// render_tool_calls macro (template lines 72-93). Arguments contract:
/// JSON-object string; empty/whitespace renders no parameters without
/// raising (template line 88 branch); a non-object or invalid JSON is
/// `TemplateError::Unsupported` (the template raises 'Unexpected argument
/// types. Expected dict.').
fn render_tool_calls_into(out: &mut String, calls: &[ToolCallMsg]) -> Result<(), TemplateError> {
    for call in calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        if !call.arguments.trim().is_empty() {
            let args = json_parse(&call.arguments).map_err(|e| {
                TemplateError::Unsupported(format!(
                    "tool_call {:?} arguments must be valid JSON: {e}",
                    call.name
                ))
            })?;
            match args {
                JValue::Object(pairs) => {
                    for (key, value) in &pairs {
                        out.push_str("<parameter=");
                        out.push_str(key);
                        out.push_str(">\n");
                        match value {
                            JValue::Str(s) => out.push_str(s),
                            other => out.push_str(&json_dumps(other)),
                        }
                        out.push_str("\n</parameter>\n");
                    }
                }
                _ => {
                    return Err(TemplateError::Unsupported(format!(
                        "tool_call {:?} arguments must be a JSON object",
                        call.name
                    )))
                }
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Model-output parsers: think blocks, tool-call spans, streaming scanner.
//
// Contract (pinned by tests below):
//   - Markers are exact lowercase ASCII: <think> </think> <tool_call>
//     </tool_call> <function= </function> <parameter= </parameter (close tag
//     has no key — template line 70).
//   - A <tool_call> span is consumed only when it contains at least one
//     well-formed <function=NAME>...</function>; otherwise the whole span
//     stays literal text.
//   - Tool calls are only parsed OUTSIDE <think> spans; inside think the
//     markers are literal reasoning text. (The streaming scanner agrees:
//     Think state ignores <tool_call>.) Task 3 composes both parsers on
//     model output, so they must never disagree.
//   - Parameter values: raw text between the '\n' after the parameter tag
//     and the first '\n</parameter'. JSON-parsable values are re-serialized
//     through json_dumps; anything else becomes a JSON string.
//   - Scanner: ToolCallName once at discovery, ToolCallArgs ONCE at block
//     close (assembled JSON string — raw parameter text is not valid JSON,
//     so it must not stream char-by-char). Unterminated blocks at finish()
//     flush as literal content text.
// ---------------------------------------------------------------------------

/// Split model text into (reasoning, content) across `<think>` spans.
///
/// Reasoning = concatenated inside-span contents (markers excluded);
/// content = outside text in order. Unterminated `<think>` at EOF: the
/// remaining inside-text appends to reasoning. A stray `</think>` without an
/// opener is literal content; a nested `<think>` inside a span is literal
/// reasoning text.
pub fn split_thinking(text: &str) -> (String, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut in_think = false;
    let mut rest = text;
    while !rest.is_empty() {
        // In-think only searches for the CLOSE marker: a nested <think>
        // (or any other marker) stays literal reasoning text.
        let marker = if in_think { "</think>" } else { "<think>" };
        match rest.find(marker) {
            Some(pos) => {
                let seg = &rest[..pos];
                if in_think {
                    reasoning.push_str(seg);
                } else {
                    content.push_str(seg);
                }
                in_think = !in_think;
                rest = &rest[pos + marker.len()..];
            }
            None => {
                if in_think {
                    reasoning.push_str(rest);
                } else {
                    content.push_str(rest);
                }
                break;
            }
        }
    }
    (reasoning, content)
}

/// One parsed tool call: name + assembled JSON-object arguments string
/// (json_dumps formatting, e.g. `{"city": "Paris"}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: String,
}

/// Parse tool-call spans out of model text, returning (text minus consumed
/// spans, calls in order). See the contract above for malformed handling.
pub fn parse_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut out = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(TOOL_OPEN) {
        out.push_str(&rest[..start]);
        let after = &rest[start + TOOL_OPEN.len()..];
        match after.find(TOOL_CLOSE) {
            Some(end) => {
                let content = &after[..end];
                match parse_span(content) {
                    Some((name, arguments)) => {
                        calls.push(ParsedToolCall { name, arguments });
                        rest = &after[end + TOOL_CLOSE.len()..];
                    }
                    // Malformed span with a close tag: the whole span stays
                    // literal; scanning resumes after it (scanner agrees).
                    None => {
                        let span_end = start + TOOL_OPEN.len() + end + TOOL_CLOSE.len();
                        out.push_str(&rest[start..span_end]);
                        rest = &after[end + TOOL_CLOSE.len()..];
                    }
                }
            }
            // Unclosed span: everything from the opener on stays literal.
            None => {
                rest = &rest[start..];
                break;
            }
        }
    }
    out.push_str(rest);
    (out, calls)
}

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Strict single-span grammar (template render shape, case-13 golden):
///
/// ```text
/// content = "\n" "<function=" NAME ">" "\n" PARAM* "</function>"
/// PARAM   = "<parameter=" KEY ">" "\n" VALUE "\n" "</parameter" ">" "\n"
/// ```
///
/// NAME/KEY run to the first '>' and may not contain '<' or '\n'. VALUE is
/// raw text up to the first "\n</parameter" + ">". Anything else -> None
/// (caller keeps the span literal). Returns (name, json_dumps arguments).
fn parse_span(content: &str) -> Option<(String, String)> {
    let b = content.as_bytes();
    if b.first()? != &b'\n' {
        return None;
    }
    let mut i = 1;
    if !content[i..].starts_with("<function=") {
        return None;
    }
    i += "<function=".len();
    let (name, next) = read_bare_token(content, i)?;
    i = next;
    if b.get(i)? != &b'\n' {
        return None;
    }
    i += 1;

    let mut pairs: Vec<(String, JValue)> = Vec::new();
    loop {
        if content[i..].starts_with("</function>") {
            i += "</function>".len();
            break;
        }
        if !content[i..].starts_with("<parameter=") {
            return None;
        }
        i += "<parameter=".len();
        let (key, next) = read_bare_token(content, i)?;
        i = next;
        if b.get(i)? != &b'\n' {
            return None;
        }
        i += 1;
        let tail = &content[i..];
        let close = tail.find("\n</parameter>")?;
        let value = &tail[..close];
        i += close + "\n</parameter>".len();
        if b.get(i)? != &b'\n' {
            return None;
        }
        i += 1;
        // Argument values: JSON-parse attempt, else JSON string (contract).
        let v = json_parse(value).unwrap_or_else(|_| JValue::Str(value.to_string()));
        match pairs.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = v,
            None => pairs.push((key.to_string(), v)),
        }
    }
    // Template shape ends "</function>\n" (the close tag sits on its own
    // line before </tool_call>); anything else is malformed.
    if &content[i..] != "\n" {
        return None;
    }
    Some((name, json_dumps(&JValue::Object(pairs))))
}

/// Read a token up to the next '>' (inclusive of the token, exclusive of
/// '>'); rejects empty tokens and tokens containing '<' or '\n'. Returns
/// (token, index just past '>').
fn read_bare_token(content: &str, start: usize) -> Option<(String, usize)> {
    let gt = content[start..].find('>')? + start;
    let token = &content[start..gt];
    if token.is_empty() || token.contains('<') || token.contains('\n') {
        return None;
    }
    Some((token.to_string(), gt + 1))
}

/// Streaming pieces emitted by [`ToolCallScanner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamPiece {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCallBegin(usize),
    ToolCallName(String),
    /// Emitted ONCE per call at block close, holding the assembled JSON
    /// arguments string (never streams char-by-char).
    ToolCallArgs(String),
    ToolCallEnd(usize),
}

/// Incremental twin of [`split_thinking`] + [`parse_tool_calls`]: chunk
/// boundaries may split markers; state is carried across `feed` calls.
///
/// Streaming contract: think state ignores `<tool_call>` (markers inside
/// think are literal reasoning); a well-formed block close emits
/// Begin/Name/Args/End as four pieces; malformed or unterminated blocks
/// flush as literal content (finish() flushes held text and open blocks).
pub struct ToolCallScanner {
    in_think: bool,
    in_block: bool,
    /// Held-back text in text state (marker-prefix tail).
    buf: String,
    /// Raw span text (opener included) while accumulating a tool block.
    raw_block: String,
    next_idx: usize,
}

impl ToolCallScanner {
    /// Scanner for a reply whose prompt already opened '<think>'
    /// (the chat template prefills it): text starts as reasoning.
    pub fn in_think() -> Self {
        let mut s = Self::new();
        s.in_think = true;
        s
    }

    pub fn new() -> Self {
        Self {
            in_think: false,
            in_block: false,
            buf: String::new(),
            raw_block: String::new(),
            next_idx: 0,
        }
    }

    pub fn feed(&mut self, chunk: &str) -> Vec<StreamPiece> {
        self.buf.push_str(chunk);
        let mut pieces = Vec::new();
        loop {
            if self.in_block {
                // Drain held text into the raw block; wait for the close.
                self.raw_block.push_str(&self.buf);
                self.buf.clear();
                let Some(pos) = self.raw_block.find(TOOL_CLOSE) else {
                    return pieces; // keep accumulating
                };
                let close_end = pos + TOOL_CLOSE.len();
                let span = self.raw_block[..close_end].to_string();
                let rest = self.raw_block[close_end..].to_string();
                self.raw_block.clear();
                self.in_block = false;
                let content = &span[TOOL_OPEN.len()..span.len() - TOOL_CLOSE.len()];
                match parse_span(content) {
                    Some((name, arguments)) => {
                        pieces.push(StreamPiece::ToolCallBegin(self.next_idx));
                        pieces.push(StreamPiece::ToolCallName(name));
                        pieces.push(StreamPiece::ToolCallArgs(arguments));
                        pieces.push(StreamPiece::ToolCallEnd(self.next_idx));
                        self.next_idx += 1;
                    }
                    None => pieces.push(StreamPiece::ContentDelta(span)),
                }
                self.buf = rest;
                continue;
            }
            // Text state: earliest marker wins; in-think only watches for
            // the close marker (everything else inside think is literal).
            let markers: &[&str] = if self.in_think {
                &[THINK_CLOSE]
            } else {
                &[THINK_OPEN, TOOL_OPEN]
            };
            let found = markers
                .iter()
                .filter_map(|m| self.buf.find(m).map(|p| (p, *m)))
                .min_by_key(|(p, _)| *p);
            match found {
                Some((pos, marker)) => {
                    let head = &self.buf[..pos];
                    if !head.is_empty() {
                        pieces.push(text_piece(self.in_think, head));
                    }
                    self.buf = self.buf[pos + marker.len()..].to_string();
                    match marker {
                        THINK_OPEN => self.in_think = true,
                        THINK_CLOSE => self.in_think = false,
                        _ => {
                            self.in_block = true;
                            self.raw_block = TOOL_OPEN.to_string();
                        }
                    }
                }
                None => {
                    // Hold back any tail that could still grow into a
                    // marker; emit the rest.
                    let hold = held_prefix_len(&self.buf, markers);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        pieces.push(text_piece(self.in_think, &self.buf[..emit_len]));
                        self.buf = self.buf[emit_len..].to_string();
                    }
                    return pieces;
                }
            }
        }
    }

    pub fn finish(&mut self) -> Vec<StreamPiece> {
        let mut pieces = Vec::new();
        if self.in_block {
            // Unterminated block at EOF: the raw span text (opener
            // included) comes back as literal content.
            pieces.push(StreamPiece::ContentDelta(std::mem::take(&mut self.raw_block)));
            self.in_block = false;
        }
        if !self.buf.is_empty() {
            pieces.push(text_piece(self.in_think, &self.buf));
            self.buf.clear();
        }
        pieces
    }
}

fn text_piece(in_think: bool, s: &str) -> StreamPiece {
    if in_think {
        StreamPiece::ReasoningDelta(s.to_string())
    } else {
        StreamPiece::ContentDelta(s.to_string())
    }
}

/// Length of the longest buf suffix that is a PROPER prefix of any marker
/// (that tail must be held back — more text could complete a marker).
fn held_prefix_len(buf: &str, markers: &[&str]) -> usize {
    let b = buf.as_bytes();
    for k in (1..=b.len().min(10)).rev() {
        let suf = &b[b.len() - k..];
        if markers.iter().any(|m| m.len() > suf.len() && m.as_bytes().starts_with(suf)) {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte-compare `render` output against the HF-generated golden for one
    /// fixture case. Fixture: tests/fixtures/chat_template_goldens.json,
    /// generated by tools/chat_template_goldens.py — never hand-edited.
    fn check_golden(name: &str) {
        let fx = fixture();
        let case = &fx[name];
        let messages = parse_fixture_messages(&case["messages"]);
        let tools = parse_fixture_tools(&case["tools"]);
        let add_gen = case["add_generation_prompt"]
            .as_bool()
            .unwrap_or_else(|| panic!("case {name}: add_generation_prompt must be a bool"));
        let thinking = case["enable_thinking"]
            .as_bool()
            .unwrap_or_else(|| panic!("case {name}: enable_thinking must be a bool"));
        let expected = case["expected"]
            .as_str()
            .unwrap_or_else(|| panic!("case {name}: expected must be a string"));
        let got = render(&messages, tools.as_deref(), add_gen, thinking)
            .unwrap_or_else(|e| panic!("case {name}: render failed: {e}"));
        assert_eq!(got, expected, "rendered output must byte-match the golden for {name:?}");
    }

    fn fixture() -> serde_json::Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/chat_template_goldens.json"
        );
        let raw = std::fs::read_to_string(path)
            .expect("golden fixture missing — run: python3 tools/chat_template_goldens.py");
        serde_json::from_str(&raw).expect("golden fixture must be valid JSON")
    }

    fn parse_fixture_messages(v: &serde_json::Value) -> Vec<ChatMessage> {
        v.as_array()
            .expect("messages must be an array")
            .iter()
            .map(|m| {
                let role = match m["role"].as_str().expect("message role must be a string") {
                    "system" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "tool" => Role::Tool,
                    other => panic!("unknown fixture role {other:?}"),
                };
                let content = m
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                let tool_calls = m
                    .get("tool_calls")
                    .and_then(|t| t.as_array())
                    .map(|calls| {
                        calls
                            .iter()
                            .map(|tc| ToolCallMsg {
                                id: tc["id"].as_str().expect("tool_call id").to_string(),
                                name: tc["name"].as_str().expect("tool_call name").to_string(),
                                arguments: tc["arguments"]
                                    .as_str()
                                    .expect("tool_call arguments (JSON string)")
                                    .to_string(),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let tool_call_id = m
                    .get("tool_call_id")
                    .and_then(|t| t.as_str())
                    .map(String::from);
                let reasoning_content = m
                    .get("reasoning_content")
                    .and_then(|r| r.as_str())
                    .map(String::from);
                ChatMessage {
                    role,
                    content,
                    tool_calls,
                    tool_call_id,
                    reasoning_content,
                }
            })
            .collect()
    }

    fn parse_fixture_tools(v: &serde_json::Value) -> Option<Vec<ToolSpec>> {
        let arr = match v {
            serde_json::Value::Null => return None,
            other => other.as_array().expect("tools must be null or an array"),
        };
        Some(
            arr.iter()
                .map(|t| {
                    // Nested OpenAI form {"type":"function","function":{...}}
                    // or flat {name,description,parameters}.
                    let spec = if t.get("type").and_then(|x| x.as_str()) == Some("function") {
                        &t["function"]
                    } else {
                        t
                    };
                    ToolSpec {
                        name: spec["name"].as_str().expect("tool name").to_string(),
                        description: spec["description"]
                            .as_str()
                            .expect("tool description")
                            .to_string(),
                        parameters: spec["parameters"]
                            .as_str()
                            .expect("tool parameters (JSON string)")
                            .to_string(),
                    }
                })
                .collect(),
        )
    }

    #[test]
    fn golden_single_user_thinking_on() {
        check_golden("single_user_thinking_on");
    }

    #[test]
    fn golden_single_user_thinking_off() {
        check_golden("single_user_thinking_off");
    }

    #[test]
    fn golden_system_user() {
        check_golden("system_user");
    }

    #[test]
    fn golden_multi_turn() {
        check_golden("multi_turn");
    }

    #[test]
    fn golden_assistant_tool_call_history() {
        check_golden("assistant_tool_call_history");
    }

    #[test]
    fn golden_user_tools() {
        check_golden("user_tools");
    }

    #[test]
    fn golden_tool_round_trip_reordered() {
        check_golden("tool_round_trip_reordered");
    }

    #[test]
    fn golden_empty_content_user() {
        check_golden("empty_content_user");
    }

    #[test]
    fn golden_unicode_newlines() {
        check_golden("unicode_newlines");
    }

    #[test]
    fn golden_reasoning_history() {
        check_golden("reasoning_history");
    }

    #[test]
    fn golden_unresolved_tool_results() {
        check_golden("unresolved_tool_results");
    }

    #[test]
    fn golden_empty_arguments() {
        check_golden("empty_arguments");
    }

    #[test]
    fn golden_mixed_argument_types() {
        check_golden("mixed_argument_types");
    }

    #[test]
    fn golden_thinking_off_with_reasoning_history() {
        check_golden("thinking_off_with_reasoning_history");
    }

    #[test]
    fn golden_flat_tool_spec() {
        check_golden("flat_tool_spec");
    }

    // -----------------------------------------------------------------
    // split_thinking
    // -----------------------------------------------------------------

    #[test]
    fn thinking_plain_text_has_no_reasoning() {
        assert_eq!(split_thinking("hello world"), (String::new(), "hello world".into()));
    }

    #[test]
    fn thinking_single_block() {
        assert_eq!(
            split_thinking("<think>inner</think>outer"),
            ("inner".into(), "outer".into())
        );
    }

    #[test]
    fn thinking_multiple_blocks_concatenate_in_order() {
        let (reasoning, content) = split_thinking("a<think>r1</think>b<think>r2</think>c");
        assert_eq!(reasoning, "r1r2");
        assert_eq!(content, "abc");
    }

    #[test]
    fn thinking_unterminated_at_eof_runs_to_end() {
        assert_eq!(
            split_thinking("pre<think>still reasoning..."),
            ("still reasoning...".into(), "pre".into())
        );
    }

    #[test]
    fn thinking_stray_close_is_literal_content() {
        assert_eq!(
            split_thinking("x</think>y"),
            (String::new(), "x</think>y".into())
        );
    }

    #[test]
    fn thinking_nested_open_is_literal_reasoning_text() {
        assert_eq!(
            split_thinking("<think>a<think>b</think>c"),
            ("a<think>b".into(), "c".into())
        );
    }

    // -----------------------------------------------------------------
    // parse_tool_calls
    // -----------------------------------------------------------------

    #[test]
    fn tool_calls_single_wellformed() {
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, "");
        assert_eq!(
            calls,
            vec![ParsedToolCall {
                name: "get_weather".into(),
                arguments: "{\"city\": \"Paris\"}".into(),
            }]
        );
    }

    #[test]
    fn tool_calls_multiple_in_order() {
        let block = |name: &str, params: &str| {
            format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
        };
        let text = format!(
            "before{}middle{}after",
            block("a", "<parameter=x>\n1\n</parameter>\n"),
            block("b", "<parameter=y>\n2\n</parameter>\n")
        );
        let (rest, calls) = parse_tool_calls(&text);
        assert_eq!(rest, "beforemiddleafter");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[0].arguments, "{\"x\": 1}");
        assert_eq!(calls[1].name, "b");
        assert_eq!(calls[1].arguments, "{\"y\": 2}");
    }

    #[test]
    fn tool_calls_no_parameters_is_empty_object() {
        let text = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn tool_calls_json_typed_values_are_renormalized() {
        // Raw parameter text JSON-parses -> re-serialized through json_dumps.
        let text = "<tool_call>\n<function=f>\n<parameter=n>\n3\n</parameter>\n\
                    <parameter=b>\ntrue\n</parameter>\n<parameter=z>\n{\"k\": 1}\n</parameter>\n\
                    </function>\n</tool_call>";
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls[0].arguments, "{\"n\": 3, \"b\": true, \"z\": {\"k\": 1}}");
    }

    #[test]
    fn tool_calls_missing_function_tag_stays_literal() {
        let text = "<tool_call>\nno function here\n</tool_call>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, text);
        assert!(calls.is_empty());
    }

    #[test]
    fn tool_calls_unclosed_block_stays_literal() {
        let text = "x<tool_call>\n<function=f>\n</function>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, text);
        assert!(calls.is_empty());
    }

    #[test]
    fn tool_calls_unclosed_function_stays_literal() {
        let text = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</tool_call>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, text);
        assert!(calls.is_empty());
    }

    #[test]
    fn tool_calls_unclosed_parameter_stays_literal() {
        let text = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, text);
        assert!(calls.is_empty());
    }

    #[test]
    fn tool_calls_stray_close_is_literal() {
        let text = "</tool_call>";
        let (rest, calls) = parse_tool_calls(text);
        assert_eq!(rest, text);
        assert!(calls.is_empty());
    }

    // -----------------------------------------------------------------
    // ToolCallScanner
    // -----------------------------------------------------------------

    fn pieces_to_string(pieces: &[StreamPiece]) -> (String, String) {
        // (reasoning, content) concatenation, for agreement checks.
        let mut r = String::new();
        let mut c = String::new();
        for p in pieces {
            match p {
                StreamPiece::ReasoningDelta(s) => r.push_str(s),
                StreamPiece::ContentDelta(s) => c.push_str(s),
                _ => {}
            }
        }
        (r, c)
    }

    fn calls_from_pieces(pieces: &[StreamPiece]) -> Vec<ParsedToolCall> {
        let mut calls: Vec<ParsedToolCall> = Vec::new();
        let mut cur: Option<(String, String)> = None;
        for p in pieces {
            match p {
                StreamPiece::ToolCallName(n) => cur = Some((n.clone(), String::new())),
                StreamPiece::ToolCallArgs(a) => {
                    if let Some((n, acc)) = cur.take() {
                        // Args arrives after Name; assemble.
                        calls.push(ParsedToolCall { name: n, arguments: acc + a });
                    }
                }
                _ => {}
            }
        }
        calls
    }

    #[test]
    fn scanner_think_then_content() {
        let mut sc = ToolCallScanner::new();
        let mut pieces = sc.feed("<think>hi</think>bye");
        pieces.extend(sc.finish());
        assert_eq!(pieces, vec![StreamPiece::ReasoningDelta("hi".into()), StreamPiece::ContentDelta("bye".into())]);
    }

    #[test]
    fn scanner_tool_call_emits_all_four_pieces_at_close() {
        let mut sc = ToolCallScanner::new();
        let text = "ok <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call> done";
        let mut pieces = sc.feed(text);
        pieces.extend(sc.finish());
        assert_eq!(
            pieces,
            vec![
                StreamPiece::ContentDelta("ok ".into()),
                StreamPiece::ToolCallBegin(0),
                StreamPiece::ToolCallName("get_weather".into()),
                StreamPiece::ToolCallArgs("{\"city\": \"Paris\"}".into()),
                StreamPiece::ToolCallEnd(0),
                StreamPiece::ContentDelta(" done".into()),
            ]
        );
    }

    #[test]
    fn scanner_markers_split_across_chunks() {
        let mut sc = ToolCallScanner::new();
        let mut pieces = Vec::new();
        for chunk in ["<thi", "nk>rea", "son</th", "ink>ans", "wer"] {
            pieces.extend(sc.feed(chunk));
        }
        pieces.extend(sc.finish());
        assert_eq!(pieces_to_string(&pieces), ("reason".to_string(), "answer".to_string()));
    }

    #[test]
    fn scanner_unterminated_tool_call_flushes_literal_at_finish() {
        let mut sc = ToolCallScanner::new();
        let text = "head <tool_call>\n<function=f>\n<parameter=a>\n1";
        let mut pieces = sc.feed(text);
        pieces.extend(sc.finish());
        // The malformed block must come back as literal content text.
        assert_eq!(pieces_to_string(&pieces).1, "head ".to_string() + &text["head ".len()..]);
        assert!(!pieces.iter().any(|p| matches!(p, StreamPiece::ToolCallBegin(_))));
    }

    #[test]
    fn scanner_tool_markers_inside_think_are_literal_reasoning() {
        let mut sc = ToolCallScanner::new();
        let text = "<think><tool_call>x</tool_call></think>after";
        let mut pieces = sc.feed(text);
        pieces.extend(sc.finish());
        assert_eq!(
            pieces_to_string(&pieces),
            ("<tool_call>x</tool_call>".to_string(), "after".to_string())
        );
    }

    /// The scanner must agree with the buffered composition
    /// (split_thinking -> parse_tool_calls) regardless of chunking.
    #[test]
    fn scanner_agrees_with_buffered_parsers() {
        let samples = [
            "plain text only",
            "<think>deep thought</think>visible answer",
            "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
            "pre <think>mixed <tool_call>\n<function=g>\n</function>\n</tool_call> post</think>tail <tool_call>\n<function=h>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>",
            "<think>unterminated",
            "<tool_call>malformed span",
            "edge <think></think><think>second</think>end",
        ];
        for text in samples {
            let (b_reasoning, b_content) = split_thinking(text);
            let (b_rest, b_calls) = parse_tool_calls(&b_content);

            let mut sc = ToolCallScanner::new();
            let mut one_shot = sc.feed(text);
            one_shot.extend(sc.finish());
            let (r1, c1) = pieces_to_string(&one_shot);
            assert_eq!((r1, c1), (b_reasoning.clone(), b_rest.clone()), "one-shot mismatch for {text:?}");
            assert_eq!(calls_from_pieces(&one_shot), b_calls, "one-shot calls mismatch for {text:?}");

            // 1-char chunks: same aggregate result.
            let mut sc2 = ToolCallScanner::new();
            let mut streamed = Vec::new();
            for ch in text.chars() {
                streamed.extend(sc2.feed(&ch.to_string()));
            }
            streamed.extend(sc2.finish());
            let (r2, c2) = pieces_to_string(&streamed);
            assert_eq!((r2, c2), (b_reasoning, b_rest), "streamed mismatch for {text:?}");
            assert_eq!(calls_from_pieces(&streamed), b_calls, "streamed calls mismatch for {text:?}");
        }
    }

    #[test]
    fn prefilled_think_splits_reasoning_from_answer() {
        let text = "\nThe user said hi.\n</think>\n\nHi! How can I help?";
        let (r, c) = split_thinking(&format!("<think>{text}"));
        assert_eq!(r.trim(), "The user said hi.");
        assert_eq!(c.trim(), "Hi! How can I help?");
        let mut sc = ToolCallScanner::in_think();
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in text.chars() {
            for p in sc.feed(&ch.to_string()) {
                match p {
                    StreamPiece::ReasoningDelta(t) => reasoning.push_str(&t),
                    StreamPiece::ContentDelta(t) => content.push_str(&t),
                    _ => {}
                }
            }
        }
        for p in sc.finish() {
            if let StreamPiece::ContentDelta(t) = p { content.push_str(&t) }
        }
        assert_eq!(reasoning.trim(), "The user said hi.");
        assert_eq!(content.trim(), "Hi! How can I help?");
    }
}
