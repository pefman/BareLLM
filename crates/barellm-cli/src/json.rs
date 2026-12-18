//! Minimal zero-dependency JSON parser for fixture files.
//!
//! Supports the JSON grammar used by the tokenizer goldens
//! (`/tmp/q4tok/fixture_edge.json`): objects, arrays, strings (with `\u`
//! escapes incl. surrogate pairs), numbers, `true`/`false`/`null`.
//! Enough for `barellm tok checktok`; not a general-purpose library.

use std::fmt;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

/// Parse failure: message + byte offset into the input.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonError {
    pub msg: String,
    pub pos: usize,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.pos, self.msg)
    }
}

impl Json {
    /// Object member lookup by key.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    /// Integer values only (fixture ids are always integral).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Num(x) if x.fract() == 0.0 => Some(*x as i64),
            _ => None,
        }
    }

    /// Any numeric value as an f64 (used by the OpenAI server for
    /// `temperature` and other fractional request fields).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(x) => Some(*x),
            _ => None,
        }
    }

    /// Boolean value.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Array of integrals → `Vec<i32>` (token ids). `None` if any element
    /// is missing, non-integral, or out of i32 range.
    pub fn i32_array(&self) -> Option<Vec<i32>> {
        let a = self.as_arr()?;
        let mut out = Vec::with_capacity(a.len());
        for e in a {
            let x = e.as_i64()?;
            if x < i32::MIN as i64 || x > i32::MAX as i64 {
                return None;
            }
            out.push(x as i32);
        }
        Some(out)
    }
}

/// Maximum container nesting depth. The parser is recursive-descent and
/// parses UNTRUSTED input (`barellm serve` request bodies), so unbounded
/// nesting would let a hostile body overflow the stack; past this cap
/// `parse` returns an error instead. 256 is far above any legitimate
/// OpenAI request body.
const MAX_DEPTH: usize = 256;

/// Parse a complete JSON document. Trailing non-whitespace is an error.
pub fn parse(text: &str) -> Result<Json, JsonError> {
    let mut p = Parser {
        b: text.as_bytes(),
        i: 0,
    };
    p.skip_ws();
    let v = p.value(0)?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(p.err("trailing characters"));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &str) -> JsonError {
        JsonError {
            msg: msg.to_string(),
            pos: self.i,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn skip_ws(&mut self) {
        while matches!(
            self.peek(),
            Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r')
        ) {
            self.i += 1;
        }
    }

    /// Parse one JSON value at nesting level `depth`. Past `MAX_DEPTH`
    /// containers, fail cleanly instead of overflowing the stack.
    fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("nesting depth exceeded"));
        }
        match self.peek() {
            None => Err(self.err("unexpected end of input")),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            Some(c) => Err(self.err(&format!("unexpected byte 0x{c:02x}"))),
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, JsonError> {
        for (k, wc) in word.bytes().enumerate() {
            if self.peek() != Some(wc) {
                return Err(self.err(&format!("expected '{word}' (mismatch at +{k})")));
            }
            self.i += 1;
        }
        Ok(v)
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let start = self.i;
        self.eat(b'-');
        let mut digits = 0;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.i += 1;
            digits += 1;
        }
        if digits == 0 {
            return Err(self.err("invalid number"));
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            let mut frac = 0;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
                frac += 1;
            }
            if frac == 0 {
                return Err(self.err("invalid number: no digits after '.'"));
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            let mut expo = 0;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
                expo += 1;
            }
            if expo == 0 {
                return Err(self.err("invalid number: no digits in exponent"));
            }
        }
        let s =
            std::str::from_utf8(&self.b[start..self.i]).map_err(|_| self.err("invalid number"))?;
        s.parse::<f64>()
            .map(Json::Num)
            .map_err(|_| self.err("number out of range"))
    }

    fn string(&mut self) -> Result<String, JsonError> {
        debug_assert_eq!(self.peek(), Some(b'"'));
        self.i += 1;
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(self.err("unterminated string"));
            };
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(e) = self.peek() else {
                        return Err(self.err("unterminated escape"));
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
                        b'u' => self.push_unicode_escape(&mut out)?,
                        other => {
                            return Err(self.err(&format!("unknown escape \\{}", other as char)));
                        }
                    }
                }
                0x00..=0x1f => return Err(self.err("control character in string")),
                // Multi-byte UTF-8: lead byte already consumed; copy it plus
                // all continuation bytes, then validate.
                _ => {
                    let start = self.i - 1;
                    while matches!(self.peek(), Some(c2) if c2 >= 0x80) {
                        self.i += 1;
                    }
                    let s = std::str::from_utf8(&self.b[start..self.i])
                        .map_err(|_| self.err("invalid UTF-8 in string"))?;
                    out.push_str(s);
                }
            }
        }
    }

    fn push_unicode_escape(&mut self, out: &mut String) -> Result<(), JsonError> {
        let cp = self.hex4()?;
        if (0xD800..=0xDBFF).contains(&cp) {
            // High surrogate: must be followed by \uDC00..\uDFFF.
            if self.peek() == Some(b'\\') && self.b.get(self.i + 1) == Some(&b'u') {
                self.i += 2;
                let lo = self.hex4()?;
                if (0xDC00..=0xDFFF).contains(&lo) {
                    let combined = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    let ch =
                        char::from_u32(combined).ok_or_else(|| self.err("bad surrogate pair"))?;
                    out.push(ch);
                } else {
                    return Err(self.err("bad low surrogate"));
                }
            } else {
                return Err(self.err("lone high surrogate"));
            }
        } else if (0xDC00..=0xDFFF).contains(&cp) {
            return Err(self.err("lone low surrogate"));
        } else {
            let ch = char::from_u32(cp).ok_or_else(|| self.err("bad code point"))?;
            out.push(ch);
        }
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let mut v: u32 = 0;
        for _ in 0..4 {
            let Some(c) = self.peek() else {
                return Err(self.err("truncated \\u escape"));
            };
            let d = match c {
                b'0'..=b'9' => (c - b'0') as u32,
                b'a'..=b'f' => (c - b'a' + 10) as u32,
                b'A'..=b'F' => (c - b'A' + 10) as u32,
                _ => return Err(self.err("invalid hex digit in \\u escape")),
            };
            v = v * 16 + d;
            self.i += 1;
        }
        Ok(v)
    }

    fn array(&mut self, depth: usize) -> Result<Json, JsonError> {
        debug_assert_eq!(self.peek(), Some(b'['));
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.eat(b']') {
            return Ok(Json::Arr(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                return Ok(Json::Arr(items));
            }
            return Err(self.err("expected ',' or ']'"));
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, JsonError> {
        debug_assert_eq!(self.peek(), Some(b'{'));
        self.i += 1;
        let mut members = Vec::new();
        self.skip_ws();
        if self.eat(b'}') {
            return Ok(Json::Obj(members));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key"));
            }
            let key = self.string()?;
            self.skip_ws();
            if !self.eat(b':') {
                return Err(self.err("expected ':'"));
            }
            self.skip_ws();
            let val = self.value(depth + 1)?;
            members.push((key, val));
            self.skip_ws();
            if self.eat(b',') {
                continue;
            }
            if self.eat(b'}') {
                return Ok(Json::Obj(members));
            }
            return Err(self.err("expected ',' or '}'"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scalars() {
        assert_eq!(parse("null").unwrap(), Json::Null);
        assert_eq!(parse("true").unwrap(), Json::Bool(true));
        assert_eq!(parse("  false  ").unwrap(), Json::Bool(false));
        assert_eq!(parse("42").unwrap(), Json::Num(42.0));
        assert_eq!(parse("-3.5e2").unwrap(), Json::Num(-350.0));
        assert_eq!(parse("\"hi\"").unwrap(), Json::Str("hi".into()));
        assert_eq!(
            parse("\"a\\nb\\u00e9\"").unwrap(),
            Json::Str("a\nb\u{e9}".into())
        );
    }

    #[test]
    fn parses_fixture_shape() {
        let j = parse(r#"{"cases": [{"text": "it's", "ids": [275, 579]}], "n_vocab": 248320}"#)
            .unwrap();
        assert_eq!(j.get("n_vocab").and_then(|v| v.as_i64()), Some(248_320));
        let cases = j.get("cases").unwrap().as_arr().unwrap();
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].get("text").unwrap().as_str(), Some("it's"));
        assert_eq!(
            cases[0].get("ids").unwrap().i32_array(),
            Some(vec![275, 579])
        );
    }

    #[test]
    fn parses_surrogate_pairs() {
        let j = parse(r#""\ud83d\ude00""#).unwrap();
        assert_eq!(j.as_str(), Some("\u{1f600}"));
    }

    #[test]
    fn empty_containers() {
        assert_eq!(parse("[]").unwrap(), Json::Arr(vec![]));
        assert_eq!(parse("{}").unwrap(), Json::Obj(vec![]));
        assert_eq!(parse("[1,2,3]").unwrap().i32_array(), Some(vec![1, 2, 3]));
        assert_eq!(parse("[1.5]").unwrap().i32_array(), None);
    }

    #[test]
    fn whitespace_tolerance() {
        let j = parse("{\n  \"a\" : [ 1 , 2 ]\n}").unwrap();
        assert_eq!(j.get("a").unwrap().i32_array(), Some(vec![1, 2]));
    }

    #[test]
    fn errors_are_reported() {
        assert!(parse("").is_err());
        assert!(parse("{\"a\":}").is_err());
        assert!(parse("[1,").is_err());
        assert!(parse("\"abc").is_err());
        assert!(parse("1 2").is_err()); // trailing characters
        assert!(parse("tru").is_err());
        assert!(parse("\"\\ud83d\"").is_err()); // lone high surrogate
        assert!(parse("[1,]").is_err());
        assert!(parse("{\"a\": 1}").unwrap().get("b").is_none());
    }

    #[test]
    fn json_depth_cap_rejects_untrusted_input() {
        // Untrusted request bodies must not be able to overflow the stack:
        // 100k-deep `[` nesting has to come back as a clean error, not a
        // crash. (T0-4 DoS against `barellm serve`.)
        let deep = "[".repeat(100_000);
        let e = parse(&deep).expect_err("depth cap must reject 100k-deep nesting");
        assert!(e.msg.contains("depth"), "unexpected error: {e}");
    }

    #[test]
    fn json_depth_allows_legitimate_nesting() {
        // The cap must sit far above real request bodies: 50-deep nesting
        // still parses, all the way down to the innermost value.
        let body = format!("{}\"x\"{}", "[".repeat(50), "]".repeat(50));
        let j = parse(&body).expect("50-deep nesting must parse");
        let mut v = &j;
        let mut depth = 0;
        while let Some(a) = v.as_arr() {
            v = &a[0];
            depth += 1;
        }
        assert_eq!(depth, 50);
        assert_eq!(v.as_str(), Some("x"));
    }
}
