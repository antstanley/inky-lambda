//! Minimal zero-dependency RFC 8259 JSON parser and serializer for
//! AWS Lambda Runtime API events and OpenAI-compatible HTTP endpoints.

use std::fmt::Write;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(Vec<(String, JsonValue)>),
}

pub fn json_str(s: &str) -> String {
    JsonValue::Str(s.to_string()).to_json()
}

pub const MAX_JSON_DEPTH: usize = 128;

#[allow(dead_code)]
impl JsonValue {
    pub fn parse(input: &str) -> Result<JsonValue, String> {
        let mut p = Parser {
            b: input.as_bytes(),
            i: 0,
            depth: 0,
        };
        p.ws();
        let v = p.val()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("trailing bytes at offset {}", p.i));
        }
        Ok(v)
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Obj(pairs) => pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Num(n) => {
                if n.is_finite() {
                    let _ = write!(out, "{n}");
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::Str(s) => write_escaped_str(s, out),
            JsonValue::Arr(a) => {
                out.push('[');
                for (idx, item) in a.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Obj(pairs) => {
                out.push('{');
                for (idx, (k, v)) in pairs.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn val(&mut self) -> Result<JsonValue, String> {
        self.ws();
        match self.peek() {
            Some(b'n') => self.lit(b"null", JsonValue::Null),
            Some(b't') => self.lit(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.lit(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.str().map(JsonValue::Str),
            Some(b'[') => self.arr(),
            Some(b'{') => self.obj(),
            Some(b'-' | b'0'..=b'9') => self.num(),
            Some(c) => Err(format!("unexpected char '{}' at {}", c as char, self.i)),
            None => Err("unexpected EOF".into()),
        }
    }

    fn lit(&mut self, expected: &[u8], out: JsonValue) -> Result<JsonValue, String> {
        if self.b[self.i..].starts_with(expected) {
            self.i += expected.len();
            Ok(out)
        } else {
            Err(format!("invalid literal at {}", self.i))
        }
    }

    fn hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".into());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4])
            .map_err(|_| "invalid utf-8 in \\u escape".to_string())?;
        let v = u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape {s}"))?;
        self.i += 4;
        Ok(v)
    }

    fn str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if c == b'\\' {
                self.i += 1;
                let esc = self.peek().ok_or("truncated escape")?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if !self.b[self.i..].starts_with(b"\\u") {
                                return Err("missing low surrogate".into());
                            }
                            self.i += 2;
                            let u2 = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("invalid low surrogate".into());
                            }
                            let cp = 0x10000
                                + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            out.push(char::from_u32(cp).ok_or("bad surrogate codepoint")?);
                        } else {
                            out.push(char::from_u32(u1 as u32).ok_or("bad unicode scalar")?);
                        }
                    }
                    _ => return Err(format!("unknown escape \\{}", esc as char)),
                }
            } else {
                // Decode UTF-8 slice until next quote or backslash
                let start = self.i;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                    self.i += 1;
                }
                let seg = std::str::from_utf8(&self.b[start..self.i])
                    .map_err(|_| "invalid utf-8 in JSON string".to_string())?;
                out.push_str(seg);
            }
        }
        Err("unterminated string".into())
    }

    fn num(&mut self) -> Result<JsonValue, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid number '{s}'"))?;
        Ok(JsonValue::Num(n))
    }

    fn arr(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded ({MAX_JSON_DEPTH})"));
        }
        self.depth += 1;
        let res = self.arr_inner();
        self.depth -= 1;
        res
    }

    fn arr_inner(&mut self) -> Result<JsonValue, String> {
        self.i += 1;
        self.ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JsonValue::Arr(items));
        }
        loop {
            items.push(self.val()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JsonValue::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.i)),
            }
        }
    }

    fn obj(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded ({MAX_JSON_DEPTH})"));
        }
        self.depth += 1;
        let res = self.obj_inner();
        self.depth -= 1;
        res
    }

    fn obj_inner(&mut self) -> Result<JsonValue, String> {
        self.i += 1;
        self.ws();
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JsonValue::Obj(pairs));
        }
        loop {
            self.ws();
            let k = self.str()?;
            self.ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.val()?;
            pairs.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JsonValue::Obj(pairs));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_roundtrip_and_surrogates() {
        let s = r#"{"prompt":"Hello \"world\"\n\uD83E\uDD80","max_tokens":128,"temp":0.5,"flag":true,"arr":[1,null,"x"]}"#;
        let v = JsonValue::parse(s).unwrap();
        assert_eq!(v.get("prompt").and_then(JsonValue::as_str), Some("Hello \"world\"\n🦀"));
        assert_eq!(v.get("max_tokens").and_then(JsonValue::as_usize), Some(128));
        assert_eq!(v.get("temp").and_then(JsonValue::as_f64), Some(0.5));
        assert_eq!(v.get("flag").and_then(JsonValue::as_bool), Some(true));
        let ser = v.to_json();
        let v2 = JsonValue::parse(&ser).unwrap();
        assert_eq!(v, v2);
    }

    #[test]
    fn test_json_rejects_malformed() {
        assert!(JsonValue::parse("{bad}").is_err());
        assert!(JsonValue::parse("{\"a\":1} trailing").is_err());
    }

    #[test]
    fn test_json_depth_limit_on_spawned_thread() {
        let handle = std::thread::spawn(|| {
            // Deeply nested arrays and objects must return Err without overflowing stack (R2-02)
            let deep_arr = "[".repeat(100_000);
            assert!(JsonValue::parse(&deep_arr).is_err());

            let deep_obj = "{\"a\":".repeat(100_000);
            assert!(JsonValue::parse(&deep_obj).is_err());

            // Exact limit must parse cleanly; limit + 1 must be rejected
            let ok_arr = format!("{}{}", "[".repeat(MAX_JSON_DEPTH), "]".repeat(MAX_JSON_DEPTH));
            assert!(JsonValue::parse(&ok_arr).is_ok());

            let bad_arr = format!(
                "{}{}",
                "[".repeat(MAX_JSON_DEPTH + 1),
                "]".repeat(MAX_JSON_DEPTH + 1)
            );
            assert!(JsonValue::parse(&bad_arr).is_err());

            let ok_obj = format!(
                "{}1{}",
                "{\"a\":".repeat(MAX_JSON_DEPTH),
                "}".repeat(MAX_JSON_DEPTH)
            );
            assert!(JsonValue::parse(&ok_obj).is_ok());

            let bad_obj = format!(
                "{}1{}",
                "{\"a\":".repeat(MAX_JSON_DEPTH + 1),
                "}".repeat(MAX_JSON_DEPTH + 1)
            );
            assert!(JsonValue::parse(&bad_obj).is_err());
        });
        handle.join().expect("parser thread must not overflow stack");
    }
}
