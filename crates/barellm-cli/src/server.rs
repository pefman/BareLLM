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
//! Endpoints:
//! - `GET  /health`           — liveness/readiness probe.
//! - `GET  /v1/models`        — list the served model.
//! - `POST /v1/chat/completions` — OpenAI chat surface (todo #58):
//!   [`crate::api::openai_chat::handle_chat_completions`].
//! - `POST /v1/completions`   — raw-prompt completion:
//!   [`crate::api::openai_chat::handle_completions`].
//! - `POST /v1/responses`     — OpenAI Responses API surface (todo #59):
//!   [`crate::api::openai_responses::handle_responses`].
//! - `POST /v1/messages`      — Anthropic Messages surface (todo #59):
//!   [`crate::api::anthropic::handle_messages`].
//!
//! Hardening (todo #58 pin): request bodies are capped at
//! [`crate::api::openai_chat::MAX_BODY`] (8 MiB) and rejected with a 413
//! JSON error BEFORE allocation; every error response uses the pinned
//! OpenAI error shape ([`crate::api::openai_chat::error_body`]).
//!
//! NOTE: This module is intentionally `#![deny(missing_docs)`-clean and has
//! no `unsafe`. It does NOT launch a full LLM run on its own — the server only
//! decodes when a client actually sends a request. Starting the server is a
//! deliberate act by the operator (the `serve` subcommand), consistent with
//! the AGENTS.md rule about not launching LLM runs unprompted.

use std::io::{BufRead, BufReader, Read};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;

use crate::api::anthropic::handle_messages;
use crate::api::core::Engine;
use crate::api::openai_chat::{
    error_body, handle_chat_completions, handle_completions, json_string, unix_now, write_error,
    write_json, MAX_BODY,
};
use crate::api::openai_responses::handle_responses;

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

    // Body — hard cap BEFORE allocation (todo #58 pin): a Content-Length
    // above MAX_BODY gets a 413 JSON error and the connection closes; the
    // buffer is never allocated and the (unsent) body is never read.
    if content_length > MAX_BODY {
        return write_error(
            &mut stream,
            413,
            &error_body("request body exceeds the 8 MiB limit"),
        );
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    // Route.
    let path_only = path.split('?').next().unwrap_or("/").to_string();
    match (method.as_str(), path_only.as_str()) {
        ("GET", "/health") => write_json(&mut stream, 200, r#"{"status":"ok"}"#),
        ("GET", "/v1/models") => write_models(&mut stream, &engine.model_id),
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, engine, &body)
        }
        ("POST", "/v1/completions") => handle_completions(&mut stream, engine, &body),
        ("POST", "/v1/responses") => handle_responses(&mut stream, engine, &body),
        ("POST", "/v1/messages") => handle_messages(&mut stream, engine, &body),
        _ => write_error(
            &mut stream,
            404,
            &error_body(&format!("no route for {method} {path_only}")),
        ),
    }
}

/// `GET /v1/models` — single-model list.
fn write_models(stream: &mut TcpStream, model_id: &str) -> std::io::Result<()> {
    let created = unix_now();
    let body = format!(
        r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{created},"owned_by":"barellm"}}]}}"#,
        json_string(model_id)
    );
    write_json(stream, 200, &body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::time::Duration;

    /// Synthetic CPU engine for routing/hardening tests (never decodes).
    fn test_engine() -> Arc<Engine> {
        Arc::new(Engine::new_barellm(
            "test-model".to_string(),
            crate::barellm_loader::test_support::synthetic_engine_model(),
            crate::barellm_loader::test_support::synthetic_engine_vocab(),
        ))
    }

    /// Send a raw request over a real socket pair, run handle_connection,
    /// and return the full response bytes.
    fn round_trip(engine: &Arc<Engine>, request: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (server, _peer) = listener.accept().unwrap();
        client.write_all(request.as_bytes()).unwrap();
        handle_connection(server, engine).unwrap();
        let mut out = Vec::new();
        client.read_to_end(&mut out).unwrap();
        String::from_utf8_lossy(&out).to_string()
    }

    #[test]
    fn health_models_and_unknown_route() {
        let engine = test_engine();

        let r = round_trip(&engine, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 200 OK\r\n"), "{r}");
        assert!(r.contains(r#"{"status":"ok"}"#), "{r}");

        let r = round_trip(&engine, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(r.contains(r#""id":"test-model""#), "{r}");
        assert!(r.contains(r#""object":"model""#), "{r}");
        assert!(r.contains(r#""owned_by":"barellm""#), "{r}");

        let r = round_trip(&engine, "GET /nope HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 404 Not Found\r\n"), "{r}");
        assert!(r.contains(r#""type":"invalid_request_error""#), "{r}");
    }

    #[test]
    fn oversized_content_length_is_413_before_allocation() {
        let engine = test_engine();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (server, _peer) = listener.accept().unwrap();
        // Bound the server's reads: WITHOUT the pre-allocation check the
        // handler would block on read_exact forever (the oversized body
        // is never sent) — the timeout keeps a regression a clean failure
        // instead of a hung suite.
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY + 1
        );
        client.write_all(req.as_bytes()).unwrap();
        // With the pin in place the handler answers 413 without reading
        // the body at all.
        handle_connection(server, &engine).unwrap();
        let mut buf = [0u8; 512];
        let n = client.read(&mut buf).unwrap();
        let head = String::from_utf8_lossy(&buf[..n]);
        assert!(
            head.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "{head}"
        );
        assert!(head.contains(r#"{"error":{"message""#), "{head}");
    }

    #[test]
    fn responses_route_parses_before_engine() {
        let engine = test_engine();
        // The parse-error path (missing input) 400s without touching the
        // engine at all.
        let body = r#"{"max_output_tokens":8}"#;
        let req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r = round_trip(&engine, &req);
        assert!(r.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{r}");
        assert!(r.contains(r#""type":"invalid_request_error""#), "{r}");
        assert!(r.contains("input"), "{r}");
    }

    #[test]
    fn messages_route_parses_before_engine() {
        let engine = test_engine();
        // Missing max_tokens (required) 400s with the Anthropic error
        // shape, without touching the engine.
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r = round_trip(&engine, &req);
        assert!(r.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{r}");
        assert!(
            r.contains(r#""type":"invalid_request_error""#),
            "{r}"
        );
        assert!(r.contains("max_tokens"), "{r}");
    }
}
