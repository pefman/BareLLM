//! `api/` — request translation + engine glue for `barellm serve`
//! (BareLLM v1.0, todo #57).
//!
//! - [`core`]: the shared inference engine — [`core::Engine`] owns the
//!   loaded model + vocab + `GpuCtx`, and translates wire requests into
//!   [`core::ApiRequest`]s, running the SAME decode loop (sampling, stop
//!   handling, GPU context) `barellm gen` runs. Buffered
//!   [`core::Engine::generate`] and streaming [`core::Engine::generate_stream`]
//!   share one decode path; streaming pushes [`chat_template::StreamPiece`]s
//!   through a caller-supplied callback as they are parsed.
//! - [`openai_chat`]: the OpenAI Chat Completions wire surface (todo #58) —
//!   parsing, serialization, SSE framing, and handlers.
//! - [`openai_responses`]: the OpenAI Responses API wire surface (todo #59) —
//!   flat tools, function_call items, Responses SSE framing.
//! - [`anthropic`]: the Anthropic `/v1/messages` wire surface (todo #59) —
//!   messages with content blocks, `tool_use`/`tool_result`, thinking.
//! - [`accounting`]: GPU planner workload derivation (todo #66) —
//!   [`accounting::build_workload`] turns a loaded model into a
//!   [`barellm_core::model::budget::Workload`]; [`core::size_run`] consumes
//!   it. Pure sizing: no device, no decode.
//!
//! The server itself (todo #57) routes `/health`, `/v1/models`, and the
//! `/v1/*` endpoints to these modules' handlers and enforces the request
//! body cap; all model inference flows through [`core::Engine`].

pub mod accounting;
pub mod anthropic;
pub mod core;
pub mod openai_chat;
pub mod openai_responses;