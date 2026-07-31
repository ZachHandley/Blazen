//! Always-on chat bot — a long-lived agent you talk to over stdin.
//!
//! Demonstrates the always-on primitives:
//!   * [`Bot`] — a live agent built on a `.live()` (unlimited-timeout) workflow
//!     that keeps conversation memory across turns.
//!   * [`Bot::send`] — inject a user message into the running loop (a "signal").
//!   * [`Bot::responses`] — stream the bot's replies as they are produced.
//!   * [`Bot::shutdown`] — end the live loop cleanly.
//!
//! Run with an `OpenAI` key:
//! ```bash
//! OPENAI_API_KEY=sk-... cargo run -p blazen --example always_on_bot
//! ```
//! Then type messages; send `quit` (or EOF / Ctrl-D) to stop.

use std::env;
use std::sync::Arc;

use blazen::llm::Model;
use blazen::llm::providers::openai::OpenAiProvider;
use blazen::prelude::*;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio_stream::StreamExt;

#[tokio::main]
async fn main() -> Result<()> {
    let api_key =
        env::var("OPENAI_API_KEY").expect("set OPENAI_API_KEY to run the always-on bot example");

    // Any chat Model works; the Bot drives the agent loop per message.
    let model: Arc<dyn Model> = Arc::new(OpenAiProvider::new(api_key));

    // Build a live, always-on bot. Caching is on by default (CachePolicy::Auto),
    // and `inject_time` prepends the current UTC time to each turn's context.
    let bot = Bot::builder(model)
        .system_prompt("You are a concise, friendly assistant. Keep replies short.")
        .inject_time(true)
        // Shut the loop down automatically after 10 minutes of silence.
        .idle_timeout(std::time::Duration::from_mins(10))
        .build()
        .await?;

    // Stream the bot's replies on a background task.
    let mut responses = bot.responses();
    let printer = tokio::spawn(async move {
        while let Some(reply) = responses.next().await {
            println!("bot> {}", reply.text);
        }
    });

    println!("Always-on bot ready. Type a message (or `quit`):");
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let msg = line.trim();
        if msg.is_empty() {
            continue;
        }
        if msg.eq_ignore_ascii_case("quit") || msg.eq_ignore_ascii_case("exit") {
            break;
        }
        // Inject the user message into the running loop.
        bot.send(msg)?;
    }

    // End the live loop; the response stream closes and the printer task finishes.
    bot.shutdown()?;
    let _ = printer.await;
    println!("Bot shut down.");
    Ok(())
}
