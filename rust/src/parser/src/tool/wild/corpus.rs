// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The committed corpus of malformed tool calls, run through the deployed
//! parser and the detector.
//!
//! Each case declares what the parser must yield (`calls`, exact arguments
//! included) and whether the leftover text still carries call markup (`wild`).
//! The harness reproduces what the Rust frontend does with a failing block —
//! commit the text parsed so far, reset the parser, latch to plain text for the
//! rest of the response (`src/chat/src/output/default/unified.rs:57-88`) — so a
//! case's verdict is the one a client would see, not the one a happy-path
//! helper would report.
//!
//! Cases run twice: once as one delta, once one character at a time, in both
//! orders a stream can deliver. A case that only works in one of them is a
//! parser bug, not a corpus detail.

use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;
use vllm_tokenizer::DecodedText;

use crate::tool::qwen_coder::Qwen3CoderToolParser;
use crate::tool::test_utils::test_tokenizer;
use crate::tool::{
    Tool, ToolParser, ToolParserContext, ToolParserError, ToolParserEvent, ToolParserOutput,
    WildCallScan,
};

/// Where the corpus lives, relative to the crate root.
const CORPUS_DIR: &str = "tests/wild_calls";

#[derive(Debug, Deserialize)]
struct Manifest {
    tools: Vec<ShippedTool>,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct ShippedTool {
    name: String,
    parameters: Value,
}

#[derive(Debug, Deserialize)]
struct Case {
    id: String,
    file: String,
    class: String,
    #[serde(default)]
    calls: Vec<ExpectedCall>,
    #[serde(default)]
    text_equals: Option<String>,
    #[serde(default)]
    text_contains: Option<String>,
    wild: bool,
    note: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct ExpectedCall {
    name: String,
    arguments: Value,
}

/// What one run delivered to the client.
#[derive(Debug, Default)]
struct Outcome {
    calls: Vec<ExpectedCall>,
    /// The argument strings as delivered, which is what a client stores and
    /// replays as the assistant message.
    delivered: Vec<String>,
    text: String,
    /// Whether a parse failure latched the rest of the response to plain text.
    latched: bool,
    /// Whether the parser was dropped inside a call at end of stream.
    incomplete_dropped: bool,
}

impl Outcome {
    /// The outcome as one table row.
    fn row(&self, id: &str, class: &str, wild: bool) -> String {
        let calls = self.calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>().join("+");
        let verdict = if !self.calls.is_empty() && !wild {
            "parsed"
        } else if !self.calls.is_empty() {
            "parsed+text"
        } else {
            "text"
        };
        format!(
            "{id}\t{class}\t{verdict}\t[{calls}]\tlatched={}\tdropped={}\twild={wild}",
            self.latched, self.incomplete_dropped
        )
    }
}

/// Run one text through the parser the way the frontend does.
fn run(text: &str, tools: &[Tool], chunk_chars: usize) -> Outcome {
    let mut parser = Qwen3CoderToolParser::create(ToolParserContext {
        tools,
        tokenizer: test_tokenizer(),
    })
    .unwrap();
    let mut outcome = Outcome::default();
    let chunks = if chunk_chars == 0 {
        vec![text]
    } else {
        crate::tool::test_utils::split_by_chars(text, chunk_chars)
    };

    for chunk in chunks {
        if outcome.latched {
            outcome.text.push_str(chunk);
            continue;
        }
        let mut output = ToolParserOutput::default();
        match parser.parse_into(DecodedText::unattributed(chunk), &mut output) {
            Ok(()) => absorb(output, &mut outcome),
            Err(_) => {
                // The frontend keeps what the parser committed, resets it, and
                // stops parsing this response (`unified.rs:88`).
                outcome.latched = true;
                absorb(output, &mut outcome);
                let recovered = parser.reset();
                if recovered.is_empty() {
                    outcome.text.push_str(chunk);
                } else {
                    outcome.text.push_str(&recovered);
                }
            }
        }
    }

    if !outcome.latched {
        match parser.finish() {
            Ok(output) => absorb(output, &mut outcome),
            Err(ToolParserError::IncompleteToolCall { .. }) => {
                // Dropped, like the engine does at `max_tokens`.
                outcome.incomplete_dropped = true;
                let _ = parser.reset();
            }
            Err(_) => {
                outcome.latched = true;
                outcome.text.push_str(&parser.reset());
            }
        }
    }
    outcome
}

/// Fold one parser output into the client-visible outcome.
fn absorb(output: ToolParserOutput, outcome: &mut Outcome) {
    for event in output.coalesce().events {
        match event {
            ToolParserEvent::Text(text) => outcome.text.push_str(&text),
            ToolParserEvent::ToolCall(call) => {
                let Some(name) = call.name else {
                    panic!("a qwen call always carries its name");
                };
                outcome.calls.push(ExpectedCall {
                    name,
                    arguments: serde_json::from_str(&call.arguments)
                        .unwrap_or_else(|error| panic!("arguments are not JSON: {error}")),
                });
                outcome.delivered.push(call.arguments);
            }
        }
    }
}

/// The detector's verdict on one text, and its report for the table.
fn detect(text: &str) -> (bool, String) {
    let mut scan = WildCallScan::new();
    for ch in text.chars() {
        scan.push_str(ch.encode_utf8(&mut [0u8; 4]));
    }
    match scan.report() {
        Some(call) => (
            true,
            format!("{} (fenced {})", call.markers_summary(), call.fenced),
        ),
        None => (false, String::new()),
    }
}

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CORPUS_DIR)
}

/// The corpus manifest and the tools it was produced against.
fn load_corpus() -> (Vec<Tool>, Vec<Case>) {
    let dir = corpus_path();
    let raw = std::fs::read_to_string(dir.join("cases.json"))
        .unwrap_or_else(|error| panic!("cannot read {}/cases.json: {error}", dir.display()));
    let manifest: Manifest = serde_json::from_str(&raw).expect("cases.json is a manifest");
    let tools = manifest
        .tools
        .iter()
        .map(|tool| Tool {
            name: tool.name.clone(),
            description: None,
            parameters: tool.parameters.clone(),
            strict: None,
            defer_loading: None,
        })
        .collect::<Vec<_>>();
    (tools, manifest.cases)
}

/// The corpus, parsed and checked.
fn check_corpus() {
    let dir = corpus_path();
    let (tools, cases) = load_corpus();

    let mut failures = Vec::new();
    let mut rows = Vec::new();
    let cases = &cases;
    // Every client-visible text this run produced, for the client-side detector
    // to be checked against the same bytes. Opt-in: a test writes nothing unless
    // asked (see the report's command).
    let dump_path = std::env::var("WILD_CORPUS_DUMP").ok();
    let mut dump = Vec::new();
    for case in cases {
        let text = std::fs::read_to_string(dir.join(&case.file))
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", case.file));

        // One delta, then one character per delta: the same client must see the
        // same thing whichever way the stream happened to be cut.
        for (mode, chunk) in [("whole", 0usize), ("chars", 1usize)] {
            let outcome = run(&text, &tools, chunk);
            let (wild, report) = detect(&outcome.text);

            if outcome.calls != case.calls {
                failures.push(format!(
                    "{}/{mode}: calls {:?}, expected {:?}",
                    case.id, outcome.calls, case.calls
                ));
            }
            if let Some(expected) = &case.text_equals
                && &outcome.text != expected
            {
                failures.push(format!(
                    "{}/{mode}: text {:?}, expected {:?}",
                    case.id, outcome.text, expected
                ));
            }
            if let Some(expected) = &case.text_contains
                && !outcome.text.contains(expected.as_str())
            {
                failures.push(format!(
                    "{}/{mode}: text {:?} misses {expected:?}",
                    case.id, outcome.text
                ));
            }
            if wild != case.wild {
                failures.push(format!(
                    "{}/{mode}: detector {wild}, expected {}. report: {report}",
                    case.id, case.wild
                ));
            }
            if dump_path.is_some() {
                dump.push(serde_json::json!({
                    "id": case.id,
                    "mode": mode,
                    "text": outcome.text,
                    "expect_wild": case.wild,
                    "rust_wild": wild,
                }));
            }
            if mode == "whole" {
                rows.push(format!(
                    "{}\t{}\t{}",
                    outcome.row(&case.id, &case.class, wild),
                    report,
                    case.note
                ));
            }
        }
    }

    // The table is the report's source; `--nocapture` prints it.
    println!("id\tclass\tverdict\tcalls\tstate\tdetector\tnote");
    for row in &rows {
        println!("{row}");
    }
    if let Some(path) = dump_path {
        std::fs::write(&path, serde_json::to_string_pretty(&dump).unwrap())
            .unwrap_or_else(|error| panic!("cannot write {path}: {error}"));
        println!("dumped {} client-visible texts to {path}", dump.len());
    }

    assert!(
        failures.is_empty(),
        "{} corpus assertion(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn corpus_of_malformed_tool_calls() {
    check_corpus();
}

#[test]
fn every_case_id_is_unique_and_numbered() {
    let dir = corpus_path();
    let (_, cases) = load_corpus();
    let mut ids = cases.iter().map(|case| case.id.clone()).collect::<Vec<_>>();
    let total = ids.len();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), total, "duplicate case id");

    for case in &cases {
        assert!(dir.join(&case.file).is_file(), "missing {}", case.file);
        assert!(!case.note.is_empty(), "{} has no note", case.id);
    }
}

/// A repaired block must reach the client as a call, not as markup.
///
/// What the client stores and replays next turn is the `tool_calls` entry and
/// the text; if the text still carried the raw tags, the model would read its
/// own malformed form back and write it again — the loop the 2026-12-16 report
/// describes.
#[test]
fn a_repaired_call_reaches_the_client_canonically() {
    let dir = corpus_path();
    let (tools, cases) = load_corpus();

    // Every case the parser repairs, and the one call each must yield.
    for (id, name) in [
        ("open-duplicated-two", "bash"),
        ("open-duplicated-three", "bash"),
        ("open-junk-before-reopened", "bash"),
        ("param-nameless-then-named", "todo"),
        ("param-extra-close", "bash"),
        ("close-function-missing", "bash"),
        ("close-tool-call-missing", "bash"),
        ("prod-reopened-bash", "bash"),
    ] {
        let case = cases.iter().find(|case| case.id == id).expect("known case");
        let text = std::fs::read_to_string(dir.join(&case.file)).unwrap();
        let outcome = run(&text, &tools, 1);

        assert_eq!(outcome.calls.len(), 1, "{id}: one call");
        assert_eq!(outcome.calls[0].name, name, "{id}: the call's name");
        let delivered = outcome.delivered.first().expect("one delivered call");
        assert!(
            delivered.starts_with('{') && delivered.ends_with('}'),
            "{id}: arguments are one JSON object, got {delivered}"
        );
        assert!(
            !delivered.contains('<') && !delivered.contains("parameter"),
            "{id}: arguments carry markup: {delivered}"
        );
        assert!(
            delivered.contains("\": \""),
            "{id}: arguments are not in the OpenAI spacing the template uses: {delivered}"
        );
        assert!(
            !detect(&outcome.text).0,
            "{id}: the repaired block left markup in the text: {:?}",
            outcome.text
        );
        let history = format!("{}{}", outcome.text, delivered);
        for marker in [
            "<tool_call",
            "<function=",
            "<parameter=",
            "</function",
            "</tool_call",
        ] {
            assert!(
                !history.contains(marker),
                "{id}: {marker} survived into the replayed message: {history}"
            );
        }
    }
}
