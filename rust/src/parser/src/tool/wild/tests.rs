// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! What the detector must stay silent on, and what it must never miss.
//!
//! The silence side is the load-bearing one: a detector that fires on ordinary
//! prose is noise nobody reads, and the first false alarm teaches the operator
//! to ignore the line.

use super::{WildCall, WildCallScan};

/// The report of one whole text, or `None` when nothing was found.
fn scan(text: &str) -> Option<WildCall> {
    let mut scan = WildCallScan::new();
    scan.push_str(text);
    scan.report()
}

/// The report of one text delivered one character at a time, as a stream does.
fn scan_by_char(text: &str) -> Option<WildCall> {
    let mut scan = WildCallScan::new();
    for ch in text.chars() {
        scan.push_str(ch.encode_utf8(&mut [0u8; 4]));
    }
    scan.report()
}

/// The markers found with their counts, in the order they were first seen.
fn markers(call: &WildCall) -> Vec<String> {
    call.markers_summary().split(',').map(str::to_string).collect()
}

#[test]
fn stays_silent_on_ordinary_prose_and_answers() {
    for text in [
        "The answer is 4.",
        "Let me look at that file: the parameter is 3 bytes long.",
        "I used Glob and Grep to find the definition, then read it.",
        "la fonction recupere la valeur, et le resultat est 12",
        "No tool call here: the parameter list is empty.",
        "a < b and b > c, so the interval is (a, c]",
        "",
    ] {
        assert!(scan(text).is_none(), "false positive on {text:?}");
        assert!(scan_by_char(text).is_none(), "false positive on {text:?}");
    }
}

#[test]
fn stays_silent_on_markup_inside_a_fenced_code_block() {
    let text = "A Qwen tool call looks like this:\n\
                \n\
                ```xml\n\
                <tool_call>\n\
                <function=get_weather>\n\
                <parameter=location>SF</parameter>\n\
                </function>\n\
                </tool_call>\n\
                ```\n\
                \n\
                and the model writes it only when it calls.\n";

    assert_eq!(scan(text), None);
    assert_eq!(scan_by_char(text), None);

    // The occurrences are still counted apart, so a report can say how much
    // fenced markup a session produced without raising.
    let mut scan = WildCallScan::new();
    scan.push_str(text);
    assert!(!scan.found());
}

#[test]
fn stays_silent_on_a_tilde_fenced_block() {
    assert!(scan("~~~\n<function=bash>\n</function>\n~~~\n").is_none());
    assert!(scan_by_char("~~~\n<function=bash>\n</function>\n~~~\n").is_none());
}

#[test]
fn stays_silent_on_an_inline_mention_of_one_marker() {
    for text in [
        "The template inserts `<tool_call>` before the body.",
        "The model writes <function=name> and nothing else.",
        "A call ends with </parameter>.",
    ] {
        assert!(
            scan(text).is_none(),
            "inline mention raised a report: {text:?}"
        );
        assert!(
            scan_by_char(text).is_none(),
            "inline mention raised a report: {text:?}"
        );
    }
}

#[test]
fn reports_a_block_with_only_an_opener_and_a_closer() {
    let call = scan("<tool_call>\n</tool_call>").unwrap();
    assert_eq!(markers(&call), ["<tool_call:1", "</tool_call:1"]);
}

#[test]
fn reports_a_bare_function_block_with_no_opener() {
    let call = scan("<function=todo>\n<parameter=x>1</parameter>\n</function>").unwrap();

    assert_eq!(
        markers(&call),
        [
            "<function=:1",
            "<parameter=:1",
            "</parameter>:1",
            "</function:1"
        ]
    );
    assert_eq!(call.total(), 4);
}

#[test]
fn reports_the_reopened_block_of_the_production_capture() {
    let text = "Let me find the real file the worker produced —\n\
                <tool_call>\n\
                <tool_call>\n\
                <function=bash>\n\
                <parameter=command>fd research/</parameter>\n\
                </function>\n\
                </tool_call>";

    let call = scan(text).unwrap();
    assert!(call.own.iter().any(|(marker, count)| *marker == "<tool_call" && *count == 2));
    assert!(call.excerpt.contains("<function=bash>"), "{}", call.excerpt);
}

#[test]
fn reports_a_nested_xml_argument() {
    let text = "<function=todo>\n\
                <parameter=replace>\n\
                <goal>Plan the display control</goal>\n\
                <items><item><text>a</text><status>done</status></item></items>\n\
                </parameter>\n\
                </function>";

    let call = scan(text).unwrap();
    assert_eq!(call.total(), 4);
    assert!(!call.is_foreign());
    assert!(
        call.excerpt.contains("<parameter=replace>"),
        "{}",
        call.excerpt
    );
}

#[test]
fn reports_another_dialect_as_foreign() {
    let text = "<function_calls>\n\
                <invoke name=\"bash\">\n\
                <parameter name=\"command\">x</parameter>\n\
                </invoke>\n\
                </function_calls>";

    let call = scan(text).unwrap();
    assert!(call.is_foreign());
    // The one marker both dialects spell the same way.
    assert_eq!(call.own, vec![("</parameter>", 1)]);
    assert_eq!(
        call.foreign,
        vec![
            ("<function_calls", 1),
            ("<invoke ", 1),
            ("</invoke>", 1),
            ("</function_calls", 1)
        ]
    );
}

#[test]
fn finds_markers_split_across_deltas() {
    let mut scan = WildCallScan::new();
    scan.push_str("The model wrote <fun");
    assert!(!scan.found(), "a truncated prefix is not a marker");
    scan.push_str("ction=bash> and </funct");
    scan.push_str("ion> and then stopped.");
    let call = scan.report().unwrap();

    assert_eq!(markers(&call), ["<function=:1", "</function:1"]);
    // The lead-in written in an earlier delta is kept for the excerpt.
    assert!(
        call.excerpt.starts_with("The model wrote <function=bash>"),
        "{}",
        call.excerpt
    );
}

#[test]
fn finds_markers_that_end_the_stream() {
    assert!(scan("text then <function=bash></function>").is_some());
    assert!(scan_by_char("text then <function=bash></function>").is_some());
}

#[test]
fn a_truncated_prefix_at_end_of_stream_is_not_a_marker() {
    // The stream ended inside a tag, which `max_tokens` also does to prose.
    assert!(scan("text then <tool_").is_none());
    assert!(scan("text then </parame").is_none());
}

#[test]
fn excerpt_is_bounded_and_escapes_control_characters() {
    let mut text = String::from("head\n");
    for _ in 0..200 {
        text.push_str("filler line\n");
    }
    text.push_str("<function=bash>\n<parameter=command>echo hi</parameter>");

    for call in [scan(&text).unwrap(), scan_by_char(&text).unwrap()] {
        assert!(
            call.excerpt.len() <= 240,
            "excerpt too long: {}",
            call.excerpt.len()
        );
        assert!(!call.excerpt.contains('\n'));
        assert!(call.excerpt.contains("\\n"), "{}", call.excerpt);
        assert_eq!(call.text_len, text.len());
    }
}

#[test]
fn counts_each_marker_separately_and_in_order() {
    let call =
        scan("<tool_call><function=a><parameter=x>1</parameter></function></tool_call>").unwrap();

    assert_eq!(
        markers(&call),
        [
            "<tool_call:1",
            "<function=:1",
            "<parameter=:1",
            "</parameter>:1",
            "</function:1",
            "</tool_call:1"
        ]
    );
}

#[test]
fn a_fenced_block_does_not_hide_a_call_outside_it() {
    let text = "```\n<function=example>\n```\nthen\n<function=bash>\n</function>";

    for call in [scan(text).unwrap(), scan_by_char(text).unwrap()] {
        assert_eq!(call.fenced, 1);
        assert_eq!(markers(&call), ["<function=:1", "</function:1"]);
    }
}

#[test]
fn a_marker_inside_a_fence_alone_raises_nothing() {
    assert!(scan("```\n<function=example>\n</function>\n```").is_none());
    assert!(scan_by_char("```\n<function=example>\n</function>\n```").is_none());
}

#[test]
fn the_foreign_closer_is_not_mistaken_for_an_own_one() {
    // `</function_calls>` also begins with `</function`; the longest marker
    // wins, so the dialect stays identified as foreign.
    let call = scan("</function_calls></invoke>").unwrap();
    assert_eq!(markers(&call), ["</function_calls:1", "</invoke>:1"]);
    assert!(!call.own.contains(&("</function", 1)));
}

#[test]
fn the_foreign_closer_split_across_deltas_is_not_read_as_an_own_one() {
    // While the buffer ends inside `</function_calls`, the `</function` it
    // starts with must wait: reading it early turns the rest of the closer into
    // prose and loses the dialect.
    let text = "</function_calls><invoke name=\"x\"></function_calls>";
    for call in [scan(text).unwrap(), scan_by_char(text).unwrap()] {
        assert!(
            call.own.is_empty(),
            "a foreign closer was counted as own: {:?}",
            call.own
        );
        assert_eq!(markers(&call), ["</function_calls:2", "<invoke :1"]);
    }
}
