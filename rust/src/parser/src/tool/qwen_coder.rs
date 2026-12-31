// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, delimited, eof, repeat, seq, terminated};
use winnow::error::{ContextError, ErrMode};
use winnow::prelude::*;
use winnow::token::{literal, take_until};
use xgrammar_structural_tag::Model;
use xgrammar_structural_tag::format::Format;

use tracing::warn;

use super::parameters::ToolSchemas;
use super::utils::{
    Attributed, AttributedExt as _, Marker, MarkerScanState, MarkerToken,
    parse_buffered_event_attributed, safe_text_len_mul, take_until_marker,
};
use super::{
    JsonStyle, Result, ToolCallDelta, ToolParser, ToolParserContext, ToolParserError,
    ToolParserOutput,
};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::{StructuralTagBuilder, Tool};

const TOOL_CALL_START: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const FUNCTION_START: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER_START: &str = "<parameter=";
/// A `<parameter>` opener with no name: noise before a real parameter.
const PARAMETER_OPEN: &str = "<parameter>";
const PARAMETER_END: &str = "</parameter>";

/// Model-specific configuration for the shared Qwen Coder grammar.
///
/// Models may vary the tool-call wrapper and parameter newline framing;
/// the inner `<function=...>` / `<parameter=...>` tags are byte-identical.
/// Seed-OSS, for example, wraps the same body in
/// `<seed:tool_call>` / `</seed:tool_call>`.
#[derive(Clone, Copy)]
pub(crate) struct QwenCoderConfig {
    /// Human-readable parser name used in error messages.
    pub(crate) parser_name: &'static str,
    /// Marker that opens a tool-call block.
    pub(crate) tool_call_start: &'static str,
    /// Template framing before the first call's start marker, consumed with it.
    pub(crate) first_tool_call_framing: &'static str,
    /// Template framing before each later call's start marker, consumed with it.
    pub(crate) next_tool_call_framing: &'static str,
    /// Marker that closes a tool-call block.
    pub(crate) tool_call_end: &'static str,
    /// Consume one template-inserted newline at each parameter value boundary.
    pub(crate) trim_parameter_newlines: bool,
    /// Builder of the model's tool-call grammar. Its declared marker tokens
    /// include both tool-call wrappers, so the grammar can force the wrapper
    /// tokens the parser matches.
    pub(crate) structural_tag_builder: Option<&'static (dyn StructuralTagBuilder + Sync)>,
}

const QWEN_CODER_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "Qwen Coder",
    tool_call_start: TOOL_CALL_START,
    first_tool_call_framing: "\n\n",
    next_tool_call_framing: "\n",
    tool_call_end: TOOL_CALL_END,
    trim_parameter_newlines: true,
    structural_tag_builder: Some(&Model::Qwen3Coder),
};

type QwenCoderInput<'i> = Attributed<'i, QwenCoderMarkers>;

/// Tool-call wrapper markers resolved against the tokenizer.
///
/// A wrapper the tokenizer has as a token is guarded on it; a tokenizer without
/// the token leaves that wrapper matched by spelling. The inner `<function=` /
/// `<parameter=` tags are plain text in the vocabulary and always match by
/// spelling.
#[derive(Debug)]
struct QwenCoderMarkers {
    start: Marker,
    /// `start` with the framing of the first call.
    first_start: Marker,
    /// `start` with the framing of each later call.
    next_start: Marker,
    end: Marker,
}

impl QwenCoderMarkers {
    /// Resolve the wrapper markers of `config` against `tokenizer`.
    fn new(config: &QwenCoderConfig, tokenizer: &dyn Tokenizer) -> Self {
        let marker = |framing: &str, spelling: &str| match tokenizer.token_to_id(spelling) {
            Some(id) => Marker::text(framing).then_token(&MarkerToken {
                text: spelling.to_string(),
                id,
            }),
            None => Marker::text(format!("{framing}{spelling}")),
        };
        Self {
            start: marker("", config.tool_call_start),
            first_start: marker(config.first_tool_call_framing, config.tool_call_start),
            next_start: marker(config.next_tool_call_framing, config.tool_call_start),
            end: marker("", config.tool_call_end),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QwenCoderMode {
    Text,
    ToolCall { end_marker_scan: MarkerScanState },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QwenCoderEvent {
    Text {
        len: usize,
    },
    ToolCallStart,
    ToolCall {
        name: String,
        raw_params: Vec<(String, String)>,
    },
}

/// Tool parser for Qwen Coder XML-style tool calls.
///
/// Example tool call content:
///
/// ```text
/// <tool_call>
/// <function=get_weather>
/// <parameter=location>杭州</parameter>
/// </function>
/// </tool_call>
/// ```
///
/// Arguments are emitted only after a full `tool_call` block is parsed.
///
/// Note: parallel calls are represented as repeated
/// `<tool_call>...</tool_call>` blocks, not as multiple calls inside one tag.
///
/// A tool-call wrapper counts only where its dedicated token produced it, so the
/// format spelled with ordinary tokens (the model quoting it) stays text.
pub struct Qwen3CoderToolParser {
    buffer: DecodedText,
    mode: QwenCoderMode,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    config: QwenCoderConfig,
    markers: QwenCoderMarkers,
    /// The tokenizer marks a tool-call wrapper special, so decoding must keep
    /// special tokens or the wrapper never reaches the parser.
    preserve_special_tokens: bool,
    /// The tokenizer has every marker the grammar builder declares as a token,
    /// so the grammar forces those tokens rather than any spelling of them.
    token_marker_grammar: bool,
}

impl Qwen3CoderToolParser {
    /// Create a Qwen Coder tool parser.
    fn new(tools: &[Tool], tokenizer: &dyn Tokenizer) -> Self {
        Self::with_config(tools, QWEN_CODER_CONFIG, tokenizer)
    }

    /// Create a parser for a model that reuses the Qwen Coder grammar with a
    /// different tool-call wrapper (e.g. Seed-OSS).
    pub(crate) fn with_config(
        tools: &[Tool],
        config: QwenCoderConfig,
        tokenizer: &dyn Tokenizer,
    ) -> Self {
        let token_marker_grammar = config
            .structural_tag_builder
            .and_then(|builder| builder.marker_tokens())
            .is_some_and(|markers| {
                markers.iter().all(|marker| tokenizer.token_to_id(marker).is_some())
            });
        Self {
            buffer: DecodedText::default(),
            mode: QwenCoderMode::Text,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            markers: QwenCoderMarkers::new(&config, tokenizer),
            preserve_special_tokens: [config.tool_call_start, config.tool_call_end]
                .into_iter()
                .filter_map(|marker| tokenizer.token_to_id(marker))
                .any(|id| tokenizer.is_special_id(id)),
            config,
            token_marker_grammar,
        }
    }

    /// Apply one parsed Qwen Coder event to parser state and output.
    fn apply_event(&mut self, event: QwenCoderEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            QwenCoderEvent::Text { len: consumed_len } => {
                output.push_text(&self.buffer.text[..consumed_len]);
            }
            QwenCoderEvent::ToolCallStart => {
                self.mode = QwenCoderMode::ToolCall {
                    end_marker_scan: MarkerScanState::default(),
                };
            }
            QwenCoderEvent::ToolCall { name, raw_params } => {
                self.mode = QwenCoderMode::Text;
                // A parsed call to a name the request never declared is
                // well-formed and still unexecutable by the client: the same
                // user-visible failure as text markup, one layer later.
                if !self.tool_parameters.declares(&name) {
                    warn!(
                        parser = self.config.parser_name,
                        tool = %name,
                        declared_tools = self.tool_parameters.len(),
                        "parsed a call to a tool the request did not declare"
                    );
                }
                let arguments = self.tool_parameters.convert_params_with_schema(&name, raw_params);
                // The template renders JSON values with Python separators.
                let arguments = JsonStyle::Spaced
                    .to_string(&arguments)
                    .map_err(|error| parsing_failed!("failed to serialize arguments: {}", error))?;

                output.push_call(ToolCallDelta {
                    tool_index: self.emitted_tool_count,
                    name: Some(name),
                    arguments,
                });
                self.emitted_tool_count += 1;
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> String {
        self.mode = QwenCoderMode::Text;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer).text
    }

    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer.as_ref())))
    }

    /// Emit the call of a tool block whose `</tool_call>` never arrived.
    ///
    /// Returns whether the block completed a function, which tells a truncated
    /// call from one cut mid-parameter.
    fn recover_truncated_tool_call(&mut self, output: &mut ToolParserOutput) -> Result<bool> {
        let config = self.config;
        let in_call = matches!(self.mode, QwenCoderMode::ToolCall { .. });
        let text = self.buffer.text.as_str();
        let body = if in_call {
            // The wrapper was consumed to enter the tool-call mode.
            text
        } else {
            let strip = |framing: &str| {
                text.strip_prefix(framing)
                    .and_then(|rest| rest.strip_prefix(config.tool_call_start))
            };
            strip(config.first_tool_call_framing)
                .or_else(|| strip(config.next_tool_call_framing))
                .or_else(|| text.strip_prefix(config.tool_call_start))
                .unwrap_or(text)
        };
        let Ok(event) = parse_tool_call_body(body, config, false) else {
            return Ok(false);
        };
        warn!(
            parser = config.parser_name,
            "recovered a tool call truncated before its closing tag"
        );
        self.apply_event(event, output)?;
        Ok(true)
    }
}

impl ToolParser for Qwen3CoderToolParser {
    fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        self.config
            .structural_tag_builder
            .map(|builder| builder as &dyn StructuralTagBuilder)
    }

    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        output_grammar::visible_format_from_builder(
            self.structural_tag_builder(),
            ctx,
            self.token_marker_grammar,
        )
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);
        let config = self.config;

        while let Some((event, consumed_len)) =
            parse_buffered_event_attributed(&self.buffer, &self.markers, |input| {
                parse_next_qwen_coder_event(
                    input,
                    &mut self.mode,
                    config,
                    self.emitted_tool_count > 0,
                )
            })?
        {
            self.apply_event(event, output)?;
            let _ = self.buffer.drain_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if !self.buffer.text.is_empty() {
            if matches!(self.mode, QwenCoderMode::ToolCall { .. })
                || self.buffer.text.starts_with(self.config.tool_call_start)
            {
                // The output stopped inside a tool call. A complete function
                // block only missing its `</tool_call>` is still a call; a
                // block cut mid-parameter reports the failure instead.
                if !self.recover_truncated_tool_call(&mut output)? {
                    return Err(ToolParserError::IncompleteToolCall {
                        parser: self.config.parser_name,
                    });
                }
                let _ = self.reset();
                return Ok(output);
            }
            output.push_text(&self.buffer.text);
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> String {
        Qwen3CoderToolParser::reset(self)
    }
}

/// Parse a Qwen Coder event for the current parser mode.
fn parse_next_qwen_coder_event(
    input: &mut QwenCoderInput<'_>,
    mode: &mut QwenCoderMode,
    config: QwenCoderConfig,
    after_tool_call: bool,
) -> ModalResult<QwenCoderEvent> {
    match mode {
        QwenCoderMode::Text => parse_text_event(input, after_tool_call),
        QwenCoderMode::ToolCall { end_marker_scan } => {
            tool_call_event(input, end_marker_scan, config)
        }
    }
}

/// Parse a text-mode Qwen Coder event.
fn parse_text_event(
    input: &mut QwenCoderInput<'_>,
    after_tool_call: bool,
) -> ModalResult<QwenCoderEvent> {
    let markers = input.markers();
    let framed_start = if after_tool_call {
        &markers.next_start
    } else {
        &markers.first_start
    };
    alt((
        alt((framed_start, &markers.start)).value(QwenCoderEvent::ToolCallStart),
        |input: &mut QwenCoderInput<'_>| {
            safe_text_len_mul(input, &[framed_start, &markers.start])
                .map(|len| QwenCoderEvent::Text { len })
        },
    ))
    .parse_next(input)
}

/// Parse a complete Qwen Coder tool call.
fn tool_call_event(
    input: &mut QwenCoderInput<'_>,
    end_marker_scan: &mut MarkerScanState,
    config: QwenCoderConfig,
) -> ModalResult<QwenCoderEvent> {
    let markers = input.markers();
    let (body,) = seq!(
        _: ws0,
        take_until_marker(&markers.end, end_marker_scan),
        _: &markers.end,
    )
    .parse_next(input)?;

    parse_tool_call_body(body, config, true)
}

/// Parse a Qwen Coder function block.
fn function_event(input: &mut &str, trim_parameter_newlines: bool) -> ModalResult<QwenCoderEvent> {
    let (name, raw_params) = seq!(
        _: literal(FUNCTION_START),
        take_until(1.., ">"),
        _: ">",
        _: ws0,
        repeat(0.., terminated(|input: &mut &str| parameter(input, trim_parameter_newlines), ws0)),
        _: literal(FUNCTION_END),
    )
    .parse_next(input)?;

    Ok(QwenCoderEvent::ToolCall {
        name: name.to_string(),
        raw_params,
    })
}

/// Parse a Qwen Coder parameter block.
fn parameter(input: &mut &str, trim_newlines: bool) -> ModalResult<(String, String)> {
    let body = input.strip_prefix(PARAMETER_START).ok_or_else(broken)?;
    let (name, body) = split_tag_name(body).ok_or_else(broken)?;
    let end = body.find(PARAMETER_END).ok_or_else(broken)?;
    *input = &body[end + PARAMETER_END.len()..];

    let value = if trim_newlines {
        trim_one_wrapping_newline(&body[..end])
    } else {
        &body[..end]
    };
    Ok((name.to_string(), value.to_string()))
}

/// Parse a Qwen Coder tool-call body.
///
/// The grammar comes first and unchanged, so a body that merely looks like
/// markup inside a value keeps its bytes; only a body the grammar rejects is
/// retried by [`repaired_tool_call_body`].
///
/// `block_closed` says the body came from a block that reached `</tool_call>`,
/// so nothing after it was cut: only then may a missing `</function>` be read as
/// a dropped closer rather than as a truncated stream.
fn parse_tool_call_body(
    body: &str,
    config: QwenCoderConfig,
    block_closed: bool,
) -> ModalResult<QwenCoderEvent> {
    let mut input = body;
    delimited(
        ws0,
        |input: &mut &str| function_event(input, config.trim_parameter_newlines),
        (ws0, eof),
    )
    .parse_next(&mut input)
    .or_else(|_| repaired_tool_call_body(body, config, block_closed))
}

/// Markup damage repaired while parsing one tool-call block: only the tags
/// around a name or a value are ever touched, never their bytes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Repairs {
    /// A `<parameter>` opener with no name, dropped as noise.
    nameless_parameter: usize,
    /// A `</parameter>` that closed nothing, consumed as noise.
    unmatched_parameter_end: usize,
    /// A `</function>` after the function already closed.
    unmatched_function_end: usize,
    /// Markup, then `<tool_call>` again, before the function that was opened.
    reopened_block: usize,
    /// A `</function>` the model dropped from a block that did close.
    unterminated_function: usize,
}

impl Repairs {
    /// Report what this block cost to repair, so the rate stays measurable.
    fn report(self, parser_name: &str) {
        if self == Self::default() {
            return;
        }
        warn!(
            parser = parser_name,
            nameless_parameter = self.nameless_parameter,
            unmatched_parameter_end = self.unmatched_parameter_end,
            unmatched_function_end = self.unmatched_function_end,
            reopened_block = self.reopened_block,
            unterminated_function = self.unterminated_function,
            "repaired a malformed tool-call block"
        );
    }
}

/// Parse a tool-call body the grammar rejected, dropping markup noise.
///
/// A nameless `<parameter>` and an unmatched `</parameter>` are dropped where a
/// parameter may start; a duplicate `</function>` is dropped after the function
/// closed. A value still ends at its own `</parameter>` alone: ending it at the
/// next opener would truncate an argument that legitimately spells
/// `<parameter=`, and the swallowed case keeps the call either way. A body with
/// no `<function=` at all still fails, so a block carrying no call stays text.
///
/// When the block closed, a function whose parameters all closed but whose
/// `</function>` is missing ends at the end of the body: no byte can have been
/// cut, so the call is the model's, not an invention. That case is explicitly
/// refused for a body cut at end of stream (see [`parse_tool_call_body`]).
fn repaired_tool_call_body(
    body: &str,
    config: QwenCoderConfig,
    block_closed: bool,
) -> ModalResult<QwenCoderEvent> {
    let mut rest = body;
    let mut repairs = Repairs::default();
    trim_ws(&mut rest);
    skip_reopened_block(&mut rest, &mut repairs);
    let (name, raw_params) = repaired_function(
        &mut rest,
        config.trim_parameter_newlines,
        block_closed,
        &mut repairs,
    )?;

    trim_ws(&mut rest);
    while !rest.is_empty() {
        if !drop_stray_tag(&mut rest, &mut repairs) {
            return malformed();
        }
        trim_ws(&mut rest);
    }

    repairs.report(config.parser_name);
    Ok(QwenCoderEvent::ToolCall { name, raw_params })
}

/// Parse one function block, dropping markup noise between parameters.
fn repaired_function(
    rest: &mut &str,
    trim_newlines: bool,
    block_closed: bool,
    repairs: &mut Repairs,
) -> ModalResult<(String, Vec<(String, String)>)> {
    let body = rest.strip_prefix(FUNCTION_START).ok_or_else(broken)?;
    let (name, body) = split_tag_name(body).ok_or_else(broken)?;
    *rest = body;

    let mut raw_params = Vec::new();
    loop {
        trim_ws(rest);
        if let Some(body) = rest.strip_prefix(FUNCTION_END) {
            *rest = body;
            return Ok((name.to_string(), raw_params));
        }
        if rest.starts_with(PARAMETER_START) {
            raw_params.push(parameter(rest, trim_newlines)?);
            continue;
        }
        if rest.is_empty() {
            // A value is complete only once its `</parameter>` was read, so
            // requiring one parameter keeps a bare `<function=name>` (a
            // truncated opener) from inventing an empty call.
            if block_closed && !raw_params.is_empty() {
                repairs.unterminated_function += 1;
                return Ok((name.to_string(), raw_params));
            }
            return malformed();
        }
        if !drop_stray_tag(rest, repairs) {
            return malformed();
        }
    }
}

/// Skip the markup a model wrote between the `<tool_call>` the parser already
/// consumed and the function it then opened again.
///
/// Captured on production: `<tool_call><tool_call>\n<function=bash>` and
/// `<tool_call>\n<126><tool_call>\n<function=bash>`. Only a prefix made of tags
/// and whitespace is skipped, and only when it re-opens a tool call, so prose
/// before a function block still fails the way it does without this pass.
fn skip_reopened_block(rest: &mut &str, repairs: &mut Repairs) {
    if rest.starts_with(FUNCTION_START) {
        return;
    }
    let Some(at) = rest.find(FUNCTION_START) else {
        return;
    };
    let (head, tail) = rest.split_at(at);
    if !head.contains(TOOL_CALL_START) || !is_markup_only(head) {
        return;
    }
    *rest = tail;
    repairs.reopened_block += 1;
}

/// Whether `text` is only XML-ish tags and whitespace, with no prose in it.
fn is_markup_only(text: &str) -> bool {
    let mut rest = text;
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return true;
        }
        let Some(body) = rest.strip_prefix('<') else {
            return false;
        };
        let Some(end) = body.find('>') else {
            return false;
        };
        if body[..end].contains('<') {
            return false;
        }
        rest = &body[end + 1..];
    }
}

/// Drop one bare `<parameter>` or one unmatched closing tag.
fn drop_stray_tag(rest: &mut &str, repairs: &mut Repairs) -> bool {
    if let Some(body) = rest.strip_prefix(PARAMETER_OPEN) {
        *rest = body;
        repairs.nameless_parameter += 1;
        return true;
    }
    if let Some(body) = rest.strip_prefix(PARAMETER_END) {
        *rest = body;
        repairs.unmatched_parameter_end += 1;
        return true;
    }
    if let Some(body) = rest.strip_prefix(FUNCTION_END) {
        *rest = body;
        repairs.unmatched_function_end += 1;
        return true;
    }
    false
}

/// Split a tag body into its name and what follows the closing `>`.
fn split_tag_name(body: &str) -> Option<(&str, &str)> {
    let end = body.find('>')?;
    let name = &body[..end];
    if name.is_empty() {
        return None;
    }
    Some((name, &body[end + 1..]))
}

fn trim_ws(rest: &mut &str) {
    *rest = rest.trim_start();
}

/// The error a repaired body reports when its markup cannot be read.
fn broken() -> ErrMode<ContextError> {
    ErrMode::Backtrack(ContextError::new())
}

fn malformed<T>() -> ModalResult<T> {
    Err(broken())
}

/// Trim a single leading and trailing newline from a parameter value.
fn trim_one_wrapping_newline(value: &str) -> &str {
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};

    use super::{Qwen3CoderToolParser, TOOL_CALL_END, TOOL_CALL_START, Tool, ToolParser};
    use crate::tool::test_utils::{
        collect_attributed_stream, decode_ids, split_by_chars, test_tools,
    };
    use crate::tool::tests::assert_tool_framing_preserves_body_whitespace_with;
    use crate::tool::{Result, ToolParserContext, ToolParserOutput};

    #[test]
    fn preserves_special_tokens_only_for_special_wrappers() {
        let create = |tokenizer: TestTokenizer| {
            Qwen3CoderToolParser::create(ToolParserContext {
                tools: &test_tools(),
                tokenizer: std::sync::Arc::new(tokenizer),
            })
            .unwrap()
        };
        let special = TestTokenizer::new()
            .with_special_token(TOOL_CALL_START, 300)
            .with_special_token(TOOL_CALL_END, 301);
        assert!(create(special).preserve_special_tokens());
        assert!(!create(tokenizer()).preserve_special_tokens());
        assert!(!create(TestTokenizer::new()).preserve_special_tokens());
    }

    /// The Qwen3 tokenizers have the tool-call wrappers as added tokens.
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_regular_token(TOOL_CALL_START, 256)
            .with_regular_token(TOOL_CALL_END, 257)
    }

    /// Encode with the added tokens, so tool-call wrappers are structural.
    fn dedicated(text: &str) -> Vec<u32> {
        tokenizer().encode(text, false).unwrap()
    }

    /// Encode as ordinary bytes only, so wrapper spellings are text.
    fn ordinary(text: &str) -> Vec<u32> {
        tokenizer().encode_ordinary(text).unwrap()
    }

    /// Run token IDs through the real incremental decoder.
    fn decode(ids: &[u32]) -> vllm_tokenizer::DecodedText {
        decode_ids(&tokenizer(), ids)
    }

    /// Stream the structural encoding of the concatenated `chunks`, split at
    /// the chunk boundaries, and coalesce the tool-call deltas.
    fn collect_stream<T: ToolParser + ?Sized>(parser: &mut T, chunks: &[&str]) -> ToolParserOutput {
        collect_attributed_stream(parser, &tokenizer(), chunks)
    }

    /// Stream `ids` decoded at once and coalesce the tool-call deltas.
    fn collect_ids(ids: &[u32]) -> ToolParserOutput {
        let mut parser = parser();
        let mut output = ToolParserOutput::default();
        parser.parse_into(decode(ids), &mut output).unwrap();
        output.append(parser.finish().unwrap());
        output.coalesce()
    }

    fn parser() -> Qwen3CoderToolParser {
        Qwen3CoderToolParser::new(&test_tools(), &tokenizer())
    }

    /// `ToolParserTestExt` over structurally encoded input.
    #[easy_ext::ext(QwenCoderParserTestExt)]
    impl<T: ToolParser + ?Sized> T {
        /// Feed one structurally encoded text delta.
        fn parse_chunk(&mut self, chunk: &str) -> Result<ToolParserOutput> {
            let mut output = ToolParserOutput::default();
            self.parse_into(decode(&dedicated(chunk)), &mut output)?;
            Ok(output)
        }

        /// Parse complete structurally encoded output.
        fn parse_complete(&mut self, text: &str) -> Result<ToolParserOutput> {
            let mut output = self.parse_chunk(text)?;
            output.append(self.finish()?);
            Ok(output.coalesce())
        }
    }

    fn build_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| format!("<parameter={name}>{value}</parameter>"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>\n<function={function_name}>\n{params}\n</function>\n</tool_call>")
    }

    #[test]
    fn qwen_coder_exposes_structural_tag_builder() {
        let parser = parser();

        assert!(parser.structural_tag_builder().is_some());
    }

    #[test]
    fn family_grammars_force_the_tool_call_tokens_the_tokenizer_has() {
        use std::sync::Arc;

        use xgrammar_structural_tag::ToolChoice;

        use crate::output_grammar::{OutputGrammarContext, ToolStrictLevel};
        use crate::tool::{MiMoToolParser, Step5ToolParser};

        let tools = test_tools();
        let ctx = OutputGrammarContext {
            tools: &tools[..1],
            tool_choice: &ToolChoice::required(),
            tool_strict_level: ToolStrictLevel::Auto,
            parallel_tool_calls: false,
            answer: None,
        };
        let with_think = tokenizer()
            .with_regular_token("<think>", 258)
            .with_regular_token("</think>", 259);

        type Create = fn(ToolParserContext<'_>) -> Result<Box<dyn ToolParser>>;
        let creators: [(&str, Create); 3] = [
            ("qwen3_coder", Qwen3CoderToolParser::create),
            ("mimo", MiMoToolParser::create),
            ("step5", Step5ToolParser::create),
        ];
        for (name, create) in creators {
            let grammar = |tokenizer: TestTokenizer| {
                let parser = create(ToolParserContext {
                    tools: &tools,
                    tokenizer: Arc::new(tokenizer),
                })
                .unwrap();
                serde_json::to_value(parser.build_call_format(&ctx).unwrap().unwrap()).unwrap()
            };
            let tag = &grammar(with_think.clone())["tags"][0];
            assert_eq!(
                tag["begin"],
                json!({"type": "token", "token": "<tool_call>"}),
                "{name}"
            );
            assert_eq!(
                tag["end"],
                json!({"type": "token", "token": "</tool_call>"}),
                "{name}"
            );
            // A token format naming a missing token does not compile, so a
            // tokenizer without `<think>` / `</think>` keeps the string grammar.
            let strings = grammar(tokenizer()).to_string();
            assert!(!strings.contains(r#""type":"token""#), "{name}");
        }
    }

    #[test]
    fn qwen_coder_parse_complete_without_tool_call_keeps_text() {
        let mut parser = parser();
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_parse_complete_extracts_single_tool_call() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "get_weather",
                &[("location", "SF"), ("date", "2026-04-29")],
            ))
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "location": "SF",
                "date": "2026-04-29"
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_prefix_text() {
        let mut parser = parser();
        let output = format!(
            "Thinking... {}",
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let output = parser.parse_complete(&output).unwrap();

        assert_eq!(output.normal_text(), "Thinking... ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_parse_complete_converts_schema_types() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "convert",
                &[
                    ("whole", "5.0"),
                    ("flag", "true"),
                    ("payload", r#"{"nested":true}"#),
                    ("items", "[1,2]"),
                    ("empty", "42"),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "whole": 5.0,
                "flag": true,
                "payload": { "nested": true },
                "items": [1, 2],
                "empty": "42",
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_extracts_empty_arguments() {
        let mut parser = parser();
        let output = parser.parse_complete(&build_tool_call("get_weather", &[])).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({})
        );
    }

    #[test]
    fn qwen_coder_parse_complete_handles_upstream_multiline_typed_params() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n\
                 <function=calculate_area>\n\
                 <parameter=shape>\n\
                 rectangle\n\
                 </parameter>\n\
                 <parameter=dimensions>\n\
                 {\"width\": 10,\n\
                  \"height\": 20}\n\
                 </parameter>\n\
                 <parameter=precision>\n\
                 2\n\
                 </parameter>\n\
                 </function>\n\
                 </tool_call>",
            )
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("calculate_area"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "shape": "rectangle",
                "dimensions": { "width": 10, "height": 20 },
                "precision": 2,
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_handles_nested_json_parameter() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "convert",
                &[(
                    "payload",
                    r#"{"nested":{"value":[1,2,3],"child":{"enabled":true}}}"#,
                )],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "payload": {
                    "nested": {
                        "value": [1, 2, 3],
                        "child": { "enabled": true },
                    },
                },
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_xml_like_parameter_values() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "process",
                &[
                    (
                        "html_content",
                        r#"<div class="test"><span>Hello</span></div>"#,
                    ),
                    ("xml_snippet", r#"<root><child attr="value"/></root>"#),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "html_content": r#"<div class="test"><span>Hello</span></div>"#,
                "xml_snippet": r#"<root><child attr="value"/></root>"#,
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_raw_closing_tag_text_in_parameter_value() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "get_weather",
                &[
                    (
                        "location",
                        "杭州 &lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;",
                    ),
                    ("date", "2026-05-08"),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "location": "杭州 &lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;",
                "date": "2026-05-08",
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_does_not_double_encode_anyof_object() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "update_record",
                &[("data", r#"{"key":"value","count":42}"#)],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "data": { "key": "value", "count": 42 },
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_resolves_schema_references() {
        let tools = [Tool {
            name: "plan_trip".to_string(),
            description: None,
            parameters: json!({
                "$defs": {
                    "Place": { "type": "object", "properties": { "city": { "type": "string" } } },
                    "Days": { "type": "integer" }
                },
                "type": "object",
                "properties": {
                    "place": { "$ref": "#/$defs/Place" },
                    "days": { "$ref": "#/$defs/Days" }
                }
            }),
            strict: None,
            defer_loading: None,
        }];
        let mut parser = Qwen3CoderToolParser::new(&tools, &tokenizer());
        let output = parser
            .parse_complete(&build_tool_call(
                "plan_trip",
                &[("place", "\n{\"city\": \"Paris\"}\n"), ("days", "\n3\n")],
            ))
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "place": { "city": "Paris" }, "days": 3 })
        );
    }

    #[test]
    fn qwen_coder_streaming_extracts_single_tool_call() {
        let mut parser = parser();
        let output = collect_stream(
            &mut parser,
            &[
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=location>SF</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        );

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_prefix_text() {
        let mut parser = parser();
        let output = collect_stream(
            &mut parser,
            &[
                "Thinking... ",
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=location>SF</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        );

        assert_eq!(output.normal_text(), "Thinking... ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = parser();
        let output = collect_stream(&mut parser, &["Hello, ", "world!"]);

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_streaming_extracts_multiple_tool_calls_in_order() {
        let text = format!(
            "{}\n{}",
            build_tool_call("get_weather", &[("location", "SF")]),
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let mut parser = parser();
        let output = collect_stream(&mut parser, &[&text]);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[1].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[1].tool_index, 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "location": "NYC" })
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_text_between_tool_calls() {
        let text = format!(
            "I'll check two cities.{}Between calls.{}Done.",
            build_tool_call("get_weather", &[("city", "Dallas"), ("state", "TX")]),
            build_tool_call("get_weather", &[("city", "Orlando"), ("state", "FL")])
        );
        let chunks = split_by_chars(&text, 5);
        let mut parser = parser();
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(
            output.normal_text(),
            "I'll check two cities.Between calls.Done."
        );
        assert_eq!(output.calls().len(), 2);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Dallas", "state": "TX" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "city": "Orlando", "state": "FL" })
        );
    }

    #[test]
    fn qwen_coder_streaming_handles_start_token_split_across_chunks() {
        let text = build_tool_call("get_weather", &[("location", "SF")]);
        let chunks = split_by_chars(&text, 3);
        let mut parser = parser();
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_handles_end_token_split_across_chunks() {
        let mut parser = parser();
        let [head, tail] = decode_chunks(
            &tokenizer(),
            &[
                "<tool_call>\n\
                 <function=get_weather>\n\
                 <parameter=location>SF</parameter>\n\
                 </function>\n\
                 </tool",
                "_call>",
            ],
        )
        .try_into()
        .unwrap();
        let mut output = ToolParserOutput::default();
        parser.parse_into(head, &mut output).unwrap();

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());

        parser.parse_into(tail, &mut output).unwrap();
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_buffers_long_body_until_end_marker() {
        let long_location = format!("SF-{}", "x".repeat(8192));
        let text = build_tool_call("get_weather", &[("location", &long_location)]);
        let split_at = text.len() - "_call>".len();
        let (body_with_partial_end, end_suffix) = text.split_at(split_at);
        let mut chunks = split_by_chars(body_with_partial_end, 31);
        chunks.push(end_suffix);
        let mut chunks = decode_chunks(&tokenizer(), &chunks);
        let end_suffix_chunk = chunks.pop().unwrap();
        let mut parser = parser();
        let mut output = ToolParserOutput::default();

        assert_eq!(end_suffix, "_call>");

        for chunk in chunks {
            let mut chunk_output = ToolParserOutput::default();
            parser.parse_into(chunk, &mut chunk_output).unwrap();
            assert!(chunk_output.normal_text().is_empty());
            assert!(chunk_output.calls().is_empty());
            output.append(chunk_output);
        }

        parser.parse_into(end_suffix_chunk, &mut output).unwrap();
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": long_location })
        );
    }

    #[test]
    fn qwen_coder_streaming_does_not_emit_incomplete_tool_call() {
        let mut parser = parser();
        let output = parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_finish_fails_incomplete_tool_call() {
        let mut parser = parser();
        parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(parser.finish().is_err());
    }

    #[test]
    fn qwen_coder_malformed_tool_call_fails_fast() {
        let mut parser = parser();
        let error = parser.parse_chunk("<tool_call>\n<bad>\n</tool_call>").unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n<bad>\n</tool_call>": "#]]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn qwen_coder_missing_parameter_end_fails_fast_after_function_end() {
        let mut parser = parser();
        let error = parser
            .parse_chunk(
                "<tool_call>\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>",
            )
            .unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>": "#]].assert_eq(&error.to_report_string());
    }

    #[test]
    fn qwen_coder_parse_function_body_trims_one_wrapping_newline() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n<function=get_weather>\n<parameter=location>\nHangzhou\n</parameter>\n</function>\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "Hangzhou" })
        );
    }

    #[test]
    fn qwen_coder_ordinary_tool_call_spelling_stays_content() {
        let call = build_tool_call("get_weather", &[("location", "SF")]);
        let ids = [dedicated("Write\n\n"), ordinary(&call), dedicated(" here.")].concat();

        let output = collect_ids(&ids);

        assert_eq!(output.normal_text(), format!("Write\n\n{call} here."));
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_ordinary_start_in_prose_stays_content() {
        let text = "Wrap calls in a <tool_call> tag. Done.";

        let output = collect_ids(&ordinary(text));

        assert_eq!(output.normal_text(), text);
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_dedicated_call_after_ordinary_spelling_is_parsed() {
        let quoted = build_tool_call("get_weather", &[("location", "SF")]);
        let call = build_tool_call("get_weather", &[("location", "NYC")]);
        let ids = [ordinary(&quoted), dedicated(&format!(" then{call}"))].concat();

        let output = collect_ids(&ids);

        assert_eq!(output.normal_text(), format!("{quoted} then"));
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "NYC" })
        );
    }

    #[test]
    fn qwen_coder_ordinary_end_spelling_inside_parameter_stays_value() {
        let ids = [
            dedicated("<tool_call>\n<function=get_weather>\n<parameter=location>"),
            ordinary("a</tool_call>b"),
            dedicated("</parameter>\n</function>\n</tool_call>"),
        ]
        .concat();

        let output = collect_ids(&ids);

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "a</tool_call>b" })
        );
    }

    #[test]
    fn qwen_coder_ordinary_partial_start_streams_without_waiting() {
        let mut parser = parser();
        let mut output = ToolParserOutput::default();

        parser.parse_into(decode(&ordinary("Hi <tool_c")), &mut output).unwrap();

        assert_eq!(output.normal_text(), "Hi <tool_c");
    }

    #[test]
    fn qwen_coder_without_wrapper_tokens_matches_by_spelling() {
        let tokenizer = TestTokenizer::new();
        let mut parser = Qwen3CoderToolParser::new(&test_tools(), &tokenizer);
        let text = format!(
            "Hi{}",
            build_tool_call("get_weather", &[("location", "SF")])
        );
        let chunks = decode_chunks(&tokenizer, &split_by_chars(&text, 3));

        let mut output = ToolParserOutput::default();
        for chunk in chunks {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert_eq!(output.normal_text(), "Hi");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn tool_framing_preserves_body_whitespace_across_chunk_boundaries() {
        assert_tool_framing_preserves_body_whitespace_with(
            Qwen3CoderToolParser::create,
            tokenizer(),
            "\n\n",
            "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
        );
    }

    /// The single call a repaired block yields.
    fn repaired_call(block: &str) -> (String, Value) {
        let mut parser = parser();
        let output = parser.parse_complete(block).unwrap();

        assert_eq!(output.calls().len(), 1, "repaired block yields one call");
        let name = output.calls()[0].name.clone().unwrap_or_default();
        let arguments = serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap();
        (name, arguments)
    }

    /// Arguments of a repaired call to `get_weather`, which the other tests use.
    fn repaired_arguments(block: &str) -> Value {
        let (name, arguments) = repaired_call(block);
        assert_eq!(name, "get_weather");
        arguments
    }

    #[test]
    fn qwen_coder_repairs_a_nameless_parameter_tag() {
        // Observed from qwen4: a `<parameter>` with no name ahead of the real one.
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter>\n\
             <parameter=location>\n\
             Paris\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "Paris" }));
    }

    #[test]
    fn qwen_coder_repairs_a_duplicated_parameter_end() {
        // Observed on DeepSWE: `… | head </parameter> </parameter> </function>`.
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>\n\
             SF | head\n\
             </parameter>\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "SF | head" }));
    }

    #[test]
    fn qwen_coder_repairs_a_duplicated_function_end() {
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>SF</parameter>\n\
             </function>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "SF" }));
    }

    #[test]
    fn qwen_coder_keeps_swallowing_a_missing_parameter_end() {
        // The grammar accepts this body, so the missing `</parameter>` stays
        // swallowed into the value: a value may legitimately spell
        // `<parameter=`, and ending it at the next opener instead would
        // truncate an argument. The call is not lost either way.
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>\n\
             SF\n\
             <parameter=date>2026-05-08</parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(
            arguments,
            json!({ "location": "SF\n<parameter=date>2026-05-08" })
        );
    }

    #[test]
    fn qwen_coder_keeps_a_value_that_spells_a_parameter_tag() {
        // The grammar accepts this body, so the repair pass must never see it:
        // ending a value at the next `<parameter=` would truncate it.
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>\n\
             grep <parameter=x> src\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "grep <parameter=x> src" }));
    }

    /// Bytes captured on production `justai10`: the opener had been consumed by
    /// the failed parse, so this is the buffer `reset()` returned, and it is
    /// replayed behind the `<tool_call>` the parser had already eaten.
    #[test]
    fn qwen_coder_repairs_a_block_captured_in_production() {
        let (name, arguments) = repaired_call(
            "<tool_call>\n\
             <function=bash>\n\
             <parameter=command>\n\
             grep -ri \"IntersectionObserver\" --name --exclude-dir .git -maxdepth 3 packages | head\n\
             </parameter>\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(name, "bash");
        assert_eq!(
            arguments,
            json!({
                "command": "grep -ri \"IntersectionObserver\" --name --exclude-dir .git -maxdepth 3 packages | head"
            })
        );
    }

    /// The same capture with two extra closers, from another production task.
    #[test]
    fn qwen_coder_repairs_a_block_captured_with_four_closers() {
        let (name, arguments) = repaired_call(
            "<tool_call>\n\
             <function=bash>\n\
             <parameter=command>\n\
             ls\n\
             </parameter>\n\
             </parameter>\n\
             </parameter>\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(name, "bash");
        assert_eq!(arguments, json!({ "command": "ls" }));
    }

    /// A captured block that names no function cannot be repaired to a call.
    #[test]
    fn qwen_coder_fails_a_block_that_names_no_function() {
        let mut parser = parser();
        let error = parser
            .parse_chunk(
                "<tool_call>\n\
                 function>\n\
                 </bash>\n\
                 <parameter command>\n\
                 ls\n\
                 </function>\n\
                 </tool_call>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed"));
    }

    #[test]
    fn qwen_coder_streaming_resumes_after_a_repaired_block() {
        let text = format!(
            "{}\n{}",
            "<tool_call>\n<function=get_weather>\n<parameter>\n\
             <parameter=location>SF</parameter>\n</function>\n</tool_call>",
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let mut parser = parser();
        let output = collect_stream(&mut parser, &[&text]);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[1].tool_index, 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "location": "NYC" })
        );
    }

    #[test]
    fn qwen_coder_finish_recovers_a_call_missing_its_tool_call_end() {
        // `max_tokens` cut the wrapper, not the call: the function block closed.
        let mut parser = parser();
        parser
            .parse_chunk(
                "<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>\n</function>",
            )
            .unwrap();
        let output = parser.finish().unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    /// Bytes captured on production (qwen4, release `justai11`): the model
    /// wrote the opener twice, and the block itself is a valid `bash` call.
    #[test]
    fn qwen_coder_repairs_a_block_that_reopens_the_tool_call() {
        let captured = "The worker put its report in /tmp scratch. \\\
                        Let me find the real file the worker produced \u{2014}\\n\
             <tool_call>\n\
             <function=bash>\n\
             <parameter=command>fd research/ research/sc2-display 2>/dev/null | head; \\\
             ls research/ 2>/dev/null | grep -i sc2\n\
             </parameter>\n\
             </function>\n\
             </tool_call>";
        // The parser consumes the first opener, so the second one opens the body.
        let raw = captured.replacen("<tool_call>", "<tool_call><tool_call>", 1);
        let chunks = split_by_chars(&raw, 1);
        let mut parser = parser();
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(
            output.calls().len(),
            1,
            "the reopened block yields its call"
        );
        assert_eq!(output.calls()[0].name.as_deref(), Some("bash"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "command": "fd research/ research/sc2-display 2>/dev/null | head; \\\
                 ls research/ 2>/dev/null | grep -i sc2"
            })
        );
    }

    /// The same production shape with junk between the two openers, which is
    /// what the model wrote on another task: a stray `<126>` tag first.
    #[test]
    fn qwen_coder_repairs_a_reopened_block_behind_junk_tags() {
        // The first opener is the one the parser consumed; the junk and the
        // second opener are what the body had to skip.
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <126><tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>SF</parameter>\n\
             </function>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "SF" }));
    }

    /// Prose before the function is not markup, so the block still fails: the
    /// repair may only skip tags, never words it would have to drop.
    #[test]
    fn qwen_coder_keeps_failing_a_body_with_prose_before_the_function() {
        let mut parser = parser();
        let error = parser
            .parse_chunk(
                "<tool_call>\n\
                 I will check the weather now.\n\
                 <tool_call>\n\
                 <function=get_weather>\n\
                 <parameter=location>SF</parameter>\n\
                 </function>\n\
                 </tool_call>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed"));
    }

    #[test]
    fn qwen_coder_repairs_a_function_end_the_model_dropped() {
        // Captured shape: the block reached `</tool_call>`, but `</function>`
        // was never written. Every value closed, so nothing can have been cut.
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>SF</parameter>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "SF" }));
    }

    #[test]
    fn qwen_coder_repairs_a_dropped_function_end_after_several_parameters() {
        let arguments = repaired_arguments(
            "<tool_call>\n\
             <function=get_weather>\n\
             <parameter=location>SF</parameter>\n\
             <parameter=date>2026-05-08</parameter>\n\
             </tool_call>",
        );

        assert_eq!(arguments, json!({ "location": "SF", "date": "2026-05-08" }));
    }

    #[test]
    fn qwen_coder_keeps_failing_a_block_cut_before_the_function_end() {
        // The same dropped `</function>`, but the block never closed: the
        // stream was cut, so the call is dropped rather than executed with
        // whatever arguments happened to arrive.
        let mut parser = parser();
        parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(parser.finish().is_err());
    }

    #[test]
    fn qwen_coder_keeps_failing_a_function_with_no_parameter_at_all() {
        // `<function=name></tool_call>`: with no parameter there is no closing
        // tag to prove the body was written rather than cut, so it stays a
        // failure instead of becoming an empty call.
        let mut parser = parser();
        let error = parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n</tool_call>")
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed"));
    }
}
