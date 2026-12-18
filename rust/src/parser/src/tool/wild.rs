// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Detection of a tool call left in plain text.
//!
//! A parser that cannot read a model's markup re-emits it as visible text, and
//! the client then receives a call it will never execute: a "wild" tool call.
//! Parsing is not what this module does — it only counts and reports, so the
//! rate stays measurable and a new dialect appears in the log instead of only
//! in a user's transcript.
//!
//! Two tiers are counted apart, because their remedies differ: markers of the
//! dialects this fork parses (`<tool_call>`, `<function=`, …) mean one of them
//! lost a block, while markers of another dialect (`<function_calls>`,
//! `<invoke name=`, …) mean the model changed format and no parser here can
//! read it.
//!
//! Markup inside a fenced code block is counted apart and never raises a
//! report: a model explaining the format, or quoting a call, writes exactly the
//! same bytes and calls nothing.

/// Markers written by the dialects this fork parses.
///
/// Prefixes rather than whole tags, so `<tool_call >` and a `</parameter`
/// truncated by `max_tokens` are caught as well.
const OWN_MARKERS: &[&str] = &[
    "<tool_call",
    "</tool_call",
    "<function=",
    "<function>",
    "</function",
    "<parameter=",
    "<parameter>",
    "</parameter>",
];

/// Markers of dialects no parser here reads.
const FOREIGN_MARKERS: &[&str] = &[
    "<function_calls",
    "</function_calls",
    "<invoke ",
    "</invoke>",
    "<=call>",
];

/// Bytes kept before the first marker for the report.
const EXCERPT_BEFORE: usize = 60;
/// Bytes kept after the first marker.
const EXCERPT_AFTER: usize = 140;
/// Longest excerpt the report carries, after escaping.
const EXCERPT_MAX: usize = 240;

/// Distinct markers a text must carry before it is called a call.
///
/// One marker alone is how a model (or a human, or this documentation)
/// mentions a tag in prose — `<tool_call>` in a sentence. A call block always
/// writes at least an opener and its closer, so two distinct markers is the
/// smallest thing that cannot be an ordinary sentence.
const MIN_DISTINCT_MARKERS: usize = 2;

/// One occurrence tally per marker, in the order the markers were first seen.
type Tally = Vec<(&'static str, usize)>;

/// A tool call found in plain text, as reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WildCall {
    /// Counts of this fork's own call markers, outside a fenced block.
    pub own: Tally,
    /// Counts of another dialect's markers, outside a fenced block.
    pub foreign: Tally,
    /// Marker occurrences inside a fenced code block, which raise nothing.
    pub fenced: usize,
    /// Bytes of visible text scanned.
    pub text_len: usize,
    /// Bounded window around the first marker, control characters escaped.
    pub excerpt: String,
}

impl WildCall {
    /// The markers with their counts as one log field: `"<function=:1,</function:1"`.
    pub fn markers_summary(&self) -> String {
        self.own
            .iter()
            .chain(self.foreign.iter())
            .map(|(marker, count)| format!("{marker}:{count}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// How many markers were found outside a fenced block.
    pub fn total(&self) -> usize {
        self.own.iter().chain(self.foreign.iter()).map(|(_, count)| count).sum()
    }

    /// Markers of another dialect, which no parser here can read.
    pub fn is_foreign(&self) -> bool {
        !self.foreign.is_empty()
    }
}

/// Incremental detector for call markup left in visible text.
///
/// Feed it every visible text delta of one response, in order, then call
/// [`Self::report`]. A marker split across two deltas is still found: the scan
/// holds back the longest marker's worth of bytes between calls.
#[derive(Debug, Default, Clone)]
pub struct WildCallScan {
    own: Tally,
    foreign: Tally,
    fenced: usize,
    /// Text from the first unexamined byte on, re-examined with the next delta.
    tail: String,
    /// The bytes dropped from `tail` most recently, for the excerpt's lead-in.
    lead: String,
    /// Whether `lead` dropped bytes older than it keeps.
    lead_truncated: bool,
    /// Stream offset of `tail[0]`, only used to bound the excerpt.
    tail_start: usize,
    /// Whether only spaces and tabs have been seen since the last newline.
    at_line_start: bool,
    /// Whether the walk is inside a fenced code block.
    in_fence: bool,
    text_len: usize,
    excerpt: Option<String>,
}

impl WildCallScan {
    /// A detector that has seen nothing yet.
    pub fn new() -> Self {
        Self {
            at_line_start: true,
            ..Self::default()
        }
    }

    /// Scan one visible text delta.
    pub fn push_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.text_len += text.len();
        self.tail.push_str(text);
        self.scan(false);
    }

    /// Finish the scan and report the call it found, if any.
    pub fn report(&mut self) -> Option<WildCall> {
        self.scan(true);
        if self.own.len() + self.foreign.len() < MIN_DISTINCT_MARKERS {
            return None;
        }
        Some(WildCall {
            own: std::mem::take(&mut self.own),
            foreign: std::mem::take(&mut self.foreign),
            fenced: self.fenced,
            text_len: self.text_len,
            excerpt: self.excerpt.take().unwrap_or_default(),
        })
    }

    /// Bytes of visible text scanned so far.
    pub fn text_len(&self) -> usize {
        self.text_len
    }

    /// Whether a marker was already found outside a fenced block.
    pub fn found(&self) -> bool {
        !self.own.is_empty() || !self.foreign.is_empty()
    }

    /// Whether the text already carries enough distinct markers to be a call.
    pub fn is_wild(&self) -> bool {
        self.own.len() + self.foreign.len() >= MIN_DISTINCT_MARKERS
    }

    /// Walk the buffer, counting markers, then drop what has been examined.
    fn scan(&mut self, final_pass: bool) {
        let mut p = 0usize;
        loop {
            match self.step(p, !final_pass) {
                Step::Marker {
                    marker,
                    len,
                    foreign,
                } => {
                    self.record(marker, foreign, p);
                    p += len;
                    self.at_line_start = false;
                }
                Step::Fence { len } => {
                    p += len;
                    self.in_fence = !self.in_fence;
                    self.at_line_start = false;
                }
                Step::Space { len } => p += len,
                Step::Char { len, at_line_start } => {
                    p += len;
                    self.at_line_start = at_line_start;
                }
                Step::End | Step::Incomplete => break,
            }
        }

        let cut = floor_char_boundary(&self.tail, p);
        if cut > 0 {
            self.hold_lead(cut);
        }
        self.tail.drain(..cut);
        self.tail_start += cut;
    }

    /// Keep the last few bytes dropped from the buffer, for the excerpt.
    fn hold_lead(&mut self, cut: usize) {
        self.lead.push_str(&self.tail[..cut]);
        if self.lead.len() > EXCERPT_BEFORE {
            let excess = self.lead.len() - EXCERPT_BEFORE;
            let keep = floor_char_boundary(&self.lead, excess);
            self.lead.drain(..keep);
            self.lead_truncated = true;
        }
    }

    /// What the buffer holds at byte `p`.
    fn step(&self, p: usize, hold: bool) -> Step {
        let Some(rest) = self.tail.get(p..) else {
            return Step::End;
        };
        let Some(first) = rest.chars().next() else {
            return Step::End;
        };

        if self.at_line_start {
            // A fence opens or closes on a line of its own, after spaces.
            if first == ' ' || first == '\t' {
                return Step::Space {
                    len: first.len_utf8(),
                };
            }
            if rest.starts_with("```") || rest.starts_with("~~~") {
                let len = rest
                    .chars()
                    .take_while(|ch| *ch == '`' || *ch == '~')
                    .map(char::len_utf8)
                    .sum();
                return Step::Fence { len };
            }
            // One or two backticks at the end of the buffer may still become
            // a fence: hold them, or the walk loses the line start on the
            // first backtick and never sees the other two.
            if hold && rest.len() < 3 && rest.chars().all(|ch| ch == '`' || ch == '~') {
                return Step::Incomplete;
            }
        }

        match marker_at(rest, hold) {
            Match::Found {
                marker,
                len,
                foreign,
            } => Step::Marker {
                marker,
                len,
                foreign,
            },
            Match::Incomplete => Step::Incomplete,
            Match::None => Step::Char {
                len: first.len_utf8(),
                at_line_start: first == '\n'
                    || ((first == ' ' || first == '\t') && self.at_line_start),
            },
        }
    }

    /// Count one marker occurrence, and keep the first window for the report.
    fn record(&mut self, marker: &'static str, foreign: bool, p: usize) {
        if self.in_fence {
            self.fenced += 1;
            return;
        }
        if self.excerpt.is_none() {
            self.excerpt = Some(self.excerpt_at(p));
        }
        let tally = if foreign {
            &mut self.foreign
        } else {
            &mut self.own
        };
        match tally.iter_mut().find(|(seen, _)| *seen == marker) {
            Some((_, count)) => *count += 1,
            None => tally.push((marker, 1)),
        }
    }

    /// The bounded window around the marker at byte `p` of the buffer.
    fn excerpt_at(&self, p: usize) -> String {
        let head_start = floor_char_boundary(&self.tail, p.saturating_sub(EXCERPT_BEFORE));
        let tail_end = floor_char_boundary(&self.tail, p + EXCERPT_AFTER);
        let head_truncated = head_start > 0 || (p == 0 && self.lead_truncated);
        let mut raw = String::with_capacity(EXCERPT_BEFORE + EXCERPT_AFTER);
        if p > 0 {
            raw.push_str(&self.tail[head_start..p]);
        } else {
            raw.push_str(&self.lead);
        }
        raw.push_str(&self.tail[p..tail_end]);

        let mut window = String::with_capacity(raw.len() + 4);
        if head_truncated {
            window.push('…');
        }
        for ch in raw.chars() {
            match ch {
                '\n' => window.push_str("\\n"),
                '\r' => window.push_str("\\r"),
                '\t' => window.push_str("\\t"),
                ch if ch.is_control() => window.push('\u{fffd}'),
                ch => window.push(ch),
            }
        }
        if tail_end < self.tail.len() {
            window.push('…');
        }
        let cut = floor_char_boundary(&window, EXCERPT_MAX);
        window.truncate(cut);
        window
    }
}

/// One step of the walk.
enum Step {
    /// A whole marker starts here.
    Marker {
        marker: &'static str,
        len: usize,
        foreign: bool,
    },
    /// A fence line starts here: three or more backticks or tildes.
    Fence { len: usize },
    /// One space or tab at the start of a line.
    Space { len: usize },
    /// One ordinary character, and the line-start state after it.
    Char { len: usize, at_line_start: bool },
    /// Every byte left is examined.
    End,
    /// A marker's prefix reaches the end of the buffer: wait for more text.
    Incomplete,
}

/// Outcome of looking for a marker at one position.
enum Match {
    Found {
        marker: &'static str,
        len: usize,
        foreign: bool,
    },
    Incomplete,
    None,
}

/// Look for a marker at the start of `rest`.
///
/// The longest matching marker wins, so `</function_calls>` stays the foreign
/// closer instead of being read as an own `</function`.
///
/// A pending longer marker outranks a shorter complete one: while the buffer
/// ends inside `</function_calls`, the `</function` it starts with must wait,
/// or the dialect is misread and the rest of the closer is scanned as prose.
///
/// `hold` allows a truncated marker to wait for the rest of its bytes; without
/// it (the final pass) a prefix left at end-of-text is not a marker.
fn marker_at(rest: &str, hold: bool) -> Match {
    let mut found: Option<Match> = None;
    let mut incomplete = false;
    for (markers, foreign) in [(OWN_MARKERS, false), (FOREIGN_MARKERS, true)] {
        for marker in markers {
            if rest.starts_with(marker)
                && found.as_ref().is_none_or(|matched| matched_marker_len(matched) < marker.len())
            {
                found = Some(Match::Found {
                    marker,
                    len: marker.len(),
                    foreign,
                });
            } else if hold
                && rest.len() < marker.len()
                && !rest.is_empty()
                && marker.starts_with(rest)
            {
                incomplete = true;
            }
        }
    }
    if incomplete {
        return Match::Incomplete;
    }
    found.unwrap_or(Match::None)
}

/// Length of the marker a [`Match::Found`] carries.
fn matched_marker_len(found: &Match) -> usize {
    match found {
        Match::Found { len, .. } => *len,
        Match::Incomplete | Match::None => 0,
    }
}

/// Longest prefix of `text` that ends on a character boundary.
fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

#[cfg(test)]
mod corpus;
#[cfg(test)]
mod tests;
