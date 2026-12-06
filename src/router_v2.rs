//! Router v2 + Persistent Binary `IRX1` Index (`router.idx`) for Chunked `.ikv` Pools.
//!
//! Incorporates four empirically validated retrieval upgrades distilled from `graph-search`
//! (zero external dependencies — pure Rust + `src/blake3.rs`):
//!   1. Full-body Markdown section postings (~80-line sections with heading ancestry,
//!      eliminating the 700-char manifest excerpt blind spot).
//!   2. Identifier-aware `camelCase` / `HTTPServer` / `snake_case` / digit-boundary splitting
//!      paired with a separate whole-lexeme channel combined via `split.max(whole)` (zero
//!      double-counting!) plus multiword-only stopword stripping and quote-safe procedural
//!      prompt-suffix cleanup.
//!   3. Line-level single-link hub/index credit (`credit_index_links` for `index.md` / `log.md`
//!      and curated `full extracted-text review` pointers) + `u128` uncovered-term complementary
//!      multi-chunk selection (stays focused at 1 dynamic chunk for single-topic queries,
//!      automatically expands to 2 complementary chunks for cross-chunk comparative queries).
//!   4. Compact BLAKE3-verified binary `IRX1` sidecar (`router.idx`) for instant cold boot
//!      and automatic source-to-`.ikv` staleness detection.

use crate::blake3;
use crate::cartridge_pool::{ChunkMeta, CorpusManifest, RouteDecision};
use crate::ikv::IkvHeader;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const IRX_MAGIC: [u8; 8] = *b"IRX1\0\0\0\0";
pub const IRX_VERSION: u32 = 1;
pub const NO_NOTE: u32 = u32::MAX;

const FLAG_HUB_LINE: u8 = 1 << 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterMode {
    Legacy,
    V2,
}

impl RouterMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "legacy" | "v1" => Ok(Self::Legacy),
            "v2" | "body" => Ok(Self::V2),
            other => Err(format!("unknown --router-mode '{other}' (expected legacy|v2)")),
        }
    }
}

/// Configurable ablation switches for controlled A/B benchmarking.
#[derive(Clone, Debug)]
pub struct RouterConfig {
    pub mode: RouterMode,
    pub use_body: bool,
    pub use_camelcase: bool,
    pub use_proc_strip: bool,
    pub use_hub_credit: bool,
    pub use_complementary: bool,
    pub use_tier_deferral: bool,
    pub explain: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            mode: RouterMode::V2,
            use_body: true,
            use_camelcase: true,
            use_proc_strip: true,
            use_hub_credit: true,
            use_complementary: true,
            use_tier_deferral: true,
            explain: false,
        }
    }
}

/// Observable routing decision explanation (`--route-explain`).
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct RoutePlan {
    pub tier: String,
    pub effective_query: String,
    pub stripped_suffixes: Vec<String>,
    pub query_terms: Vec<String>,
    pub postings_examined: usize,
    pub hub_credits: Vec<String>,
    pub primary_idf_cov: f64,
    pub complementary_added: Vec<String>,
}

// =============================================================================
// 1. Quote/Backtick-Safe Procedural Suffix Cleanup (from graph-search query_policy.rs)
// =============================================================================

const PROCEDURAL_SUFFIXES: &[&str] = &[
    "Cite the relevant source and explain the execution path.",
    "Distinguish observed behavior from assumptions.",
    "Propose regression tests; do not edit the repository.",
    "Do not edit the repository.",
    "Do not modify files.",
    "Include file paths and line numbers.",
    "Reply concisely with the exact numbers.",
    "Reply concisely with exact numbers for both.",
    "Reply concisely with both exact numbers.",
    "Reply concisely with both exact percentages.",
    "Reply concisely with the exact percentage.",
    "Reply concisely with exact percentages.",
    "Reply concisely with exact numbers.",
    "Reply concisely.",
];

fn quoted_prefixes(text: &str) -> Vec<bool> {
    let mut states = vec![false; text.len() + 1];
    let mut quote: Option<char> = None;
    let mut ticks = 0usize;
    let mut escaped = false;
    let mut previous: Option<char> = None;
    let mut chars = text.char_indices().peekable();
    while let Some((offset, ch)) = chars.next() {
        let mut end = offset + ch.len_utf8();
        if escaped {
            escaped = false;
        } else if ch == '`' && quote.is_none() {
            let mut count = 1usize;
            while chars.peek().is_some_and(|(_, next)| *next == '`') {
                if let Some((at, next)) = chars.next() {
                    end = at + next.len_utf8();
                    count += 1;
                }
            }
            if ticks == 0 {
                ticks = count;
            } else if ticks == count {
                ticks = 0;
            }
        } else if ticks > 0 {
            // Code spans cannot open string quotes or escape closers.
        } else if ch == '\\' {
            escaped = true;
        } else if quote == Some(ch) {
            quote = None;
        } else if quote.is_none()
            && (ch == '"' || (ch == '\'' && !previous.is_some_and(char::is_alphanumeric)))
        {
            quote = Some(ch);
        }
        states[end] = quote.is_some() || ticks > 0;
        previous = Some(ch);
    }
    states
}

/// Strip standalone terminal procedural instructions outside quotes/backticks.
pub fn strip_procedural_suffixes(query: &str) -> (&str, Vec<String>) {
    let protected = quoted_prefixes(query);
    let mut effective = query;
    let mut omitted = Vec::new();
    loop {
        let trimmed = effective.trim_end();
        let candidate = PROCEDURAL_SUFFIXES.iter().find_map(|suffix| {
            let start = trimmed.len().checked_sub(suffix.len())?;
            let (prefix, tail) = (trimmed.get(..start)?, trimmed.get(start..)?);
            let content = prefix.trim_end();
            let boundary = prefix.ends_with(char::is_whitespace)
                && (content.ends_with(['.', '?', '!']) || prefix[content.len()..].contains('\n'));
            if tail.eq_ignore_ascii_case(suffix)
                && !content.is_empty()
                && boundary
                && !protected[prefix.len()]
            {
                Some((prefix, tail))
            } else {
                None
            }
        });
        let Some((prefix, suffix)) = candidate else {
            break;
        };
        omitted.push(suffix.to_owned());
        effective = prefix.trim_end();
    }
    omitted.reverse();
    (effective, omitted)
}

// =============================================================================
// 2. Dual Identifier-Aware Analyzer (camelCase + whole lexemes, split.max(whole))
// =============================================================================

fn is_stopword_v2(w: &str) -> bool {
    matches!(
        w,
        "in" | "of" | "on" | "to" | "by" | "at" | "as" | "is" | "it" | "an" | "or" | "be"
            | "we" | "so" | "if" | "do" | "no" | "up" | "us" | "he" | "me" | "my" | "vs"
            | "the" | "and" | "for" | "that" | "with" | "this" | "from" | "are" | "was" | "were"
            | "what" | "when" | "where" | "which" | "how" | "does" | "did" | "have" | "has"
            | "had" | "not" | "but" | "into" | "onto" | "over" | "under" | "between" | "about"
            | "their" | "they" | "them" | "its" | "our" | "your" | "you" | "can" | "could"
            | "would" | "should" | "will" | "may" | "might" | "also" | "than" | "then" | "only"
            | "according" | "compare" | "compared" | "versus" | "against" | "both" | "each"
            | "most" | "more" | "many" | "much" | "such" | "some" | "used" | "using"
            | "among" | "after" | "before" | "while" | "being" | "been" | "other" | "same"
            | "own" | "report" | "reported" | "authors" | "study" | "paper" | "findings"
            | "finding" | "notes" | "note" | "md" | "percentage" | "percentages" | "percent"
            | "numbers" | "number" | "exact" | "rate" | "rates" | "score" | "scores"
            | "accuracy" | "result" | "results" | "average" | "overall" | "best"
            | "achieved" | "achieve" | "reach" | "reached" | "model" | "models" | "system"
            | "systems" | "benchmark" | "benchmarks" | "task" | "tasks" | "dataset"
            | "datasets" | "set" | "test" | "evaluation" | "evaluated" | "example"
            | "examples" | "question" | "questions" | "answer" | "training" | "method"
            | "approach" | "based" | "large" | "show" | "found" | "given" | "cite"
            | "cited" | "across" | "through" | "within"
    )
}

/// Split `camelCase`, `HTTPServer`, `ResNet50`, `snake_case`, and punctuation into lowercase tokens.
pub fn split_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Vec::new();
    let mut word = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_alphanumeric() {
            if !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
            continue;
        }
        let prev = i.checked_sub(1).and_then(|p| chars.get(p));
        let next = chars.get(i + 1);
        let camel_boundary = c.is_uppercase()
            && prev.is_some_and(|p| {
                p.is_lowercase()
                    || p.is_numeric()
                    || (p.is_uppercase() && next.is_some_and(|n| n.is_lowercase()))
            });
        // Split alpha -> multi-digit suffix like `ResNet50` -> `res`, `net`, `50`
        // while keeping short identifier tags like `gpt4`, `v2`, `7b`, `8b`, `13b` intact via whole_terms!
        let digit_boundary = c.is_ascii_digit()
            && prev.is_some_and(|p| p.is_ascii_alphabetic())
            && word.len() >= 2
            && next.is_some_and(|n| n.is_ascii_digit());
        if (camel_boundary || digit_boundary) && !word.is_empty() {
            words.push(std::mem::take(&mut word));
        }
        for lc in c.to_lowercase() {
            word.push(lc);
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

/// Whole lexemes broken only at whitespace or ASCII punctuation other than `_`.
pub fn whole_lexemes(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (offset, c) in text.char_indices() {
        let delim = c.is_whitespace() || (c.is_ascii_punctuation() && c != '_');
        if delim {
            if let Some(from) = start.take() {
                out.push(text[from..offset].to_lowercase());
            }
        } else if start.is_none() {
            start = Some(offset);
        }
    }
    if let Some(from) = start {
        out.push(text[from..].to_lowercase());
    }
    out
}

/// Legacy-compatible flat lowercase tokenizer (no camelCase splitting) for ablation!
fn flat_tokens_no_camel(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Compute per-region term frequencies using `split.max(whole)` (zero double-counting!).
/// Returns `(tf_map, doc_len)`.
fn analyze_region_tf(text: &str, use_camelcase: bool) -> (HashMap<String, u16>, u16) {
    let mut split_tf: HashMap<String, u16> = HashMap::new();
    let mut split_len: usize = 0;
    let raw_splits = if use_camelcase {
        split_tokens(text)
    } else {
        flat_tokens_no_camel(text)
    };
    for tok in raw_splits {
        if tok.len() < 2 || is_stopword_v2(&tok) {
            continue;
        }
        split_len += 1;
        let e = split_tf.entry(tok).or_insert(0);
        *e = e.saturating_add(1);
    }

    let mut whole_tf: HashMap<String, u16> = HashMap::new();
    let mut whole_len: usize = 0;
    if use_camelcase {
        for w in whole_lexemes(text) {
            if w.len() < 2 || is_stopword_v2(&w) {
                continue;
            }
            whole_len += 1;
            let e = whole_tf.entry(w).or_insert(0);
            *e = e.saturating_add(1);
        }
    }

    // Merge via split.max(whole) — overlapping tokens are NEVER double-counted!
    let mut merged = split_tf;
    for (term, w_cnt) in whole_tf {
        merged
            .entry(term)
            .and_modify(|s_cnt| {
                if w_cnt > *s_cnt {
                    *s_cnt = w_cnt;
                }
            })
            .or_insert(w_cnt);
    }
    let doc_len = split_len.max(whole_len).clamp(1, u16::MAX as usize) as u16;
    (merged, doc_len)
}

fn note_stem(path: &str) -> String {
    let fname = path.rsplit('/').next().unwrap_or(path);
    fname
        .strip_suffix(".md")
        .unwrap_or(fname)
        .to_ascii_lowercase()
}

/// Extract single-link targets (`[[stem]]` or `[label](path.md)`) on one Markdown line.
fn extract_line_md_link_stems(line: &str) -> Vec<String> {
    let mut stems = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // Wikilink [[target]] or [[target|label]]
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(end_rel) = line[i + 2..].find("]]") {
                let inner = &line[i + 2..i + 2 + end_rel];
                let raw = inner.split(['|', '#']).next().unwrap_or("").trim();
                let st = note_stem(raw);
                if !st.is_empty() {
                    stems.push(st);
                }
                i += 4 + end_rel;
                continue;
            }
        }
        // Markdown link [label](dest.md)
        if i + 1 < bytes.len() && bytes[i] == b']' && bytes[i + 1] == b'(' {
            if let Some(end_rel) = line[i + 2..].find(')') {
                let dest = line[i + 2..i + 2 + end_rel]
                    .split(['#', '?'])
                    .next()
                    .unwrap_or("")
                    .trim();
                if dest.ends_with(".md")
                    && !dest.starts_with("http://")
                    && !dest.starts_with("https://")
                {
                    let st = note_stem(dest);
                    if !st.is_empty() {
                        stems.push(st);
                    }
                }
                i += 3 + end_rel;
                continue;
            }
        }
        i += 1;
    }
    stems.sort();
    stems.dedup();
    stems
}

fn strip_frontmatter_and_extract_header(text: &str) -> (String, &str) {
    if !text.starts_with("---") {
        return (String::new(), text);
    }
    let Some(end) = text[3..].find("\n---") else {
        return (String::new(), text);
    };
    let fm = &text[3..3 + end];
    let body = &text[3 + end + 4..];
    let mut header_parts = Vec::new();
    for ln in fm.lines() {
        let t = ln.trim();
        for key in ["title:", "description:", "tags:", "resource:"] {
            if let Some(rest) = t.strip_prefix(key) {
                let val = rest.trim().trim_matches(|c| c == '"' || c == '\'' || c == '[' || c == ']');
                if !val.is_empty() {
                    header_parts.push(val.to_string());
                }
            }
        }
    }
    (header_parts.join(" "), body)
}

// =============================================================================
// 3. Index Data Structures + Binary IRX1 Persistence
// =============================================================================

#[derive(Clone, Debug)]
pub struct ChunkRecord {
    pub id: String,
    pub ikv_path: String,
    pub pinned: bool,
    pub tokens: u32,
    pub tier: u8, // 0 = curated, 1 = expanded, 2 = web
    pub ikv_content_hash: u64,
    pub ikv_n_tokens: u32,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct NoteRecord {
    pub chunk_idx: u16,
    pub tier: u8,
    pub path: String,
    pub stem: String,
    pub source_blake3: [u8; 32],
    pub full_review_target: u32, // NO_NOTE if none
    pub meta_dl: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct RegionRecord {
    pub note_idx: u32,
    pub chunk_idx: u16,
    pub doc_len: u16,
    pub flags: u8,
    pub hub_target_note: u32, // NO_NOTE if not a single-link hub line
}

#[derive(Clone, Copy, Debug)]
pub struct BodyPosting {
    pub region_idx: u32,
    pub tf: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct MetaPosting {
    pub note_idx: u32,
    pub tf: u16,
}

pub struct RouterV2 {
    pub corpus_name: String,
    pub chunks: Vec<ChunkRecord>,
    pub notes: Vec<NoteRecord>,
    pub regions: Vec<RegionRecord>,
    pub body_postings: HashMap<String, Vec<BodyPosting>>,
    pub meta_postings: HashMap<String, Vec<MetaPosting>>,
    pub stem_to_notes: HashMap<String, Vec<u32>>,
    pub avg_dl: f32,
    pub avg_meta_dl: f32,
    pub index_blake3: [u8; 32],
}

fn infer_tier(chunk_id: &str, pinned: bool) -> u8 {
    if pinned || chunk_id.starts_with("core") {
        0
    } else if chunk_id.starts_with("web") {
        2
    } else {
        1
    }
}

/// Resolve a note's `notes/...` path relative to `notes_dir` (handles both repo root & `notes/` dir).
fn resolve_note_file(notes_dir: &Path, rel_path: &str) -> PathBuf {
    let direct = notes_dir.join(rel_path);
    if direct.exists() {
        return direct;
    }
    if let Some(stripped) = rel_path.strip_prefix("notes/") {
        let p = notes_dir.join(stripped);
        if p.exists() {
            return p;
        }
    }
    direct
}

impl RouterV2 {
    /// Build a full-body RouterV2 index from `manifest` + raw `.md` files under `notes_dir`
    /// (plus optional `ikv_dir` to record each `.ikv` header's `content_hash` & `n_tokens`).
    pub fn build_from_disk(
        manifest: &CorpusManifest,
        notes_dir: &Path,
        ikv_dir: Option<&Path>,
    ) -> Result<Self, String> {
        Self::build_from_disk_with_opts(manifest, notes_dir, ikv_dir, true)
    }

    /// Build a RouterV2 index with explicit `use_camelcase` control (used for true document+query ablation).
    pub fn build_from_disk_with_opts(
        manifest: &CorpusManifest,
        notes_dir: &Path,
        ikv_dir: Option<&Path>,
        use_camelcase: bool,
    ) -> Result<Self, String> {
        let mut chunks = Vec::with_capacity(manifest.chunks.len());
        let mut notes = Vec::new();
        let mut stem_to_notes: HashMap<String, Vec<u32>> = HashMap::new();

        // Pass 1: Register chunks and notes (needed before resolving single-link hub targets!)
        for (ci, ch) in manifest.chunks.iter().enumerate() {
            let tier = infer_tier(&ch.id, ch.pinned);
            let mut ikv_content_hash = 0u64;
            let mut ikv_n_tokens = ch.tokens as u32;
            let ikv_candidate = if let Some(d) = ikv_dir {
                let fname = Path::new(&ch.ikv_path)
                    .file_name()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(&ch.ikv_path));
                d.join(fname)
            } else {
                PathBuf::from(&ch.ikv_path)
            };
            if ikv_candidate.exists() {
                if let Ok(mut f) = File::open(&ikv_candidate) {
                    let mut hdr_buf = [0u8; 4096];
                    if f.read_exact(&mut hdr_buf).is_ok() {
                        if let Ok(hdr) = IkvHeader::decode(&hdr_buf) {
                            ikv_content_hash = hdr.content_hash;
                            ikv_n_tokens = hdr.n_tokens;
                        }
                    }
                }
            }
            chunks.push(ChunkRecord {
                id: ch.id.clone(),
                ikv_path: ch.ikv_path.clone(),
                pinned: ch.pinned,
                tokens: ch.tokens as u32,
                tier,
                ikv_content_hash,
                ikv_n_tokens,
            });
            for nm in &ch.notes {
                let nidx = notes.len() as u32;
                let st = note_stem(&nm.path);
                if !st.is_empty() {
                    stem_to_notes.entry(st.clone()).or_default().push(nidx);
                }
                notes.push(NoteRecord {
                    chunk_idx: ci as u16,
                    tier,
                    path: nm.path.clone(),
                    stem: st,
                    source_blake3: [0u8; 32],
                    full_review_target: NO_NOTE,
                    meta_dl: 1,
                });
            }
        }

        // Pass 2: Read all raw `.md` files (with BLAKE3 hashing), build ~80-line Markdown section
        // regions, line-level single-link hub entries (`index.md`/`log.md`), curated full-review
        // pointers, AND metadata postings (for empty-body fallback & ablations).
        let mut regions: Vec<RegionRecord> = Vec::with_capacity(notes.len() * 3);
        let mut body_postings: HashMap<String, Vec<BodyPosting>> = HashMap::new();
        let mut meta_postings: HashMap<String, Vec<MetaPosting>> = HashMap::new();
        let mut total_body_dl: u64 = 0;
        let mut body_reg_count: u64 = 0;
        let mut total_meta_dl: u64 = 0;
        let mut files_read: usize = 0;

        let mut note_cursor = 0usize;
        for (ci, ch) in manifest.chunks.iter().enumerate() {
            let tag_str = ch.tags.join(" ");
            for nm in &ch.notes {
                let nidx = note_cursor as u32;
                note_cursor += 1;

                // Metadata postings (mirrors manifest title + path + tags + keywords)
                let meta_blob = format!("{} {} {} {} {}", nm.path, nm.title, nm.title, tag_str, nm.keywords);
                let (meta_tf, meta_dl) = analyze_region_tf(&meta_blob, use_camelcase);
                notes[nidx as usize].meta_dl = meta_dl;
                total_meta_dl += meta_dl as u64;
                for (term, tf) in meta_tf {
                    let list = meta_postings
                        .entry(term)
                        .or_insert_with(|| Vec::with_capacity(4));
                    list.push(MetaPosting { note_idx: nidx, tf });
                }

                // Read raw markdown file from disk (fallback to manifest keywords if missing!)
                let note_path = resolve_note_file(notes_dir, &nm.path);
                let raw_bytes = std::fs::read(&note_path).ok();
                let raw_text: String = if let Some(bytes) = raw_bytes {
                    files_read += 1;
                    notes[nidx as usize].source_blake3 = blake3::hash(&bytes);
                    String::from_utf8_lossy(&bytes).into_owned()
                } else {
                    format!("{}\n{}", nm.title, nm.keywords)
                };

                let (fm_header, body) = strip_frontmatter_and_extract_header(&raw_text);
                let fname = Path::new(&nm.path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                let is_reserved_index = fname == "index.md" || fname == "log.md";

                // Detect curated overview -> single full extracted-text review pointer
                if ch.pinned {
                    for line in body.lines().take(25) {
                        if line.contains("full extracted-text review") || line.contains("../expanded/") {
                            let stems = extract_line_md_link_stems(line);
                            if stems.len() == 1 {
                                if let Some(targets) = stem_to_notes.get(&stems[0]) {
                                    if let Some(&tidx) =
                                        targets.iter().find(|&&ti| !chunks[notes[ti as usize].chunk_idx as usize].pinned)
                                    {
                                        notes[nidx as usize].full_review_target = tidx;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                if is_reserved_index {
                    // Index each single-link bullet line in `index.md` / `log.md` as its own hub region!
                    // Multi-link lines are skipped to prevent false hub promotion (graph-search rule).
                    for line in body.lines() {
                        let trimmed = line.trim();
                        if trimmed.len() < 12 {
                            continue;
                        }
                        let stems = extract_line_md_link_stems(trimmed);
                        if stems.len() != 1 {
                            continue;
                        }
                        let Some(cands) = stem_to_notes.get(&stems[0]) else {
                            continue;
                        };
                        // Resolve unambiguous target note (preferring different chunk or matching directory)
                        let target_idx = if cands.len() == 1 {
                            cands[0]
                        } else {
                            let parent_dir = nm.path.rsplit_once('/').map_or("", |(d, _)| d);
                            cands
                                .iter()
                                .copied()
                                .find(|&ti| notes[ti as usize].path.starts_with(parent_dir))
                                .unwrap_or(cands[0])
                        };
                        let (tf_map, doc_len) = analyze_region_tf(trimmed, use_camelcase);
                        if tf_map.is_empty() {
                            continue;
                        }
                        let ridx = regions.len() as u32;
                        regions.push(RegionRecord {
                            note_idx: nidx,
                            chunk_idx: ci as u16,
                            doc_len,
                            flags: FLAG_HUB_LINE,
                            hub_target_note: target_idx,
                        });
                        for (term, tf) in tf_map {
                            let list = body_postings
                                .entry(term)
                                .or_insert_with(|| Vec::with_capacity(4));
                            list.push(BodyPosting { region_idx: ridx, tf });
                        }
                    }
                    continue;
                }

                // Regular Markdown note: split into char- and line-bounded passages (~2,400 chars / <=40 lines)
                // breaking at headings, carrying title + heading ancestry on every passage so buried facts
                // in long unwrapped-paragraph reviews stay at uniform passage length (no BM25 length crush!).
                let title_ctx = if fm_header.is_empty() {
                    nm.title.clone()
                } else {
                    format!("{} {}", nm.title, fm_header)
                };
                let mut heading_stack: Vec<(usize, String)> = Vec::new();
                let mut cur_lines: Vec<&str> = Vec::with_capacity(40);
                let mut cur_chars: usize = 0;
                let mut cur_heading_ctx = title_ctx.clone();
                let mut sec_count = 0usize;

                let flush_section = |lines: &mut Vec<&str>,
                                     chars_acc: &mut usize,
                                     heading_ctx: &str,
                                     sec_idx: usize,
                                     regions: &mut Vec<RegionRecord>,
                                     body_postings: &mut HashMap<String, Vec<BodyPosting>>,
                                     total_body_dl: &mut u64,
                                     body_reg_count: &mut u64| {
                    if lines.is_empty() && sec_idx > 0 {
                        return;
                    }
                    let mut buf = String::with_capacity(heading_ctx.len() + *chars_acc + lines.len() + 16);
                    buf.push_str(heading_ctx);
                    buf.push('\n');
                    for &l in lines.iter() {
                        buf.push_str(l);
                        buf.push('\n');
                    }
                    let (tf_map, doc_len) = analyze_region_tf(&buf, use_camelcase);
                    if !tf_map.is_empty() {
                        let ridx = regions.len() as u32;
                        regions.push(RegionRecord {
                            note_idx: nidx,
                            chunk_idx: ci as u16,
                            doc_len,
                            flags: 0,
                            hub_target_note: NO_NOTE,
                        });
                        *total_body_dl += doc_len as u64;
                        *body_reg_count += 1;
                        for (term, tf) in tf_map {
                            let list = body_postings
                                .entry(term)
                                .or_insert_with(|| Vec::with_capacity(4));
                            list.push(BodyPosting { region_idx: ridx, tf });
                        }
                    }
                    lines.clear();
                    *chars_acc = 0;
                };

                for line in body.lines() {
                    let trimmed = line.trim_start();
                    // Skip footnote URL definition boilerplate tail (`[^finding-1]: [Chunk...](https://...)`)
                    if trimmed.starts_with("[^") && trimmed.contains("]: [Chunk ") {
                        continue;
                    }
                    let is_heading = trimmed.starts_with("# ")
                        || trimmed.starts_with("## ")
                        || trimmed.starts_with("### ");
                    if is_heading {
                        if !cur_lines.is_empty() {
                            flush_section(
                                &mut cur_lines,
                                &mut cur_chars,
                                &cur_heading_ctx,
                                sec_count,
                                &mut regions,
                                &mut body_postings,
                                &mut total_body_dl,
                                &mut body_reg_count,
                            );
                            sec_count += 1;
                        }
                        let level = trimmed.bytes().take_while(|&b| b == b'#').count();
                        let htxt = trimmed[level..].trim().to_string();
                        while heading_stack.last().is_some_and(|(l, _)| *l >= level) {
                            heading_stack.pop();
                        }
                        heading_stack.push((level, htxt));
                        cur_heading_ctx = format!(
                            "{} {}",
                            title_ctx,
                            heading_stack
                                .iter()
                                .map(|(_, s)| s.as_str())
                                .collect::<Vec<_>>()
                                .join(" ")
                        );
                    }
                    cur_lines.push(line);
                    cur_chars += line.len() + 1;
                    if cur_lines.len() >= 40 || cur_chars >= 2400 {
                        // Keep small trailing overlap (up to 2 lines / <= 400 chars) across passage boundaries
                        let mut ov_start = cur_lines.len();
                        let mut ov_chars = 0usize;
                        while ov_start > 1 && (cur_lines.len() - ov_start) < 2 {
                            let next_len = cur_lines[ov_start - 1].len() + 1;
                            if ov_chars + next_len > 400 {
                                break;
                            }
                            ov_start -= 1;
                            ov_chars += next_len;
                        }
                        let overlap: Vec<&str> = cur_lines[ov_start..].to_vec();
                        flush_section(
                            &mut cur_lines,
                            &mut cur_chars,
                            &cur_heading_ctx,
                            sec_count,
                            &mut regions,
                            &mut body_postings,
                            &mut total_body_dl,
                            &mut body_reg_count,
                        );
                        sec_count += 1;
                        for &ol in &overlap {
                            cur_lines.push(ol);
                            cur_chars += ol.len() + 1;
                        }
                    }
                }
                if !cur_lines.is_empty() || sec_count == 0 {
                    flush_section(
                        &mut cur_lines,
                        &mut cur_chars,
                        &cur_heading_ctx,
                        sec_count,
                        &mut regions,
                        &mut body_postings,
                        &mut total_body_dl,
                        &mut body_reg_count,
                    );
                }
            }
        }

        if notes_dir != Path::new("/nonexistent") && files_read == 0 && !notes.is_empty() {
            return Err(format!(
                "readable markdown files = 0/{} under '{}' (check path or permissions)",
                notes.len(),
                notes_dir.display()
            ));
        }
        let avg_dl = (total_body_dl as f32 / body_reg_count.max(1) as f32).max(1.0);
        let avg_meta_dl = (total_meta_dl as f32 / notes.len().max(1) as f32).max(1.0);

        let mut router = Self {
            corpus_name: manifest.corpus_name.clone(),
            chunks,
            notes,
            regions,
            body_postings,
            meta_postings,
            stem_to_notes,
            avg_dl,
            avg_meta_dl,
            index_blake3: [0u8; 32],
        };
        router.index_blake3 = router.compute_payload_hash();
        Ok(router)
    }

    /// Build a manifest-only V2 router (fallback when raw `.md` files or `router.idx` are absent).
    pub fn build_from_manifest_only(manifest: &CorpusManifest) -> Self {
        Self::build_from_disk(manifest, Path::new("/nonexistent"), None)
            .expect("manifest-only fallback never fails")
    }

    /// Reconstruct a lightweight `CorpusManifest` directly from `IRX1` chunk records
    /// so `bench-pool` / `serve-pool` can boot strictly from `router.idx` with ZERO JSON parsing!
    pub fn to_manifest(&self, base_dir: &Path) -> CorpusManifest {
        let chunks = self
            .chunks
            .iter()
            .map(|c| {
                let raw = Path::new(&c.ikv_path);
                let ikv_path = if c.ikv_path.starts_with("s3://") {
                    c.ikv_path.clone()
                } else if raw.exists() {
                    c.ikv_path.clone()
                } else {
                    let fname = raw.file_name().unwrap_or(raw.as_os_str());
                    base_dir.join(fname).to_string_lossy().into_owned()
                };
                ChunkMeta {
                    id: c.id.clone(),
                    ikv_path,
                    pinned: c.pinned,
                    tokens: c.tokens as usize,
                    tags: Vec::new(),
                    notes: Vec::new(),
                }
            })
            .collect();
        CorpusManifest {
            corpus_name: self.corpus_name.clone(),
            chunks,
        }
    }

    pub fn num_notes(&self) -> usize {
        self.notes.len()
    }

    pub fn num_regions(&self) -> usize {
        self.regions.len()
    }

    pub fn num_body_terms(&self) -> usize {
        self.body_postings.len()
    }

    fn serialize_payload(&self) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::with_capacity(self.regions.len() * 24 + self.body_postings.len() * 32);
        let put_u8 = |b: &mut Vec<u8>, v: u8| b.push(v);
        let put_u16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
        let put_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let put_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let put_str = |b: &mut Vec<u8>, s: &str| {
            let bs = s.as_bytes();
            b.extend_from_slice(&(bs.len() as u32).to_le_bytes());
            b.extend_from_slice(bs);
        };

        put_str(&mut buf, &self.corpus_name);

        // 1. Chunks
        for c in &self.chunks {
            put_str(&mut buf, &c.id);
            put_str(&mut buf, &c.ikv_path);
            put_u8(&mut buf, u8::from(c.pinned));
            put_u8(&mut buf, c.tier);
            put_u32(&mut buf, c.tokens);
            put_u64(&mut buf, c.ikv_content_hash);
            put_u32(&mut buf, c.ikv_n_tokens);
        }

        // 2. Notes
        for n in &self.notes {
            put_u16(&mut buf, n.chunk_idx);
            put_u8(&mut buf, n.tier);
            put_u16(&mut buf, n.meta_dl);
            put_u32(&mut buf, n.full_review_target);
            buf.extend_from_slice(&n.source_blake3);
            put_str(&mut buf, &n.path);
            put_str(&mut buf, &n.stem);
        }

        // 3. Regions
        for r in &self.regions {
            put_u32(&mut buf, r.note_idx);
            put_u16(&mut buf, r.chunk_idx);
            put_u16(&mut buf, r.doc_len);
            put_u8(&mut buf, r.flags);
            put_u32(&mut buf, r.hub_target_note);
        }

        // 4. Body postings (sorted deterministically by term for reproducible BLAKE3!)
        let mut body_terms: Vec<&String> = self.body_postings.keys().collect();
        body_terms.sort();
        for term in body_terms {
            let list = &self.body_postings[term];
            put_str(&mut buf, term);
            put_u32(&mut buf, list.len() as u32);
            for p in list {
                put_u32(&mut buf, p.region_idx);
                put_u16(&mut buf, p.tf);
            }
        }

        // 5. Metadata postings
        let mut meta_terms: Vec<&String> = self.meta_postings.keys().collect();
        meta_terms.sort();
        for term in meta_terms {
            let list = &self.meta_postings[term];
            put_str(&mut buf, term);
            put_u32(&mut buf, list.len() as u32);
            for p in list {
                put_u32(&mut buf, p.note_idx);
                put_u16(&mut buf, p.tf);
            }
        }

        // 6. Stem map
        let mut stems: Vec<&String> = self.stem_to_notes.keys().collect();
        stems.sort();
        for st in stems {
            let list = &self.stem_to_notes[st];
            put_str(&mut buf, st);
            put_u32(&mut buf, list.len() as u32);
            for &ni in list {
                put_u32(&mut buf, ni);
            }
        }

        buf
    }

    fn compute_payload_hash(&self) -> [u8; 32] {
        blake3::hash(&self.serialize_payload())
    }

    /// Save binary `IRX1` index file with full BLAKE3-256 payload checksum.
    pub fn save_binary(&mut self, path: &Path) -> Result<usize, String> {
        let payload = self.serialize_payload();
        let checksum = blake3::hash(&payload);
        self.index_blake3 = checksum;

        let f = File::create(path).map_err(|e| format!("create '{}': {e}", path.display()))?;
        let mut w = BufWriter::new(f);

        // 84-byte fixed header:
        // [0..8] magic, [8..12] version, [12..36] 6×u32 counts, [36..44] 2×f32 avgs,
        // [44..52] u64 payload_len, [52..84] 32B BLAKE3 checksum.
        w.write_all(&IRX_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&IRX_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.chunks.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.notes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.regions.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.body_postings.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.meta_postings.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.stem_to_notes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&self.avg_dl.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&self.avg_meta_dl.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(payload.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&checksum).map_err(|e| e.to_string())?;
        w.write_all(&payload).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
        Ok(84 + payload.len())
    }

    /// Load & BLAKE3-verify a binary `IRX1` index file (`router.idx`).
    pub fn load_binary(path: &Path) -> Result<(Self, f64), String> {
        let t0 = Instant::now();
        let f = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut hdr = [0u8; 84];
        r.read_exact(&mut hdr)
            .map_err(|e| format!("truncated IRX1 header in '{}': {e}", path.display()))?;
        if hdr[0..8] != IRX_MAGIC {
            return Err("invalid IRX1 magic".into());
        }
        let g32 = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let gf32 = |o: usize| f32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let g64 = |o: usize| u64::from_le_bytes(hdr[o..o + 8].try_into().unwrap());

        let version = g32(8);
        if version != IRX_VERSION {
            return Err(format!("unsupported IRX1 version {version}"));
        }
        let n_chunks = g32(12) as usize;
        let n_notes = g32(16) as usize;
        let n_regions = g32(20) as usize;
        let n_body_terms = g32(24) as usize;
        let n_meta_terms = g32(28) as usize;
        let n_stems = g32(32) as usize;
        let avg_dl = gf32(36);
        let avg_meta_dl = gf32(40);
        let payload_len = g64(44) as usize;
        let mut expected_b3 = [0u8; 32];
        expected_b3.copy_from_slice(&hdr[52..84]);

        if payload_len > 2 << 30 {
            return Err(format!("IRX1 payload_len {payload_len} exceeds 2 GiB safety limit"));
        }
        let mut payload = vec![0u8; payload_len];
        r.read_exact(&mut payload)
            .map_err(|e| format!("truncated IRX1 payload in '{}': {e}", path.display()))?;

        // Verify BLAKE3 integrity before trusting any byte!
        let actual_b3 = blake3::hash(&payload);
        if actual_b3 != expected_b3 {
            return Err(format!(
                "IRX1 BLAKE3 checksum mismatch (expected {}, got {})",
                blake3::to_hex(&expected_b3),
                blake3::to_hex(&actual_b3)
            ));
        }

        let mut cur = 0usize;
        let rd = |cur: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = cur.checked_add(n).ok_or_else(|| "IRX1 cursor overflow".to_string())?;
            if end > payload.len() {
                return Err("unexpected EOF in IRX1 payload".into());
            }
            let s = &payload[*cur..end];
            *cur = end;
            Ok(s)
        };
        let rd_u8 = |c: &mut usize| -> Result<u8, String> { Ok(rd(c, 1)?[0]) };
        let rd_u16 = |c: &mut usize| -> Result<u16, String> {
            Ok(u16::from_le_bytes(rd(c, 2)?.try_into().unwrap()))
        };
        let rd_u32 = |c: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(rd(c, 4)?.try_into().unwrap()))
        };
        let rd_u64 = |c: &mut usize| -> Result<u64, String> {
            Ok(u64::from_le_bytes(rd(c, 8)?.try_into().unwrap()))
        };
        let rd_str = |c: &mut usize| -> Result<String, String> {
            let len = rd_u32(c)? as usize;
            let bytes = rd(c, len)?;
            std::str::from_utf8(bytes)
                .map(str::to_string)
                .map_err(|e| format!("invalid UTF-8 in IRX1 string: {e}"))
        };

        let corpus_name = rd_str(&mut cur)?;

        let mut chunks = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            let id = rd_str(&mut cur)?;
            let ikv_path = rd_str(&mut cur)?;
            let pinned = rd_u8(&mut cur)? != 0;
            let tier = rd_u8(&mut cur)?;
            let tokens = rd_u32(&mut cur)?;
            let ikv_content_hash = rd_u64(&mut cur)?;
            let ikv_n_tokens = rd_u32(&mut cur)?;
            chunks.push(ChunkRecord {
                id,
                ikv_path,
                pinned,
                tokens,
                tier,
                ikv_content_hash,
                ikv_n_tokens,
            });
        }

        let mut notes = Vec::with_capacity(n_notes);
        for _ in 0..n_notes {
            let chunk_idx = rd_u16(&mut cur)?;
            let tier = rd_u8(&mut cur)?;
            let meta_dl = rd_u16(&mut cur)?;
            let full_review_target = rd_u32(&mut cur)?;
            let mut source_blake3 = [0u8; 32];
            source_blake3.copy_from_slice(rd(&mut cur, 32)?);
            let path = rd_str(&mut cur)?;
            let stem = rd_str(&mut cur)?;
            notes.push(NoteRecord {
                chunk_idx,
                tier,
                path,
                stem,
                source_blake3,
                full_review_target,
                meta_dl,
            });
        }

        let mut regions = Vec::with_capacity(n_regions);
        for _ in 0..n_regions {
            let note_idx = rd_u32(&mut cur)?;
            let chunk_idx = rd_u16(&mut cur)?;
            let doc_len = rd_u16(&mut cur)?;
            let flags = rd_u8(&mut cur)?;
            let hub_target_note = rd_u32(&mut cur)?;
            regions.push(RegionRecord {
                note_idx,
                chunk_idx,
                doc_len,
                flags,
                hub_target_note,
            });
        }

        let mut body_postings = HashMap::with_capacity(n_body_terms);
        for _ in 0..n_body_terms {
            let term = rd_str(&mut cur)?;
            let len = rd_u32(&mut cur)? as usize;
            let mut list = Vec::with_capacity(len);
            for _ in 0..len {
                let region_idx = rd_u32(&mut cur)?;
                let tf = rd_u16(&mut cur)?;
                list.push(BodyPosting { region_idx, tf });
            }
            body_postings.insert(term, list);
        }

        let mut meta_postings = HashMap::with_capacity(n_meta_terms);
        for _ in 0..n_meta_terms {
            let term = rd_str(&mut cur)?;
            let len = rd_u32(&mut cur)? as usize;
            let mut list = Vec::with_capacity(len);
            for _ in 0..len {
                let note_idx = rd_u32(&mut cur)?;
                let tf = rd_u16(&mut cur)?;
                list.push(MetaPosting { note_idx, tf });
            }
            meta_postings.insert(term, list);
        }

        let mut stem_to_notes = HashMap::with_capacity(n_stems);
        for _ in 0..n_stems {
            let st = rd_str(&mut cur)?;
            let len = rd_u32(&mut cur)? as usize;
            let mut list = Vec::with_capacity(len);
            for _ in 0..len {
                list.push(rd_u32(&mut cur)?);
            }
            stem_to_notes.insert(st, list);
        }

        let router = Self {
            corpus_name,
            chunks,
            notes,
            regions,
            body_postings,
            meta_postings,
            stem_to_notes,
            avg_dl,
            avg_meta_dl,
            index_blake3: expected_b3,
        };
        Ok((router, t0.elapsed().as_secs_f64() * 1e3))
    }

    /// Verify every recorded `.ikv` cartridge header against live files on disk (`< 2 ms` for 105 chunks).
    /// Returns `(checked_count, mismatched_ids)`.
    pub fn verify_ikv_headers(&self, base_dir: &Path) -> (usize, Vec<String>) {
        let mut checked = 0usize;
        let mut bad = Vec::new();
        for ch in &self.chunks {
            if ch.ikv_content_hash == 0 {
                continue;
            }
            let p = if Path::new(&ch.ikv_path).is_absolute() {
                PathBuf::from(&ch.ikv_path)
            } else {
                let fname = Path::new(&ch.ikv_path)
                    .file_name()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(&ch.ikv_path));
                base_dir.join(fname)
            };
            if !p.exists() {
                continue;
            }
            if let Ok(mut f) = File::open(&p) {
                let mut buf = [0u8; 4096];
                if f.read_exact(&mut buf).is_ok() {
                    if let Ok(hdr) = IkvHeader::decode(&buf) {
                        checked += 1;
                        if hdr.content_hash != ch.ikv_content_hash || hdr.n_tokens != ch.ikv_n_tokens {
                            bad.push(ch.id.clone());
                        }
                    }
                }
            }
        }
        (checked, bad)
    }

    /// Route `query` using Router v2 + configurable ablation flags.
    pub fn route_with_config(
        &self,
        query: &str,
        vram_resident: &[String],
        max_active_toks: usize,
        max_non_pinned: usize,
        cfg: &RouterConfig,
    ) -> (RouteDecision, RoutePlan) {
        let t0 = Instant::now();
        let mut plan = RoutePlan::default();

        // === Stage 0: Quote-Safe Procedural Suffix Cleanup ===
        let effective = if cfg.use_proc_strip {
            let (eff, stripped) = strip_procedural_suffixes(query);
            plan.stripped_suffixes = stripped;
            eff
        } else {
            query
        };
        plan.effective_query = effective.to_string();

        // Always identify pinned anchors first
        let mut pinned_ids: Vec<usize> = Vec::new();
        let mut used_toks = 0usize;
        for (ci, ch) in self.chunks.iter().enumerate() {
            if ch.pinned {
                pinned_ids.push(ci);
                used_toks += ch.tokens as usize;
            }
        }

        // === Stage 1: Tier-0 Exact Navigation (O(|query|), ZERO posting work!) ===
        let q_low = effective.to_ascii_lowercase();
        let mut explicit_md_pinned = false;
        let mut exact_dyn_chunks: Vec<usize> = Vec::new();
        let mut seen_raw: HashSet<String> = HashSet::new();
        for piece in q_low.split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '(' | ')' | '[' | ']' | '\'' | '"' | ',' | '?' | '!' | ':' | ';'
                )
        }) {
            let trimmed = piece.trim_matches('.');
            let is_md_ref = trimmed.ends_with(".md") || trimmed.starts_with("notes/");
            let stem = note_stem(trimmed);
            if stem.len() >= 4 && seen_raw.insert(stem.clone()) {
                if let Some(nidxs) = self.stem_to_notes.get(&stem) {
                    // Only treat as exact Tier-0 navigation when stem is an explicit `.md` ref
                    // OR an unambiguous OpenAlex/source ID (`w\d+`, `source-`, etc.)
                    let is_explicit_id = is_md_ref
                        || (stem.starts_with('w') && stem.len() >= 8 && stem[1..].chars().all(|c| c.is_ascii_digit()))
                        || stem.starts_with("source-");
                    if is_explicit_id {
                        for &nidx in nidxs {
                            let ci = self.notes[nidx as usize].chunk_idx as usize;
                            if self.chunks[ci].pinned {
                                if is_md_ref {
                                    explicit_md_pinned = true;
                                }
                            } else if !exact_dyn_chunks.contains(&ci) {
                                exact_dyn_chunks.push(ci);
                            }
                        }
                    }
                }
            }
        }

        // Tier-0 Short-Circuit A: explicit `.md` inside pinned anchor, zero dynamic exact matches
        if explicit_md_pinned && exact_dyn_chunks.is_empty() {
            plan.tier = "exact_anchor".into();
            let chunk_ids: Vec<String> = pinned_ids.iter().map(|&ci| self.chunks[ci].id.clone()).collect();
            let scored_out = chunk_ids.iter().map(|id| (id.clone(), 100.0)).collect();
            return (
                RouteDecision {
                    chunk_ids,
                    chunk_scores: scored_out,
                    total_tokens: used_toks,
                    route_ms: t0.elapsed().as_secs_f64() * 1e3,
                },
                plan,
            );
        }

        // Tier-0 Short-Circuit B: explicit `.md` / OpenAlex ID(s) directly resolve all requested dynamic slots!
        if !exact_dyn_chunks.is_empty() && (exact_dyn_chunks.len() >= max_non_pinned || explicit_md_pinned || q_low.contains(".md")) {
            let mut picked_dyn = Vec::new();
            for &ci in &exact_dyn_chunks {
                if picked_dyn.len() >= max_non_pinned {
                    break;
                }
                let ctok = self.chunks[ci].tokens as usize;
                if used_toks + ctok <= max_active_toks {
                    picked_dyn.push(ci);
                    used_toks += ctok;
                }
            }
            if !picked_dyn.is_empty() {
                plan.tier = "exact_dynamic".into();
                return (
                    self.finalize_decision(pinned_ids, picked_dyn, &HashMap::new(), vram_resident, used_toks, t0),
                    plan,
                );
            }
        }

        // === Stage 2: Query Term Analysis (split + compound whole aliases mapped to concept bits) ===
        let is_multiword = effective.split_whitespace().count() > 1;
        let raw_split = if cfg.use_camelcase {
            split_tokens(effective)
        } else {
            flat_tokens_no_camel(effective)
        };
        let mut concept_terms: Vec<String> = Vec::new();
        let mut concept_seen: HashSet<String> = HashSet::new();
        for tok in raw_split {
            if tok.len() < 2 || (is_multiword && is_stopword_v2(&tok)) {
                continue;
            }
            if concept_seen.insert(tok.clone()) && concept_terms.len() < 128 {
                concept_terms.push(tok);
            }
        }

        // Map each query lookup term -> (term_str, bit_mask_in_u128, is_whole_alias)
        // Each split concept gets its own unique bit `1u128 << idx`.
        // Compound whole lexemes (e.g. `longlora` -> `long|lora`, `agentsociety` -> `agent|society`)
        // set the UNION of their constituent split bits so they boost exact matches without inflating
        // uncovered-IDF denominators!
        let n_concepts = concept_terms.len();
        let mut lookup_terms: Vec<(String, u128, bool)> = Vec::with_capacity(n_concepts + 16);
        let mut term_to_bit: HashMap<String, usize> = HashMap::with_capacity(n_concepts);
        for (bi, t) in concept_terms.iter().enumerate() {
            term_to_bit.insert(t.clone(), bi);
            lookup_terms.push((t.clone(), 1u128 << bi, false));
        }
        if cfg.use_camelcase {
            let term_df = |t: &str| -> usize {
                if cfg.use_body {
                    self.body_postings.get(t).map_or(0, Vec::len)
                } else {
                    self.meta_postings.get(t).map_or(0, Vec::len)
                }
            };
            let mut whole_seen: HashSet<String> = HashSet::new();
            // 1. Existing whole lexemes in the query (e.g. `LServe` -> `lserve`, `LongLoRA` -> `longlora`)
            let mut compound_candidates: Vec<String> = whole_lexemes(effective);
            // 2. Symmetric 2-gram & 3-gram adjacent recomposition (e.g. `"tiny click"` -> `tinyclick`,
            //    `"screen spot"` -> `screenspot`, `"distributed data parallel"` -> `distributeddataparallel`)
            //    ONLY kept if the joined compound actually exists as an indexed identifier!
            let raw_seq: Vec<String> = split_tokens(effective);
            for wlen in [2usize, 3usize] {
                if raw_seq.len() >= wlen {
                    for win in raw_seq.windows(wlen) {
                        if win.iter().all(|s| !s.is_empty() && !is_stopword_v2(s)) {
                            let joined = win.concat();
                            if joined.len() >= 4 && term_df(&joined) > 0 {
                                compound_candidates.push(joined);
                            }
                        }
                    }
                }
            }
            for w in compound_candidates {
                if w.len() < 2 || (is_multiword && is_stopword_v2(&w)) {
                    continue;
                }
                if !term_to_bit.contains_key(&w) && whole_seen.insert(w.clone()) {
                    let w_df = term_df(&w);
                    let subs = split_tokens(&w);
                    let mut split_mask = 0u128;
                    let mut min_sub_df = usize::MAX;
                    for sub in &subs {
                        if let Some(&bi) = term_to_bit.get(sub) {
                            split_mask |= 1u128 << bi;
                            let d = term_df(sub);
                            if d > 0 {
                                min_sub_df = min_sub_df.min(d);
                            }
                        }
                    }
                    // If the compound identifier is MUCH rarer than its split constituents
                    // (e.g. `lserve` df=10 vs `serve` df=3000, `tinyclick` df=1 vs `tiny` df=500),
                    // give it its OWN concept bit so common split words can never falsely mark it covered!
                    let own_bit = w_df > 0
                        && concept_terms.len() < 128
                        && (split_mask == 0 || (w_df * 4) < min_sub_df);
                    let mask = if own_bit {
                        let bi = concept_terms.len();
                        concept_terms.push(w.clone());
                        term_to_bit.insert(w.clone(), bi);
                        (1u128 << bi) | split_mask
                    } else {
                        split_mask
                    };
                    if mask != 0 {
                        lookup_terms.push((w, mask, true));
                    }
                }
            }
        }
        plan.query_terms = concept_terms.clone();

        let n_concepts = concept_terms.len();
        let all_bits: u128 = if n_concepts == 0 {
            0
        } else if n_concepts >= 128 {
            u128::MAX
        } else {
            (1u128 << n_concepts) - 1
        };

        // Precompute per-concept IDF for uncovered-term fraction calculations
        let n_reg_f = self.regions.len().max(1) as f64;
        let n_notes_f = self.notes.len().max(1) as f64;
        let mut concept_idf = vec![0.0f64; n_concepts];
        for (bi, t) in concept_terms.iter().enumerate() {
            let df = if cfg.use_body {
                self.body_postings.get(t).map_or(0, Vec::len) as f64
            } else {
                self.meta_postings.get(t).map_or(0, Vec::len) as f64
            };
            let denom_n = if cfg.use_body { n_reg_f } else { n_notes_f };
            concept_idf[bi] = if df > 0.0 {
                (1.0 + (denom_n - df + 0.5) / (df + 0.5)).ln().max(0.05)
            } else {
                0.0
            };
        }
        // Only count query concepts that actually appear somewhere in the index!
        let mut searchable_bits = 0u128;
        let mut total_idf = 0.0f64;
        for (bi, &idf) in concept_idf.iter().enumerate() {
            if idf > 0.0 {
                searchable_bits |= 1u128 << bi;
                total_idf += idf;
            }
        }
        let mask_idf = |m: u128| -> f64 {
            let mut s = 0.0;
            let mut x = m & searchable_bits;
            while x != 0 {
                let bi = x.trailing_zeros() as usize;
                s += concept_idf[bi];
                x &= x - 1;
            }
            s
        };

        // === Stage 3: Shortest-List-First Body-First BM25 + Hub Credit (or Metadata Fallback) ===
        let (mut chunk_scores, chunk_masks, used_tier, postings_examined) = if cfg.use_body {
            let (cs, cm, pe) = self.score_body_pass(
                &lookup_terms,
                all_bits,
                &concept_idf,
                total_idf,
                cfg,
                &mut plan.hub_credits,
            );
            let has_dyn = cs.iter().any(|(&ci, &sc)| !self.chunks[ci].pinned && sc > 0.0);
            if has_dyn {
                (cs, cm, "body", pe)
            } else {
                let (mcs, mcm, mpe) = self.score_meta_pass(&lookup_terms, all_bits, &concept_idf, total_idf);
                (mcs, mcm, "metadata_fallback", pe + mpe)
            }
        } else {
            let (mcs, mcm, mpe) = self.score_meta_pass(&lookup_terms, all_bits, &concept_idf, total_idf);
            (mcs, mcm, "metadata_only", mpe)
        };
        plan.tier = used_tier.into();
        plan.postings_examined = postings_examined;

        // Add mild exact-stem boost for any Tier-0 exact dynamic chunks not yet short-circuited
        for &ci in &exact_dyn_chunks {
            *chunk_scores.entry(ci).or_insert(0.0) += 40.0;
        }

        // Source-tier deferral: slightly defer `web` chunks when a primary chunk covers >= distinct terms
        if cfg.use_tier_deferral {
            let max_primary_cov = chunk_scores
                .keys()
                .filter(|&&ci| !self.chunks[ci].pinned && self.chunks[ci].tier < 2)
                .map(|&ci| chunk_masks.get(&ci).copied().unwrap_or(0).count_ones())
                .max()
                .unwrap_or(0);
            if max_primary_cov >= 2 {
                for (&ci, sc) in chunk_scores.iter_mut() {
                    if self.chunks[ci].tier == 2 {
                        let wcov = chunk_masks.get(&ci).copied().unwrap_or(0).count_ones();
                        if wcov <= max_primary_cov {
                            *sc *= 0.85;
                        }
                    }
                }
            }
        }

        // VRAM cache-hit hysteresis (1.03×)
        let vram_set: HashSet<&str> = vram_resident.iter().map(String::as_str).collect();
        for (&ci, sc) in chunk_scores.iter_mut() {
            if *sc > 0.0 && vram_set.contains(self.chunks[ci].id.as_str()) {
                *sc *= 1.03;
            }
        }

        // Rank dynamic candidate chunks
        let mut candidates: Vec<(usize, f64)> = (0..self.chunks.len())
            .filter(|&ci| !self.chunks[ci].pinned)
            .map(|ci| (ci, chunk_scores.get(&ci).copied().unwrap_or(0.0)))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        // === Stage 4: Pick Dynamic Chunk #1 + u128 Uncovered-Term Complementary Multi-Chunk Selection ===
        let mut picked_dyn: Vec<usize> = Vec::new();
        if max_non_pinned > 0 {
            if let Some(&(c1, sc1)) = candidates.first() {
                let ctok = self.chunks[c1].tokens as usize;
                if sc1 > 0.0 && used_toks + ctok <= max_active_toks {
                    picked_dyn.push(c1);
                    used_toks += ctok;

                    let mut covered_mask = chunk_masks.get(&c1).copied().unwrap_or(0) & searchable_bits;
                    plan.primary_idf_cov = if total_idf > 0.0 {
                        mask_idf(covered_mask) / total_idf
                    } else {
                        1.0
                    };

                    if max_non_pinned > 1 {
                        if !cfg.use_complementary {
                            // Naive top-K: blindly pull next highest-scoring chunks (legacy `--top-chunks 2` behavior)
                            for &(ci, sc) in candidates.iter().skip(1) {
                                if picked_dyn.len() >= max_non_pinned || sc <= 0.0 {
                                    break;
                                }
                                let t = self.chunks[ci].tokens as usize;
                                if used_toks + t <= max_active_toks {
                                    picked_dyn.push(ci);
                                    used_toks += t;
                                }
                            }
                        } else {
                            // Uncovered-term complementary selection!
                            // Only mount an extra chunk if significant query IDF remains UNCOVERED
                            // (either >= 2 uncovered terms >= 20% IDF, OR a single rare high-IDF entity
                            // like `s2` / `lserve` >= 14% IDF) AND a remaining chunk strongly covers it.
                            while picked_dyn.len() < max_non_pinned && total_idf > 0.0 {
                                let remaining_mask = searchable_bits & !covered_mask;
                                let remaining_cnt = remaining_mask.count_ones();
                                let remaining_idf = mask_idf(remaining_mask);
                                let remaining_frac = remaining_idf / total_idf;
                                let multi_uncov = remaining_cnt >= 2 && remaining_frac >= 0.20;
                                let rare_single_uncov =
                                    remaining_cnt == 1 && remaining_idf >= 5.0 && remaining_frac >= 0.14;
                                if !multi_uncov && !rare_single_uncov {
                                    break;
                                }
                                // Filter lookup terms strictly to those touching `remaining_mask`
                                let uncov_terms: Vec<(String, u128, bool)> = lookup_terms
                                    .iter()
                                    .filter_map(|(t, m, w)| {
                                        let um = m & remaining_mask;
                                        if um != 0 { Some((t.clone(), um, *w)) } else { None }
                                    })
                                    .collect();
                                if uncov_terms.is_empty() {
                                    break;
                                }
                                let mut dummy_hubs = Vec::new();
                                let (ucs, ucm, upe) = if cfg.use_body {
                                    self.score_body_pass(
                                        &uncov_terms,
                                        remaining_mask,
                                        &concept_idf,
                                        remaining_idf,
                                        cfg,
                                        &mut dummy_hubs,
                                    )
                                } else {
                                    self.score_meta_pass(&uncov_terms, remaining_mask, &concept_idf, remaining_idf)
                                };
                                plan.postings_examined += upe;

                                // Choose highest-scoring unpicked dynamic chunk on UNCOVERED terms
                                let best_comp = ucs
                                    .into_iter()
                                    .filter(|&(ci, sc)| {
                                        !self.chunks[ci].pinned
                                            && !picked_dyn.contains(&ci)
                                            && sc > 0.0
                                            && used_toks + self.chunks[ci].tokens as usize <= max_active_toks
                                    })
                                    .max_by(|a, b| {
                                        a.1.partial_cmp(&b.1)
                                            .unwrap_or(std::cmp::Ordering::Equal)
                                            .then_with(|| b.0.cmp(&a.0))
                                    });
                                let Some((c2, sc2)) = best_comp else {
                                    break;
                                };
                                let c2_new_mask = ucm.get(&c2).copied().unwrap_or(0) & remaining_mask;
                                let c2_new_cnt = c2_new_mask.count_ones();
                                let c2_new_idf = mask_idf(c2_new_mask);
                                let c2_new_idf_frac = c2_new_idf / total_idf;
                                let strong_multi = c2_new_cnt >= 2 && c2_new_idf_frac >= 0.18 && sc2 >= 0.20 * sc1;
                                let strong_rare =
                                    rare_single_uncov && c2_new_cnt >= 1 && c2_new_idf >= 5.0 && sc2 >= 0.20 * sc1;
                                if strong_multi || strong_rare {
                                    picked_dyn.push(c2);
                                    used_toks += self.chunks[c2].tokens as usize;
                                    covered_mask |= c2_new_mask;
                                    plan.complementary_added.push(format!(
                                        "{}(+{c2_new_cnt}t,{:.0}%idf,sc={:.1})",
                                        self.chunks[c2].id,
                                        c2_new_idf_frac * 100.0,
                                        sc2
                                    ));
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        (
            self.finalize_decision(pinned_ids, picked_dyn, &chunk_scores, vram_resident, used_toks, t0),
            plan,
        )
    }

    fn finalize_decision(
        &self,
        pinned_ids: Vec<usize>,
        mut picked_dyn: Vec<usize>,
        chunk_scores: &HashMap<usize, f64>,
        vram_resident: &[String],
        used_toks: usize,
        t0: Instant,
    ) -> RouteDecision {
        // Preserve relative order of already-VRAM-resident dynamic chunks to maximize 0-ms prefix reuse!
        let vram_pos: HashMap<&str, usize> = vram_resident
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        picked_dyn.sort_by_key(|&ci| {
            vram_pos
                .get(self.chunks[ci].id.as_str())
                .copied()
                .unwrap_or(usize::MAX)
        });
        let mut selected = pinned_ids;
        selected.extend(picked_dyn);

        let chunk_ids: Vec<String> = selected.iter().map(|&ci| self.chunks[ci].id.clone()).collect();
        let scored_out: Vec<(String, f64)> = selected
            .iter()
            .map(|&ci| (self.chunks[ci].id.clone(), chunk_scores.get(&ci).copied().unwrap_or(0.0)))
            .collect();
        RouteDecision {
            chunk_ids,
            chunk_scores: scored_out,
            total_tokens: used_toks,
            route_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    /// Shortest-list-first BM25 over body regions + line-level hub-link credit (`credit_index_links`).
    fn score_body_pass(
        &self,
        lookup_terms: &[(String, u128, bool)],
        active_bits: u128,
        concept_idf: &[f64],
        total_idf: f64,
        cfg: &RouterConfig,
        hub_trace: &mut Vec<String>,
    ) -> (HashMap<usize, f64>, HashMap<usize, u128>, usize) {
        let n_reg = self.regions.len().max(1) as f32;
        let avg_dl = self.avg_dl.max(1.0);

        // Collect & sort posting lists shortest-first (most selective terms first!)
        let mut lists: Vec<(&[BodyPosting], u128, f32)> = Vec::with_capacity(lookup_terms.len());
        for (term, mask, is_whole) in lookup_terms {
            if let Some(plist) = self.body_postings.get(term) {
                if !plist.is_empty() {
                    let df = plist.len() as f32;
                    let mut idf = (1.0 + (n_reg - df + 0.5) / (df + 0.5)).ln().max(0.05);
                    if *is_whole {
                        // Exact compound identifier keeps full IDF weight (1.05x slight specificity reward)
                        idf *= 1.05;
                    }
                    lists.push((plist.as_slice(), *mask, idf));
                }
            }
        }
        lists.sort_by_key(|(plist, _, _)| plist.len());

        // Accumulate per-region (score, term_mask)
        let mut reg_scores: HashMap<u32, (f32, u128)> = HashMap::new();
        let mut examined = 0usize;
        for (plist, mask, idf) in lists {
            examined += plist.len();
            for p in plist {
                let dl = self.regions[p.region_idx as usize].doc_len as f32;
                let tf = p.tf as f32;
                // Heterogeneous mixed-length regions: softer length normalization (b = 0.45)
                let norm = 1.2 * (0.55 + 0.45 * dl / avg_dl);
                let s = idf * tf * 2.2 / (tf + norm);
                let entry = reg_scores.entry(p.region_idx).or_insert((0.0, 0));
                entry.0 += s;
                entry.1 |= mask;
            }
        }

        // Aggregate regions -> notes (Best region wins! No verbose-doc inflation!)
        // Applying line-level hub-link credit (`credit_index_links`) cleanly here!
        let mut note_best: HashMap<u32, (f64, u128)> = HashMap::new();
        for (ridx, (raw_sc, rmask)) in reg_scores {
            let reg = &self.regions[ridx as usize];
            let cov_bits = rmask & active_bits;
            let mut cov_idf = 0.0f64;
            let mut x = cov_bits;
            while x != 0 {
                let bi = x.trailing_zeros() as usize;
                if bi < concept_idf.len() {
                    cov_idf += concept_idf[bi];
                }
                x &= x - 1;
            }
            let cov_frac = if total_idf > 0.0 { cov_idf / total_idf } else { 0.0 };
            // Distinct-concept IDF coverage multiplier: prevents high-TF repetition of 2 generic words
            // from beating a passage covering 85% of the query including rare entity names!
            let score = (raw_sc as f64) * (1.0 + 1.25 * cov_frac);

            let target_note = if (reg.flags & FLAG_HUB_LINE) != 0 && reg.hub_target_note != NO_NOTE {
                if cfg.use_hub_credit {
                    if cfg.explain && hub_trace.len() < 5 && cov_frac >= 0.35 {
                        let tn = &self.notes[reg.hub_target_note as usize];
                        hub_trace.push(format!(
                            "{}->{}({})",
                            self.chunks[reg.chunk_idx as usize].id,
                            self.chunks[tn.chunk_idx as usize].id,
                            tn.stem
                        ));
                    }
                    reg.hub_target_note
                } else {
                    reg.note_idx
                }
            } else {
                reg.note_idx
            };

            note_best
                .entry(target_note)
                .and_modify(|(best_sc, best_mask)| {
                    if score > *best_sc {
                        *best_sc = score;
                        *best_mask = cov_bits;
                    } else if score >= 0.45 * *best_sc {
                        *best_mask |= cov_bits;
                    }
                })
                .or_insert((score, cov_bits));
        }

        // Curated short note -> full extracted-text review pointer credit (strictly MAX per note, NEVER additive sum!)
        if cfg.use_hub_credit {
            let mut curated_max: Vec<(u32, f64, u128)> = Vec::new();
            for (&nidx, &(sc, mask)) in &note_best {
                let target = self.notes[nidx as usize].full_review_target;
                if target != NO_NOTE {
                    curated_max.push((target, sc * 0.45, mask));
                }
            }
            for (tidx, bsc, bmask) in curated_max {
                note_best
                    .entry(tidx)
                    .and_modify(|(sc, m)| {
                        if bsc > *sc {
                            *sc = bsc;
                            *m |= bmask;
                        }
                    })
                    .or_insert((bsc, bmask));
            }
        }

        // Aggregate notes -> chunks (best note + 0.12 * second best; term mask from top note only
        // or tightly-tied co-matching notes >= 0.70*top0 so unrelated notes never hide uncovered terms!)
        let mut per_chunk: HashMap<usize, Vec<(f64, u128)>> = HashMap::new();
        for (nidx, (sc, mask)) in note_best {
            let ci = self.notes[nidx as usize].chunk_idx as usize;
            per_chunk.entry(ci).or_default().push((sc, mask));
        }
        let mut chunk_scores = HashMap::with_capacity(per_chunk.len());
        let mut chunk_masks = HashMap::with_capacity(per_chunk.len());
        for (ci, mut v) in per_chunk {
            v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let top0 = v[0].0;
            let cs = top0 + v.get(1).map_or(0.0, |x| 0.12 * x.0);
            let mut cm = v[0].1;
            for &(sc, m) in v.iter().skip(1).take(1) {
                if sc >= 0.70 * top0 {
                    cm |= m;
                }
            }
            chunk_scores.insert(ci, cs);
            chunk_masks.insert(ci, cm);
        }

        (chunk_scores, chunk_masks, examined)
    }

    /// Shortest-list-first metadata BM25 (empty-body fallback or `--no-body` ablation).
    fn score_meta_pass(
        &self,
        lookup_terms: &[(String, u128, bool)],
        active_bits: u128,
        concept_idf: &[f64],
        total_idf: f64,
    ) -> (HashMap<usize, f64>, HashMap<usize, u128>, usize) {
        let n_notes = self.notes.len().max(1) as f32;
        let avg_dl = self.avg_meta_dl.max(1.0);

        let mut lists: Vec<(&[MetaPosting], u128, f32)> = Vec::with_capacity(lookup_terms.len());
        for (term, mask, is_whole) in lookup_terms {
            if let Some(plist) = self.meta_postings.get(term) {
                if !plist.is_empty() {
                    let df = plist.len() as f32;
                    let mut idf = (1.0 + (n_notes - df + 0.5) / (df + 0.5)).ln().max(0.05);
                    if *is_whole {
                        idf *= 1.05;
                    }
                    lists.push((plist.as_slice(), *mask, idf));
                }
            }
        }
        lists.sort_by_key(|(plist, _, _)| plist.len());

        let mut note_scores: HashMap<u32, (f32, u128)> = HashMap::new();
        let mut examined = 0usize;
        for (plist, mask, idf) in lists {
            examined += plist.len();
            for p in plist {
                let dl = self.notes[p.note_idx as usize].meta_dl as f32;
                let tf = p.tf as f32;
                let norm = 1.2 * (0.25 + 0.75 * dl / avg_dl);
                let s = idf * tf * 2.2 / (tf + norm);
                let e = note_scores.entry(p.note_idx).or_insert((0.0, 0));
                e.0 += s;
                e.1 |= mask;
            }
        }

        let mut per_chunk: HashMap<usize, Vec<(f64, u128)>> = HashMap::new();
        for (nidx, (raw_sc, rmask)) in note_scores {
            let cov_bits = rmask & active_bits;
            let mut cov_idf = 0.0f64;
            let mut x = cov_bits;
            while x != 0 {
                let bi = x.trailing_zeros() as usize;
                if bi < concept_idf.len() {
                    cov_idf += concept_idf[bi];
                }
                x &= x - 1;
            }
            let cov_frac = if total_idf > 0.0 { cov_idf / total_idf } else { 0.0 };
            let sc = (raw_sc as f64) * (1.0 + 1.25 * cov_frac);
            let ci = self.notes[nidx as usize].chunk_idx as usize;
            per_chunk.entry(ci).or_default().push((sc, cov_bits));
        }

        let mut chunk_scores = HashMap::with_capacity(per_chunk.len());
        let mut chunk_masks = HashMap::with_capacity(per_chunk.len());
        for (ci, mut v) in per_chunk {
            v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let top0 = v[0].0;
            let cs = top0 + v.get(1).map_or(0.0, |x| 0.12 * x.0);
            let mut cm = v[0].1;
            for &(sc, m) in v.iter().skip(1).take(2) {
                if sc >= 0.45 * top0 {
                    cm |= m;
                }
            }
            chunk_scores.insert(ci, cs);
            chunk_masks.insert(ci, cm);
        }
        (chunk_scores, chunk_masks, examined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_procedural_suffix_strip_respects_quotes_and_backticks() {
        let q = "What score did HELM get? Reply concisely with exact numbers. Cite the relevant source and explain the execution path. Do not modify files.";
        let (eff, stripped) = strip_procedural_suffixes(q);
        assert_eq!(eff, "What score did HELM get?");
        assert_eq!(stripped.len(), 3);

        // Inside quotes or backticks must NEVER be stripped!
        let quoted = "The error says: \"Do not modify files.";
        assert_eq!(strip_procedural_suffixes(quoted).0, quoted);
        let ticked = "Prompt ends with `Do not modify files.`";
        assert_eq!(strip_procedural_suffixes(ticked).0, ticked);
    }

    #[test]
    fn test_camelcase_and_split_max_whole_no_double_count() {
        assert_eq!(
            split_tokens("DistributedDataParallel AllReduce ResNet50 TinyClick AgentSociety HiCache HTTPServer"),
            vec![
                "distributed", "data", "parallel", "all", "reduce",
                "res", "net", "50", "tiny", "click", "agent", "society", "hi", "cache", "http", "server"
            ]
        );
        // Single occurrence of `TinyClick` should give tf=1 for `tiny`, `click`, `tinyclick` (no double count!)
        let (tf, dl) = analyze_region_tf("TinyClick", true);
        assert_eq!(tf.get("tiny"), Some(&1));
        assert_eq!(tf.get("click"), Some(&1));
        assert_eq!(tf.get("tinyclick"), Some(&1));
        assert_eq!(dl, 2); // max(split_len=2, whole_len=1) = 2 (NOT 3!)
    }

    #[test]
    fn test_hub_credit_complementary_and_irx1_binary_roundtrip() {
        let tmp = std::env::temp_dir().join("inky_router_v2_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("notes/expanded")).unwrap();
        std::fs::create_dir_all(tmp.join("notes/papers")).unwrap();

        // Create authentic fixture notes:
        // - core_curated: notes/papers/mooncake.md
        // - chunk_idx_hub: notes/expanded/index.md (contains bullet pointing to W111.md in chunk_a!)
        // - chunk_a: notes/expanded/W111.md (buried deep fact past 1000 chars + camelCase TinyClick)
        // - chunk_b: notes/expanded/W222.md (ScaleSim AgentSociety fact for multi-chunk comparison)
        std::fs::write(
            tmp.join("notes/papers/mooncake.md"),
            "---\ntitle: Mooncake\n---\nMooncake reports 75% more requests handled. arXiv 2407.00079.\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("notes/expanded/index.md"),
            "# Expanded academic notes\n\n- [Vision GUI Grounding Survey](W111.md) - Complete extracted-text review.\n- [ScaleSim Simulation Serving](W222.md) - Complete extracted-text review.\n",
        )
        .unwrap();
        let filler = "Background overview paragraph discussing general benchmark setups.\n".repeat(30);
        std::fs::write(
            tmp.join("notes/expanded/W111.md"),
            format!("---\ntitle: Vision GUI Grounding Survey\n---\n# Intro\n{filler}\n# Grounding Models\nTinyClick has 0.27 billion parameters and 73% accuracy on ScreenSpot.\n"),
        )
        .unwrap();
        std::fs::write(
            tmp.join("notes/expanded/W222.md"),
            "---\ntitle: ScaleSim\n---\n# Results\nIn AgentSociety, ScaleSim reduced first-token latency by 48-68% versus HiCache.\n",
        )
        .unwrap();

        let manifest_json = r#"{
          "corpus": "test-graph",
          "chunks": [
            {"id":"core_curated","ikv_path":"core.ikv","pinned":true,"tokens":50000,"tags":["curated"],"notes":[
              {"path":"notes/papers/mooncake.md","title":"Mooncake","keywords":"75% 2407.00079","links":[]}
            ]},
            {"id":"chunk_hub","ikv_path":"hub.ikv","pinned":false,"tokens":150000,"tags":["expanded"],"notes":[
              {"path":"notes/expanded/index.md","title":"Expanded academic notes","keywords":"index","links":[]}
            ]},
            {"id":"chunk_a","ikv_path":"a.ikv","pinned":false,"tokens":150000,"tags":["expanded"],"notes":[
              {"path":"notes/expanded/W111.md","title":"Vision GUI Grounding Survey","keywords":"background overview","links":[]}
            ]},
            {"id":"chunk_b","ikv_path":"b.ikv","pinned":false,"tokens":150000,"tags":["expanded"],"notes":[
              {"path":"notes/expanded/W222.md","title":"ScaleSim","keywords":"simulation","links":[]}
            ]}
          ]
        }"#;
        let manifest = CorpusManifest::parse(manifest_json, &tmp).unwrap();
        let mut r = RouterV2::build_from_disk(&manifest, &tmp, None).unwrap();

        // Save & reload binary IRX1 with BLAKE3 integrity verification
        let idx_path = tmp.join("router.idx");
        let nbytes = r.save_binary(&idx_path).unwrap();
        assert!(nbytes > 100);
        let (r2, _load_ms) = RouterV2::load_binary(&idx_path).unwrap();
        assert_eq!(r2.index_blake3, r.index_blake3);

        // Corrupt 1 byte -> must fail BLAKE3 check!
        let mut bad = std::fs::read(&idx_path).unwrap();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        let bad_path = tmp.join("router_corrupt.idx");
        std::fs::write(&bad_path, &bad).unwrap();
        assert!(RouterV2::load_binary(&bad_path).is_err());

        let cfg = RouterConfig::default();

        // 1. Deep buried + camelCase split ("tiny click", "screen spot") -> routes ONLY to chunk_a (no 2nd distractor!)
        let (d1, p1) = r2.route_with_config(
            "What parameter count and Screen Spot score did tiny click achieve? Reply concisely.",
            &[],
            450_000,
            2,
            &cfg,
        );
        assert_eq!(d1.chunk_ids, vec!["core_curated", "chunk_a"]);
        assert_eq!(p1.stripped_suffixes, vec!["Reply concisely."]);

        // 2. Hub index.md credit -> must route to chunk_a, NOT chunk_hub!
        let (d2, _) = r2.route_with_config(
            "Vision GUI Grounding Survey Complete extracted-text review",
            &[],
            450_000,
            1,
            &cfg,
        );
        assert_eq!(d2.chunk_ids, vec!["core_curated", "chunk_a"]);

        // 3. Multi-chunk comparative query -> u128 complementary selection automatically mounts BOTH chunk_a and chunk_b!
        let (d3, p3) = r2.route_with_config(
            "Compare tiny click Screen Spot parameters against ScaleSim latency reduction versus hi cache in agent society.",
            &[],
            450_000,
            2,
            &cfg,
        );
        assert_eq!(d3.chunk_ids.len(), 3, "expected anchor + 2 complementary chunks, got {:?} (plan={:?})", d3.chunk_ids, p3);
        assert!(d3.chunk_ids.contains(&"chunk_a".to_string()));
        assert!(d3.chunk_ids.contains(&"chunk_b".to_string()));

        // 4. Exact anchor guard + boilerplate -> core_curated ONLY!
        let (d4, p4) = r2.route_with_config(
            "According to notes/papers/mooncake.md, what is its arXiv ID? Do not modify files.",
            &[],
            450_000,
            2,
            &cfg,
        );
        assert_eq!(d4.chunk_ids, vec!["core_curated"]);
        assert_eq!(p4.tier, "exact_anchor");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

