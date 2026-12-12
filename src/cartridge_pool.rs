//! Chunked `.ikv` CPU-RAM cartridge pool, zero-dependency BM25 + graph router,
//! and direct-DMA GPU VRAM hot-loader with prefix reuse.
//!
//! Designed for corpora larger than a single GPU's VRAM (e.g., `inkling-research-graph/notes/`
//! at ~11-18M tokens): keeps modular BOS-stripped `.ikv` chunks hot in host CPU RAM (pageable
//! with 64 MiB pinned double-buffered DMA, or CUDA-pinned for zero-memcpy PCIe Gen4 wire speed),
//! routes each query in < 1 ms via Okapi BM25 + exact-ID + 1-hop link expansion, reuses any
//! matching VRAM prefix with 0 ms DMA, and hot-swaps only changed tail chunks into VRAM.

use crate::cuda::{PinnedBuf, RegisteredHostBuf};
use crate::engine::{Engine, HostPagedMountSpec, KvFullSrc, SparseLeaderMode, EXT, NKV};
use crate::ikv::{ensure_ikv_local, IkvCartridge, IkvHeader};
use crate::json::JsonValue;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

// =============================================================================
// Manifest & Metadata Schema
// =============================================================================

#[derive(Clone, Debug)]
pub struct NoteMeta {
    pub path: String,
    pub title: String,
    pub keywords: String,
    pub links: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ChunkMeta {
    pub id: String,
    pub ikv_path: String,
    pub pinned: bool,
    pub tokens: usize,
    pub tags: Vec<String>,
    pub notes: Vec<NoteMeta>,
}

#[derive(Clone, Debug)]
pub struct CorpusManifest {
    pub corpus_name: String,
    pub chunks: Vec<ChunkMeta>,
}

impl CorpusManifest {
    pub fn load(path: &str) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read manifest '{path}': {e}"))?;
        let base_dir = Path::new(path)
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        Self::parse(&raw, &base_dir)
    }

    pub fn parse(raw: &str, base_dir: &Path) -> Result<Self, String> {
        let root = JsonValue::parse(raw).map_err(|e| format!("invalid manifest JSON: {e}"))?;
        let corpus_name = root
            .get("corpus")
            .and_then(JsonValue::as_str)
            .unwrap_or("corpus")
            .to_string();
        let arr = root
            .get("chunks")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| "manifest missing 'chunks' array".to_string())?;
        let mut chunks = Vec::with_capacity(arr.len());
        for item in arr {
            let id = item
                .get("id")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| "chunk missing 'id'".to_string())?
                .to_string();
            let raw_ikv = item
                .get("ikv_path")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("chunk '{id}' missing 'ikv_path'"))?;
            let ikv_path = if raw_ikv.starts_with("s3://") || Path::new(raw_ikv).is_absolute() {
                raw_ikv.to_string()
            } else {
                base_dir.join(raw_ikv).to_string_lossy().into_owned()
            };
            let pinned = item
                .get("pinned")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let tokens = item
                .get("tokens")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0) as usize;
            let tags = item
                .get("tags")
                .and_then(JsonValue::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(JsonValue::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let mut notes = Vec::new();
            if let Some(narr) = item.get("notes").and_then(JsonValue::as_arr) {
                for n in narr {
                    let npath = n
                        .get("path")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let title = n
                        .get("title")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let keywords = n
                        .get("keywords")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let links = n
                        .get("links")
                        .and_then(JsonValue::as_arr)
                        .map(|la| {
                            la.iter()
                                .filter_map(JsonValue::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    notes.push(NoteMeta {
                        path: npath,
                        title,
                        keywords,
                        links,
                    });
                }
            }
            chunks.push(ChunkMeta {
                id,
                ikv_path,
                pinned,
                tokens,
                tags,
                notes,
            });
        }
        if chunks.is_empty() {
            return Err("manifest contains 0 chunks".into());
        }
        Ok(Self {
            corpus_name,
            chunks,
        })
    }
}

// =============================================================================
// Zero-Dependency Okapi BM25 + Exact-ID + 1-Hop Graph Chunk Router (< 1 ms)
// =============================================================================

fn tokenize_text(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !is_stopword(&cur) {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 && !is_stopword(&cur) {
        out.push(cur);
    }
    // Also split hyphen/underscore compounds (e.g. "benchmark-matrix" -> "benchmark", "matrix")
    // while keeping the full compound token for exact ID / slug matching!
    let mut extras = Vec::new();
    for t in &out {
        if t.contains('-') || t.contains('_') {
            for part in t.split(['-', '_']) {
                if part.len() >= 2 && !is_stopword(part) {
                    extras.push(part.to_string());
                }
            }
        }
    }
    out.extend(extras);
    out
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "that" | "with" | "this" | "from" | "are" | "was" | "were"
            | "what" | "when" | "where" | "which" | "how" | "does" | "did" | "have" | "has"
            | "had" | "not" | "but" | "into" | "onto" | "over" | "under" | "between" | "about"
            | "their" | "they" | "them" | "its" | "our" | "your" | "you" | "can" | "could"
            | "would" | "should" | "will" | "may" | "might" | "also" | "than" | "then" | "only"
            | "one" | "two" | "three" | "according" | "reply" | "concisely" | "exact" | "numbers"
            | "note" | "notes" | "md" | "report" | "reported" | "authors" | "paper" | "papers"
    )
}

fn note_stem(path: &str) -> String {
    let fname = path.rsplit('/').next().unwrap_or(path);
    fname
        .strip_suffix(".md")
        .unwrap_or(fname)
        .to_ascii_lowercase()
}

#[allow(dead_code)]
struct IndexedNote {
    chunk_idx: usize,
    stem: String,
    doc_len: usize,
    links: Vec<String>,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct RouteDecision {
    pub chunk_ids: Vec<String>,
    pub chunk_scores: Vec<(String, f64)>,
    pub total_tokens: usize,
    pub route_ms: f64,
}

pub struct ChunkRouter {
    chunks: Vec<ChunkMeta>,
    notes: Vec<IndexedNote>,
    /// Inverted index: term -> Vec<(note_idx, tf)>
    postings: HashMap<String, Vec<(usize, u32)>>,
    /// Stem -> Vec<note_idx> for exact filename/ID boost & 1-hop graph links
    stem_to_notes: HashMap<String, Vec<usize>>,
    avg_dl: f64,
}

impl ChunkRouter {
    pub fn build(manifest: &CorpusManifest) -> Self {
        let mut notes = Vec::new();
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut stem_to_notes: HashMap<String, Vec<usize>> = HashMap::new();
        let mut total_dl = 0usize;

        for (ci, ch) in manifest.chunks.iter().enumerate() {
            let tag_str = ch.tags.join(" ");
            for nm in &ch.notes {
                let nidx = notes.len();
                let stem = note_stem(&nm.path);
                if !stem.is_empty() {
                    stem_to_notes.entry(stem.clone()).or_default().push(nidx);
                }
                // Weight title and path stem higher (2x) than body keywords
                let mut tf: HashMap<String, u32> = HashMap::new();
                let mut dl = 0usize;
                for tok in tokenize_text(&nm.path) {
                    *tf.entry(tok).or_insert(0) += 2;
                    dl += 2;
                }
                for tok in tokenize_text(&nm.title) {
                    *tf.entry(tok).or_insert(0) += 2;
                    dl += 2;
                }
                for tok in tokenize_text(&tag_str) {
                    *tf.entry(tok).or_insert(0) += 1;
                    dl += 1;
                }
                for tok in tokenize_text(&nm.keywords) {
                    *tf.entry(tok).or_insert(0) += 1;
                    dl += 1;
                }
                for (term, count) in tf {
                    postings.entry(term).or_default().push((nidx, count));
                }
                total_dl += dl.max(1);
                notes.push(IndexedNote {
                    chunk_idx: ci,
                    stem,
                    doc_len: dl.max(1),
                    links: nm.links.iter().map(|l| note_stem(l)).collect(),
                });
            }
        }

        let avg_dl = if notes.is_empty() {
            1.0
        } else {
            total_dl as f64 / notes.len() as f64
        };
        Self {
            chunks: manifest.chunks.clone(),
            notes,
            postings,
            stem_to_notes,
            avg_dl,
        }
    }

    pub fn num_notes(&self) -> usize {
        self.notes.len()
    }

    pub fn num_terms(&self) -> usize {
        self.postings.len()
    }

    /// Route `query` to `[pinned anchors] + top-scoring non-pinned chunks` within
    /// `max_active_toks` and `max_non_pinned` limits. Applies exact stem/ID boost,
    /// 1-hop wikilink graph propagation, and a small VRAM-residency hysteresis bonus.
    pub fn route(
        &self,
        query: &str,
        vram_resident: &[String],
        max_active_toks: usize,
        max_non_pinned: usize,
    ) -> RouteDecision {
        let t0 = Instant::now();
        let n_docs = self.notes.len().max(1) as f64;
        let q_toks = tokenize_text(query);
        let q_low = query.to_ascii_lowercase();

        let k1 = 1.5f64;
        let b = 0.75f64;
        let mut note_scores: HashMap<usize, f64> = HashMap::new();

        // 1. Okapi BM25 over inverted index + O(|query|) exact stem lookup
        let mut seen_q: HashSet<&str> = HashSet::new();
        let mut explicit_md_pinned = false;
        let mut exact_dyn_hits = 0usize;
        for qt in &q_toks {
            if !seen_q.insert(qt.as_str()) {
                continue;
            }
            if let Some(plist) = self.postings.get(qt) {
                let df = plist.len() as f64;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
                for &(nidx, tf_u) in plist {
                    let tf = tf_u as f64;
                    let dl = self.notes[nidx].doc_len as f64;
                    let s = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self.avg_dl));
                    *note_scores.entry(nidx).or_insert(0.0) += s;
                }
            }
            // Exact filename / OpenAlex ID / arXiv ID stem match boost
            if let Some(exact_notes) = self.stem_to_notes.get(qt) {
                for &nidx in exact_notes {
                    *note_scores.entry(nidx).or_insert(0.0) += 15.0;
                    if !self.chunks[self.notes[nidx].chunk_idx].pinned {
                        exact_dyn_hits += 1;
                    }
                }
            }
        }
        // O(|query|) check for verbatim dotted/path stems (e.g. "notes/papers/mooncake.md" or "2405.16444")
        let mut seen_raw: HashSet<String> = HashSet::new();
        for piece in q_low.split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | '\'' | '"' | ',' | '?' | '!' | ':' | ';')) {
            let trimmed = piece.trim_matches('.');
            let is_md_ref = trimmed.ends_with(".md") || trimmed.starts_with("notes/");
            let stem = note_stem(trimmed);
            if stem.len() >= 4 && seen_raw.insert(stem.clone()) {
                if let Some(nidxs) = self.stem_to_notes.get(&stem) {
                    for &nidx in nidxs {
                        *note_scores.entry(nidx).or_insert(0.0) += 12.0;
                        if self.chunks[self.notes[nidx].chunk_idx].pinned {
                            if is_md_ref {
                                explicit_md_pinned = true;
                            }
                        } else {
                            exact_dyn_hits += 1;
                        }
                    }
                }
            }
        }

        // 2. 1-hop wikilink graph propagation
        let mut graph_bonus: Vec<(usize, f64)> = Vec::new();
        for (&nidx, &sc) in &note_scores {
            if sc < 2.0 {
                continue;
            }
            for dst_stem in &self.notes[nidx].links {
                if let Some(dst_notes) = self.stem_to_notes.get(dst_stem) {
                    for &didx in dst_notes {
                        graph_bonus.push((didx, sc * 0.25));
                    }
                }
            }
        }
        for (didx, bsc) in graph_bonus {
            *note_scores.entry(didx).or_insert(0.0) += bsc;
        }

        // 3. Aggregate note scores -> chunk scores (max + 0.35 * top-2..4 sum)
        let mut per_chunk_notes: Vec<Vec<f64>> = vec![Vec::new(); self.chunks.len()];
        for (nidx, sc) in note_scores {
            per_chunk_notes[self.notes[nidx].chunk_idx].push(sc);
        }
        let vram_set: HashSet<&str> = vram_resident.iter().map(String::as_str).collect();
        let mut chunk_scores: Vec<(usize, f64)> = Vec::with_capacity(self.chunks.len());
        for (ci, v) in per_chunk_notes.iter_mut().enumerate() {
            v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let mut cs = if v.is_empty() {
                0.0
            } else {
                v[0] + 0.35 * v.iter().skip(1).take(3).sum::<f64>()
            };
            if cs > 0.0 && vram_set.contains(self.chunks[ci].id.as_str()) {
                cs *= 1.05; // small VRAM cache-hit hysteresis bonus
            }
            chunk_scores.push((ci, cs));
        }

        // 4. Select pinned anchors first, then highest-scoring non-pinned chunks within budget
        let mut selected: Vec<usize> = Vec::new();
        let mut used_toks = 0usize;
        for (ci, ch) in self.chunks.iter().enumerate() {
            if ch.pinned {
                selected.push(ci);
                used_toks += ch.tokens;
            }
        }

        let mut candidates: Vec<(usize, f64)> = chunk_scores
            .iter()
            .copied()
            .filter(|&(ci, _)| !self.chunks[ci].pinned)
            .collect();
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        // If the query explicitly cites a `.md` file inside a pinned anchor (and NO exact note
        // stem in any dynamic chunk), skip adding extraneous dynamic distractor chunks!
        let mut picked_dyn: Vec<usize> = Vec::new();
        let skip_dyn = explicit_md_pinned && exact_dyn_hits == 0;
        if !skip_dyn {
            for (ci, sc) in &candidates {
                if picked_dyn.len() >= max_non_pinned {
                    break;
                }
                let ctok = self.chunks[*ci].tokens;
                if *sc <= 0.0 && !picked_dyn.is_empty() {
                    break;
                }
                if used_toks + ctok <= max_active_toks {
                    picked_dyn.push(*ci);
                    used_toks += ctok;
                }
            }
        }

        // Preserve relative order of any already-VRAM-resident dynamic chunks right after anchors
        // so `common_prefix` maximizes 0-ms VRAM reuse!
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
        selected.extend(picked_dyn);

        let score_map: HashMap<usize, f64> = chunk_scores.into_iter().collect();
        let chunk_ids: Vec<String> = selected.iter().map(|&ci| self.chunks[ci].id.clone()).collect();
        let scored_out: Vec<(String, f64)> = selected
            .iter()
            .map(|&ci| (self.chunks[ci].id.clone(), *score_map.get(&ci).unwrap_or(&0.0)))
            .collect();

        RouteDecision {
            chunk_ids,
            chunk_scores: scored_out,
            total_tokens: used_toks,
            route_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}

// =============================================================================
// Asymmetric 3-Bit Far-V Packer (--far-v-u3, Keys Untouched WHT-KV4)
// Clean-room port of Zack Frank's MFlashKV v2 §4.1 uniform 3-bit far-V design
// (scale = 0.88 * absmax_128 / 3.5, 50 B/vec vs 68 B WHT-KV4 = -26.5% V bytes),
// stored in GPU-coalesced planar 128-token pages (6,400 B/page) for bit-exact
// on-the-fly expansion into WHT-KV4 (`nibble = 2*q + 1`, `sc4 = scale / 2`).
// =============================================================================

pub const FAR_V_U3_PAGE_U32S: usize = 12 * 128 + 64; // 1,600 u32 = 6,400 B/page = 50.0 B/tok
pub const FAR_V_U3_PAGE_BYTES: usize = FAR_V_U3_PAGE_U32S * 4;

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let round = (m >> (shift - 1)) & 1;
        return sign | ((m >> shift) + round) as u16;
    }
    let m_round = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (m_round & 0x0080_0000) != 0 {
        let e2 = new_exp + 1;
        if e2 >= 31 {
            return sign | 0x7BFF;
        }
        sign | ((e2 as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((m_round >> 13) as u16)
    }
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Pack a single 128-dim WHT-KV4 vector (`68 B`) into 12 `u32` 3-bit codes + 1 FP16 scale.
#[inline]
pub fn pack_kv4_vec_to_u3(row_bytes: &[u8]) -> ([u32; 12], u16) {
    debug_assert_eq!(row_bytes.len(), 68);
    let sc4 = f32::from_le_bytes(row_bytes[64..68].try_into().unwrap());
    let mut vals = [0.0f32; 128];
    let mut absmax = 0.0f32;
    for w in 0..16 {
        let word = u32::from_le_bytes(row_bytes[w * 4..(w + 1) * 4].try_into().unwrap());
        for j in 0..8 {
            let nib = ((word >> (j * 4)) & 0xF) as i32 - 8;
            let v = nib as f32 * sc4;
            vals[w * 8 + j] = v;
            absmax = absmax.max(v.abs());
        }
    }
    let scale = (0.88f32 * absmax / 3.5f32).max(1e-7f32);
    let sc_h = f32_to_f16(scale);
    let eff_scale = f16_to_f32(sc_h).max(1e-7f32);
    let inv = 1.0f32 / eff_scale;

    let mut cw = [0u32; 12];
    for g4 in 0..4 {
        let mut ws = [0u32; 3];
        for i in 0..32 {
            let v = vals[g4 * 32 + i];
            let q = (v * inv + 3.5f32).round().clamp(0.0, 7.0) as u32;
            let b = i * 3;
            let wi = b >> 5;
            let bo = b & 31;
            ws[wi] |= q << bo;
            if bo > 29 {
                ws[wi + 1] |= q >> (32 - bo);
            }
        }
        cw[g4 * 3] = ws[0];
        cw[g4 * 3 + 1] = ws[1];
        cw[g4 * 3 + 2] = ws[2];
    }
    (cw, sc_h)
}

/// Quantize ONLY the Value half (`is_v = 1`) of a chunk's WHT-KV4 `kv_full` into planar 128-token
/// 3-bit pages (`[n_full=8][NKV=8][n_pages][6,400 B]`), in parallel across all 8 full slots.
pub fn pack_far_v_u3_pages(kv_full: &[u8], n_full: usize, n_tokens: usize, dst: &mut [u8]) {
    let page_toks = 128usize;
    let n_pages = n_tokens.div_ceil(page_toks).max(1);
    let expected_dst = n_full * NKV * n_pages * FAR_V_U3_PAGE_BYTES;
    assert_eq!(dst.len(), expected_dst, "far_v_u3 buffer size mismatch");
    let rb = 68usize;
    let slot_dst_bytes = NKV * n_pages * FAR_V_U3_PAGE_BYTES;

    std::thread::scope(|sc| {
        let mut rem = dst;
        for s in 0..n_full {
            let (slot_dst, rest) = rem.split_at_mut(slot_dst_bytes);
            rem = rest;
            sc.spawn(move || {
                for g in 0..NKV {
                    let src_row_idx = (s * 2 + 1) * NKV + g; // is_v = 1
                    let src_head_base = src_row_idx * n_tokens * rb;
                    for lp in 0..n_pages {
                        let p0 = lp * page_toks;
                        let valid = n_tokens.saturating_sub(p0).min(page_toks);
                        let pg_off = (g * n_pages + lp) * FAR_V_U3_PAGE_BYTES;
                        let pg = &mut slot_dst[pg_off..pg_off + FAR_V_U3_PAGE_BYTES];
                        pg.fill(0);
                        for t in 0..valid {
                            let row_off = src_head_base + (p0 + t) * rb;
                            let (cw, sc_h) = pack_kv4_vec_to_u3(&kv_full[row_off..row_off + rb]);
                            for w in 0..12 {
                                let off = (w * 128 + t) * 4;
                                pg[off..off + 4].copy_from_slice(&cw[w].to_le_bytes());
                            }
                            let soff = 12 * 128 * 4 + t * 2;
                            pg[soff..soff + 2].copy_from_slice(&sc_h.to_le_bytes());
                        }
                    }
                }
            });
        }
    });
}

// =============================================================================
// CPU-RAM Cartridge Pool + Direct-DMA & Tier-2 Host-Paged GPU Hot-Loader
// =============================================================================

enum CachedKvFull {
    Pageable(Vec<u8>),
    Registered(RegisteredHostBuf),
    Pinned(PinnedBuf),
}

struct ChunkSummaryCache {
    page_toks: usize,
    leaders: SparseLeaderMode,
    use_centroids: bool,
    sk_pinned: PinnedBuf,
    mean_pinned: Option<PinnedBuf>,
}

struct CachedChunk {
    header: IkvHeader,
    kv_full: CachedKvFull,
    kv_swa: Vec<u8>,
    cs: Vec<u8>,
    toks: Vec<u32>,
    bytes: usize,
    last_used: u64,
    pinned_anchor: bool,
    summary: Option<ChunkSummaryCache>,
    far_v_u3: Option<PinnedBuf>,
}

impl CachedChunk {
    fn from_cart(cart: IkvCartridge, eng: &Engine, pin_ram: bool, pinned_anchor: bool, tick: u64) -> Self {
        let bytes = cart.total_bytes();
        let kv_full = if pin_ram {
            let mut pb = eng.gpu.pinned(cart.kv_full.len());
            pb.as_mut_slice()[..cart.kv_full.len()].copy_from_slice(&cart.kv_full);
            CachedKvFull::Pinned(pb)
        } else {
            CachedKvFull::Pageable(cart.kv_full)
        };
        Self {
            header: cart.header,
            kv_full,
            kv_swa: cart.kv_swa,
            cs: cart.cs,
            toks: cart.toks,
            bytes,
            last_used: tick,
            pinned_anchor,
            summary: None,
            far_v_u3: None,
        }
    }

    fn kv_full_src(&self) -> KvFullSrc<'_> {
        match &self.kv_full {
            CachedKvFull::Pageable(v) => KvFullSrc::Pageable(v),
            CachedKvFull::Registered(r) => KvFullSrc::Pageable(r.as_slice()),
            CachedKvFull::Pinned(p) => KvFullSrc::Pinned(p),
        }
    }

    fn kv_full_slice(&self) -> &[u8] {
        match &self.kv_full {
            CachedKvFull::Pageable(v) => v,
            CachedKvFull::Registered(r) => r.as_slice(),
            CachedKvFull::Pinned(p) => p.as_slice(),
        }
    }

    /// Ensure this chunk's `kv_full` has a zero-copy GPU-accessible PCIe device pointer.
    fn ensure_gpu_mapped(&mut self, eng: &Engine) -> u64 {
        match &self.kv_full {
            CachedKvFull::Pinned(p) => p.dev_ptr,
            CachedKvFull::Registered(r) => r.dev_ptr,
            CachedKvFull::Pageable(_) => {
                let old = std::mem::replace(&mut self.kv_full, CachedKvFull::Pageable(Vec::new()));
                if let CachedKvFull::Pageable(vec) = old {
                    let reg = eng.gpu.register_host_vec(vec);
                    let dp = reg.dev_ptr;
                    self.kv_full = CachedKvFull::Registered(reg);
                    dp
                } else {
                    0
                }
            }
        }
    }

    /// Ensure this chunk has its compact precomputed `KvPageWht2` summary cached in pinned host RAM.
    fn ensure_summary(&mut self, eng: &Engine) -> f64 {
        let cfg = eng.sparse_config();
        let valid = self.summary.as_ref().is_some_and(|s| {
            s.page_toks == cfg.page_toks
                && s.leaders == cfg.leaders
                && s.use_centroids == cfg.use_centroids
        });
        if valid {
            return 0.0;
        }
        let t0 = Instant::now();
        let dev_ptr = self.ensure_gpu_mapped(eng);
        let (sk_pinned, mean_pinned) = eng.summarize_host_chunk_wht2(
            dev_ptr,
            self.header.n_tokens as usize,
            cfg.page_toks,
            cfg.leaders,
            cfg.use_centroids,
        );
        self.summary = Some(ChunkSummaryCache {
            page_toks: cfg.page_toks,
            leaders: cfg.leaders,
            use_centroids: cfg.use_centroids,
            sk_pinned,
            mean_pinned,
        });
        t0.elapsed().as_secs_f64() * 1e3
    }

    /// Ensure this chunk has its asymmetric 3-bit planar far-V buffer (`50 B/vec`) packed & pinned.
    fn ensure_far_v_u3(&mut self, eng: &Engine) -> (u64, f64) {
        if let Some(ref buf) = self.far_v_u3 {
            return (buf.dev_ptr, 0.0);
        }
        let t0 = Instant::now();
        let n_full = self.header.n_full as usize;
        let n_tokens = self.header.n_tokens as usize;
        let n_pages = n_tokens.div_ceil(128).max(1);
        let bytes = n_full * NKV * n_pages * FAR_V_U3_PAGE_BYTES;
        let mut pbuf = eng.gpu.pinned(bytes);
        pack_far_v_u3_pages(self.kv_full_slice(), n_full, n_tokens, pbuf.as_mut_slice());
        let dp = pbuf.dev_ptr;
        self.far_v_u3 = Some(pbuf);
        (dp, t0.elapsed().as_secs_f64() * 1e3)
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MountStats {
    pub chunk_ids: Vec<String>,
    pub vram_hit_kind: &'static str, // "full" | "partial" | "cold" | "slab_hit" | "paged"
    pub vram_reused_chunks: usize,
    pub vram_reused_tok: usize,
    pub dma_chunks: usize,
    pub dma_tok: usize,
    pub dma_bytes: usize,
    pub disk_load_ms: f64,
    pub dma_ms: f64,
    pub summarize_ms: f64,
    pub tail_restore_ms: f64,
    pub total_mount_ms: f64,
    pub ram_hits: usize,
    pub ram_misses: usize,
    pub end_pos: usize,
}

impl MountStats {
    pub fn dma_gib_s(&self) -> f64 {
        if self.dma_ms <= 0.0 || self.dma_bytes == 0 {
            0.0
        } else {
            (self.dma_bytes as f64 / (1u64 << 30) as f64) / (self.dma_ms / 1e3)
        }
    }
}

pub struct RamCartridgePool {
    specs: HashMap<String, ChunkMeta>,
    order: Vec<String>,
    cache: HashMap<String, CachedChunk>,
    ram_used: usize,
    ram_budget: usize,
    pin_ram: bool,
    tick: u64,
    /// Currently resident chunks in `eng.kv_full` right after the position-0 header.
    vram_header_len: usize,
    vram_chunks: Vec<String>,
    vram_chunk_starts: Vec<usize>,
    vram_chunk_ends: Vec<usize>,
    vram_header_key: String,
    // Cumulative stats
    pub total_ram_hits: usize,
    pub total_ram_misses: usize,
    pub total_ram_evictions: usize,
    pub total_vram_full_hits: usize,
    pub total_vram_partial_hits: usize,
    pub total_vram_cold_swaps: usize,
}

impl RamCartridgePool {
    pub fn new(manifest: &CorpusManifest, ram_budget_bytes: usize, pin_ram: bool) -> Self {
        let mut specs = HashMap::new();
        let mut order = Vec::with_capacity(manifest.chunks.len());
        for ch in &manifest.chunks {
            specs.insert(ch.id.clone(), ch.clone());
            order.push(ch.id.clone());
        }
        Self {
            specs,
            order,
            cache: HashMap::new(),
            ram_used: 0,
            ram_budget: ram_budget_bytes,
            pin_ram,
            tick: 0,
            vram_header_len: 0,
            vram_chunks: Vec::new(),
            vram_chunk_starts: Vec::new(),
            vram_chunk_ends: Vec::new(),
            vram_header_key: String::new(),
            total_ram_hits: 0,
            total_ram_misses: 0,
            total_ram_evictions: 0,
            total_vram_full_hits: 0,
            total_vram_partial_hits: 0,
            total_vram_cold_swaps: 0,
        }
    }

    pub fn vram_resident_ids(&self) -> &[String] {
        &self.vram_chunks
    }

    pub fn vram_header_len(&self) -> usize {
        self.vram_header_len
    }

    /// Clear cached VRAM prefix residency metadata after an unprefixed turn (`use_prefix = false`)
    /// resets or overwrites `eng.kv_full`, ensuring the next prefixed turn remounts cleanly even
    /// in non-host-paged Bulk-DMA mode.
    pub fn invalidate_vram(&mut self) {
        self.vram_header_len = 0;
        self.vram_chunks.clear();
        self.vram_chunk_starts.clear();
        self.vram_chunk_ends.clear();
        self.vram_header_key.clear();
    }

    pub fn ram_used_bytes(&self) -> usize {
        self.ram_used
    }

    pub fn ram_cached_count(&self) -> usize {
        self.cache.len()
    }

    /// Preload chunks from disk/S3 into CPU RAM up to `ram_budget` (pinned anchors first),
    /// using parallel 8-thread NVMe reads so 100+ chunks (~143 GiB) load at ~3-4 GiB/s.
    pub fn preload(&mut self, eng: &Engine) -> Result<(usize, f64), String> {
        let t0 = Instant::now();
        let mut ids = self.order.clone();
        ids.sort_by_key(|id| !self.specs[id].pinned);

        // Determine which chunks fit inside `ram_budget`
        let mut plan: Vec<ChunkMeta> = Vec::new();
        let mut planned_bytes = self.ram_used;
        for id in ids {
            if self.cache.contains_key(&id) {
                continue;
            }
            let spec = self.specs[&id].clone();
            let est = spec.tokens * 8 * 2 * 8 * eng.kv_mode.row_bytes() + (48 << 20);
            if planned_bytes + est > self.ram_budget && !spec.pinned {
                continue;
            }
            planned_bytes += est;
            plan.push(spec);
        }

        let mut loaded = 0usize;
        // Read in parallel batches of 8 files from NVMe to saturate NVMe queue depth!
        for batch in plan.chunks(8) {
            let results: Vec<Result<(String, bool, IkvCartridge), String>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(batch.len());
                for spec in batch {
                    handles.push(s.spawn(move || -> Result<(String, bool, IkvCartridge), String> {
                        let (local, _) = ensure_ikv_local(&spec.ikv_path)?;
                        let cart = IkvCartridge::load(&local)?;
                        Ok((spec.id.clone(), spec.pinned, cart))
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err("preload worker panicked".into())))
                    .collect()
            });
            for res in results {
                let (id, is_pinned, cart) = res?;
                self.tick += 1;
                let entry = CachedChunk::from_cart(cart, eng, self.pin_ram, is_pinned, self.tick);
                self.ram_used += entry.bytes;
                self.cache.insert(id, entry);
                self.total_ram_misses += 1;
                loaded += 1;
            }
        }
        Ok((loaded, t0.elapsed().as_secs_f64() * 1e3))
    }

    /// Precompute compact `KvPageWht2` summary cards (and optional asymmetric 3-bit far-V pages)
    /// ONCE for every chunk currently resident in CPU RAM so query-time swaps do ZERO summarization
    /// and ZERO bulk KV DMA. Returns `(chunks_prepared, total_ms, summary_bytes, u3_bytes)`.
    pub fn precompute_paged_metadata(
        &mut self,
        eng: &Engine,
        far_v_u3: bool,
    ) -> (usize, f64, usize, usize) {
        let t0 = Instant::now();
        let ids: Vec<String> = self
            .order
            .iter()
            .filter(|id| self.cache.contains_key(*id))
            .cloned()
            .collect();
        let mut sum_bytes = 0usize;
        let mut u3_bytes = 0usize;
        for id in &ids {
            let entry = self.cache.get_mut(id).unwrap();
            entry.ensure_summary(eng);
            if let Some(ref s) = entry.summary {
                sum_bytes += s.sk_pinned.len() + s.mean_pinned.as_ref().map(|m| m.len()).unwrap_or(0);
            }
            if far_v_u3 {
                entry.ensure_far_v_u3(eng);
                if let Some(ref u) = entry.far_v_u3 {
                    u3_bytes += u.len();
                }
            }
        }
        (ids.len(), t0.elapsed().as_secs_f64() * 1e3, sum_bytes, u3_bytes)
    }

    /// Tier-2 Host-RAM Paged-KV mount (Stacked Macro-RAG + MFlashKV-Style):
    /// keeps all candidate chunks' full WHT-KV4 tensors in host CPU RAM, mounts ONLY their tiny
    /// precomputed `KvPageWht2` summaries (`~30-140 MiB`) + last-chunk `~1K` local tail into VRAM,
    /// and lets the GPU's in-graph LRU slab cache lazily gather only missed far pages over PCIe!
    #[allow(clippy::too_many_arguments)]
    pub fn mount_chunks_paged(
        &mut self,
        eng: &Engine,
        tk: &Tokenizer,
        header_str: &str,
        chunk_ids: &[String],
        slab_pages: usize,
        far_v_u3: bool,
    ) -> Result<MountStats, String> {
        assert!(!chunk_ids.is_empty(), "mount_chunks_paged requires at least 1 chunk");
        let t_total = Instant::now();

        // 1. Ensure all target chunks are in CPU RAM, GPU-mapped, summarized, and optionally u3-packed
        let mut disk_load_ms = 0.0;
        let mut summarize_ms = 0.0;
        let mut ram_hits = 0usize;
        let mut ram_misses = 0usize;
        let protect: HashSet<String> = chunk_ids.iter().cloned().collect();
        for id in chunk_ids {
            if !self.cache.contains_key(id) {
                let spec = self
                    .specs
                    .get(id)
                    .ok_or_else(|| format!("unknown chunk id '{id}'"))?
                    .clone();
                let t0 = Instant::now();
                let (local, _) = ensure_ikv_local(&spec.ikv_path)?;
                let cart = IkvCartridge::load(&local)?;
                let bytes = cart.total_bytes();
                self.evict_if_needed(bytes, &protect);
                self.tick += 1;
                let entry = CachedChunk::from_cart(cart, eng, self.pin_ram, spec.pinned, self.tick);
                self.ram_used += entry.bytes;
                self.cache.insert(id.clone(), entry);
                disk_load_ms += t0.elapsed().as_secs_f64() * 1e3;
                self.total_ram_misses += 1;
                ram_misses += 1;
            } else {
                self.tick += 1;
                self.cache.get_mut(id).unwrap().last_used = self.tick;
                self.total_ram_hits += 1;
                ram_hits += 1;
            }
            let entry = self.cache.get_mut(id).unwrap();
            entry.ensure_gpu_mapped(eng);
            summarize_ms += entry.ensure_summary(eng);
            if far_v_u3 {
                let (_, u3_ms) = entry.ensure_far_v_u3(eng);
                summarize_ms += u3_ms;
            }
        }

        let cfg = eng.sparse_config();
        let page_toks = cfg.page_toks;
        let first_stripped = self.cache[&chunk_ids[0]].header.bos_stripped > 0;
        let hdr_toks = if first_stripped && !header_str.is_empty() {
            tk.encode(header_str, true)
        } else {
            Vec::new()
        };
        let header_matches = eng.host_paged_active() && self.vram_header_key == header_str;
        let exact_hit = header_matches && self.vram_chunks == chunk_ids;

        // Build per-chunk mount descriptors; last chunk splits off trailing [1024..1151] tok into local_kv
        let n_chunks = chunk_ids.len();
        let mut specs: Vec<HostPagedMountSpec<'_>> = Vec::with_capacity(n_chunks);
        let mut last_tail_start = 0usize;
        for (idx, id) in chunk_ids.iter().enumerate() {
            let entry = &self.cache[id];
            let n_tok = entry.header.n_tokens as usize;
            let n_pages_total = n_tok.div_ceil(page_toks).max(1);
            let is_last = idx + 1 == n_chunks;
            let n_pages_far = if is_last {
                let fp = n_tok.saturating_sub(EXT) / page_toks;
                last_tail_start = fp * page_toks;
                fp
            } else {
                n_pages_total
            };
            let kv_dev_ptr = match &entry.kv_full {
                CachedKvFull::Pinned(p) => p.dev_ptr,
                CachedKvFull::Registered(r) => r.dev_ptr,
                CachedKvFull::Pageable(_) => 0,
            };
            let v_u3_dev_ptr = if far_v_u3 {
                entry.far_v_u3.as_ref().map(|b| b.dev_ptr).unwrap_or(0)
            } else {
                0
            };
            let sum = entry.summary.as_ref().expect("summary prepared");
            specs.push(HostPagedMountSpec {
                kv_dev_ptr,
                v_u3_dev_ptr,
                n_tokens: n_tok,
                n_pages_total,
                n_pages_far,
                sk_pinned: &sum.sk_pinned,
                mean_pinned: sum.mean_pinned.as_ref(),
            });
        }

        let last_entry = &self.cache[chunk_ids.last().unwrap()];
        let (end_pos, summary_dma_ms, summary_dma_bytes, tail_restore_ms, slab_reused) = eng
            .mount_host_paged_chunks(
                &specs,
                &hdr_toks,
                !header_matches,
                last_entry.kv_full_src(),
                last_entry.header.n_tokens as usize,
                last_tail_start,
                last_entry.header.swa_len as usize,
                &last_entry.kv_swa,
                &last_entry.cs,
                slab_pages,
                far_v_u3,
                exact_hit,
            )?;

        let total_tok: usize = chunk_ids
            .iter()
            .map(|id| self.cache[id].header.n_tokens as usize)
            .sum();
        let vram_hit_kind = if slab_reused {
            self.total_vram_full_hits += 1;
            "slab_hit"
        } else {
            self.total_vram_cold_swaps += 1;
            "paged"
        };

        self.vram_header_len = hdr_toks.len();
        self.vram_header_key = header_str.to_string();
        self.vram_chunks = chunk_ids.to_vec();
        self.vram_chunk_starts.clear();
        self.vram_chunk_ends.clear();

        Ok(MountStats {
            chunk_ids: chunk_ids.to_vec(),
            vram_hit_kind,
            vram_reused_chunks: if slab_reused { n_chunks } else { 0 },
            vram_reused_tok: if slab_reused { total_tok } else { 0 },
            dma_chunks: if slab_reused { 0 } else { n_chunks },
            dma_tok: if slab_reused { 0 } else { total_tok },
            dma_bytes: summary_dma_bytes,
            disk_load_ms,
            dma_ms: summary_dma_ms,
            summarize_ms,
            tail_restore_ms,
            total_mount_ms: t_total.elapsed().as_secs_f64() * 1e3,
            ram_hits,
            ram_misses,
            end_pos,
        })
    }

    fn evict_if_needed(&mut self, need_bytes: usize, protect: &HashSet<String>) {
        while self.ram_used + need_bytes > self.ram_budget {
            let victim = self
                .cache
                .iter()
                .filter(|(id, c)| !c.pinned_anchor && !protect.contains(*id))
                .min_by_key(|(_, c)| c.last_used)
                .map(|(id, _)| id.clone());
            let Some(vid) = victim else { break };
            if let Some(old) = self.cache.remove(&vid) {
                self.ram_used = self.ram_used.saturating_sub(old.bytes);
                self.total_ram_evictions += 1;
            }
        }
    }

    #[allow(dead_code)]
    fn ensure_in_ram(&mut self, id: &str, eng: &Engine) -> Result<(bool, f64), String> {
        self.tick += 1;
        if let Some(entry) = self.cache.get_mut(id) {
            entry.last_used = self.tick;
            self.total_ram_hits += 1;
            return Ok((true, 0.0));
        }
        let spec = self
            .specs
            .get(id)
            .ok_or_else(|| format!("unknown chunk id '{id}'"))?
            .clone();
        let t0 = Instant::now();
        let (local, _) = ensure_ikv_local(&spec.ikv_path)?;
        let cart = IkvCartridge::load(&local)?;
        let bytes = cart.total_bytes();
        let mut protect = HashSet::new();
        protect.insert(id.to_string());
        self.evict_if_needed(bytes, &protect);
        let entry = CachedChunk::from_cart(cart, eng, self.pin_ram, spec.pinned, self.tick);
        self.ram_used += entry.bytes;
        self.cache.insert(id.to_string(), entry);
        self.total_ram_misses += 1;
        Ok((false, t0.elapsed().as_secs_f64() * 1e3))
    }

    /// Hot-load `chunk_ids` from CPU RAM into GPU VRAM (`eng.kv_full`), reusing any
    /// matching prefix already sitting in VRAM with ZERO DMA and ZERO re-summarization!
    pub fn mount_chunks(
        &mut self,
        eng: &Engine,
        tk: &Tokenizer,
        header_str: &str,
        chunk_ids: &[String],
    ) -> Result<MountStats, String> {
        assert!(!chunk_ids.is_empty(), "mount_chunks requires at least 1 chunk");
        let t_total = Instant::now();

        // 1. Ensure all target chunks are resident in CPU RAM (protecting the whole target set from evicting each other!)
        let mut disk_load_ms = 0.0;
        let mut ram_hits = 0usize;
        let mut ram_misses = 0usize;
        let protect: HashSet<String> = chunk_ids.iter().cloned().collect();
        for id in chunk_ids {
            if self.cache.contains_key(id) {
                self.tick += 1;
                self.cache.get_mut(id).unwrap().last_used = self.tick;
                self.total_ram_hits += 1;
                ram_hits += 1;
            } else {
                let spec = self
                    .specs
                    .get(id)
                    .ok_or_else(|| format!("unknown chunk id '{id}'"))?
                    .clone();
                let t0 = Instant::now();
                let (local, _) = ensure_ikv_local(&spec.ikv_path)?;
                let cart = IkvCartridge::load(&local)?;
                let bytes = cart.total_bytes();
                self.evict_if_needed(bytes, &protect);
                self.tick += 1;
                let entry = CachedChunk::from_cart(cart, eng, self.pin_ram, spec.pinned, self.tick);
                self.ram_used += entry.bytes;
                self.cache.insert(id.clone(), entry);
                disk_load_ms += t0.elapsed().as_secs_f64() * 1e3;
                self.total_ram_misses += 1;
                ram_misses += 1;
            }
        }

        // 2. Compute common prefix already resident in GPU VRAM
        let header_matches = !self.vram_chunks.is_empty() && self.vram_header_key == header_str;
        let mut common = 0usize;
        if header_matches {
            while common < self.vram_chunks.len()
                && common < chunk_ids.len()
                && self.vram_chunks[common] == chunk_ids[common]
            {
                common += 1;
            }
        }

        let first_stripped = self.cache[&chunk_ids[0]].header.bos_stripped > 0;
        let page_toks = eng.sparse_config().page_toks.max(1);

        // Compute total needed tokens so `kv_full` grows at most ONCE (zero mid-batch k_kv_grow!).
        let hdr_toks = if first_stripped && !header_str.is_empty() {
            tk.encode(header_str, true)
        } else {
            Vec::new()
        };
        let total_chunk_toks: usize = chunk_ids
            .iter()
            .map(|id| self.cache[id].header.n_tokens as usize)
            .sum();
        let total_need = hdr_toks.len() + total_chunk_toks + 2048;
        if eng.kv_capacity() < total_need {
            // Growing kv_full preserves existing rows if reserve() is called, or fresh if cold
            if common == 0 {
                eng.reserve_fresh(total_need.min(eng.max_ctx), false);
            } else {
                eng.reserve(total_need.min(eng.max_ctx), false);
            }
        }

        let mut tail_restore_ms = 0.0;
        let mut dma_tok = 0usize;
        let mut dma_bytes = 0usize;
        let vram_reused_tok: usize;
        let vram_hit_kind: &'static str;

        if common == chunk_ids.len() && common == self.vram_chunks.len() {
            // === 100% VRAM HIT: 0 bytes of kv_full DMA! Just restore tail SWA + cs ===
            vram_hit_kind = "full";
            self.total_vram_full_hits += 1;
            let end_pos = *self.vram_chunk_ends.last().unwrap();
            let last_p0 = *self.vram_chunk_starts.last().unwrap();
            vram_reused_tok = end_pos - self.vram_header_len;

            let t_tail = Instant::now();
            let last = &self.cache[chunk_ids.last().unwrap()];
            eng.restore_swa_tail_from_ikv(
                last_p0,
                end_pos,
                last.header.swa_len as usize,
                &last.kv_swa,
                &last.cs,
            );
            tail_restore_ms = t_tail.elapsed().as_secs_f64() * 1e3;

            let t_sum = Instant::now();
            eng.truncate_sparse_pages(end_pos / page_toks);
            eng.summarize_up_to(end_pos);
            eng.gpu.sync();
            let summarize_ms = t_sum.elapsed().as_secs_f64() * 1e3;

            return Ok(MountStats {
                chunk_ids: chunk_ids.to_vec(),
                vram_hit_kind,
                vram_reused_chunks: common,
                vram_reused_tok,
                dma_chunks: 0,
                dma_tok: 0,
                dma_bytes: 0,
                disk_load_ms,
                dma_ms: 0.0,
                summarize_ms,
                tail_restore_ms,
                total_mount_ms: t_total.elapsed().as_secs_f64() * 1e3,
                ram_hits,
                ram_misses,
                end_pos,
            });
        }

        // === Partial Hit or Cold Swap ===
        let mut p0: usize;
        let mut new_starts: Vec<usize>;
        let mut new_ends: Vec<usize>;
        if common == 0 {
            vram_hit_kind = "cold";
            self.total_vram_cold_swaps += 1;
            vram_reused_tok = 0;
            eng.reset();
            p0 = 0;
            if !hdr_toks.is_empty() {
                eng.set_tokens(0, &hdr_toks);
                eng.ensure_batch(hdr_toks.len().min(eng.chunk));
                eng.encode_prefill(0, hdr_toks.len(), false, false);
                eng.gpu.sync();
                p0 = hdr_toks.len();
            }
            self.vram_header_len = p0;
            self.vram_header_key = header_str.to_string();
            new_starts = Vec::with_capacity(chunk_ids.len());
            new_ends = Vec::with_capacity(chunk_ids.len());
        } else {
            vram_hit_kind = "partial";
            self.total_vram_partial_hits += 1;
            p0 = self.vram_chunk_ends[common - 1];
            vram_reused_tok = p0 - self.vram_header_len;
            new_starts = self.vram_chunk_starts[..common].to_vec();
            new_ends = self.vram_chunk_ends[..common].to_vec();
            eng.truncate_sparse_pages(p0 / page_toks);
        }

        // DMA only chunks [common .. chunk_ids.len()) directly from CPU RAM -> VRAM!
        let n_tot_chunks = chunk_ids.len();
        let t_dma = Instant::now();
        for (idx, id) in chunk_ids.iter().enumerate().skip(common) {
            let is_last = idx + 1 == n_tot_chunks;
            let entry = &self.cache[id];
            let n_tok = entry.header.n_tokens as usize;
            let start = p0;
            p0 = eng.mount_ikv_direct_at(
                start,
                &entry.header,
                entry.kv_full_src(),
                &entry.kv_swa,
                &entry.cs,
                &entry.toks,
                0,
                n_tok,
                is_last,
                true, // defer sparse summarization until after full DMA batch!
            )?;
            new_starts.push(start);
            new_ends.push(p0);
            dma_tok += n_tok;
            dma_bytes += entry.header.kv_full_bytes as usize;
        }
        let dma_ms = t_dma.elapsed().as_secs_f64() * 1e3;

        // If target was a strict prefix of previous VRAM chunks (common == chunk_ids.len() < vram_chunks.len()),
        // restore the new last chunk's SWA tail + cs!
        if common == n_tot_chunks {
            let t_tail = Instant::now();
            let last = &self.cache[chunk_ids.last().unwrap()];
            let last_p0 = *new_starts.last().unwrap();
            eng.restore_swa_tail_from_ikv(
                last_p0,
                p0,
                last.header.swa_len as usize,
                &last.kv_swa,
                &last.cs,
            );
            tail_restore_ms = t_tail.elapsed().as_secs_f64() * 1e3;
        }

        // Summarize ONLY newly mounted pages into Split-SoA KvPageWht2!
        let t_sum = Instant::now();
        if eng.sparse_config().enabled {
            eng.summarize_up_to(p0);
            eng.gpu.sync();
        }
        let summarize_ms = t_sum.elapsed().as_secs_f64() * 1e3;

        self.vram_chunks = chunk_ids.to_vec();
        self.vram_chunk_starts = new_starts;
        self.vram_chunk_ends = new_ends;

        Ok(MountStats {
            chunk_ids: chunk_ids.to_vec(),
            vram_hit_kind,
            vram_reused_chunks: common,
            vram_reused_tok,
            dma_chunks: n_tot_chunks - common,
            dma_tok,
            dma_bytes,
            disk_load_ms,
            dma_ms,
            summarize_ms,
            tail_restore_ms,
            total_mount_ms: t_total.elapsed().as_secs_f64() * 1e3,
            ram_hits,
            ram_misses,
            end_pos: p0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> CorpusManifest {
        let json = r#"{
          "corpus": "inkling-research-graph",
          "chunks": [
            {
              "id": "core_curated",
              "ikv_path": "core_curated.ikv",
              "pinned": true,
              "tokens": 35000,
              "tags": ["quantization", "papers", "github"],
              "notes": [
                {"path": "notes/quantization/turboquant.md", "title": "TurboQuant", "keywords": "3.5 bits per channel 2.5 bits residual one-bit rotation", "links": ["W4404782141"]},
                {"path": "notes/papers/cacheblend.md", "title": "CacheBlend", "keywords": "2405.16444 2.2 3.3 TTFT recomputation passages", "links": []}
              ]
            },
            {
              "id": "expanded_kv_01",
              "ikv_path": "expanded_kv_01.ikv",
              "pinned": false,
              "tokens": 160000,
              "tags": ["expanded", "kv-cache"],
              "notes": [
                {"path": "notes/expanded/W4404782141.md", "title": "A Simple and Effective L2 Norm-Based Strategy for KV Cache Compression", "keywords": "lower L2 norm Llama-2-7b-80k 99% 100% compression", "links": []}
              ]
            },
            {
              "id": "expanded_kv_02",
              "ikv_path": "expanded_kv_02.ikv",
              "pinned": false,
              "tokens": 160000,
              "tags": ["expanded", "singular-vector"],
              "notes": [
                {"path": "notes/expanded/W6910586635.md", "title": "xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction", "keywords": "RULER 88.50 Llama-3.1-8B 25.6 compression", "links": []}
              ]
            },
            {
              "id": "web_01",
              "ikv_path": "web_01.ikv",
              "pinned": false,
              "tokens": 160000,
              "tags": ["web", "hardware"],
              "notes": [
                {"path": "notes/web/l40s_specs.md", "title": "NVIDIA L40S Datasheet", "keywords": "Ada Lovelace 48 GiB GDDR6 PCIe Gen4", "links": []}
              ]
            }
          ]
        }"#;
        CorpusManifest::parse(json, Path::new("/tmp")).unwrap()
    }

    #[test]
    fn test_router_exact_id_and_pinned_anchor() {
        let m = sample_manifest();
        let router = ChunkRouter::build(&m);
        let d = router.route(
            "According to notes/expanded/W6910586635.md, what RULER accuracy did xKV achieve?",
            &[],
            250_000,
            1,
        );
        assert_eq!(d.chunk_ids, vec!["core_curated", "expanded_kv_02"]);
        assert_eq!(d.total_tokens, 195_000);
    }

    #[test]
    fn test_router_preserves_vram_prefix_order_for_partial_hit() {
        let m = sample_manifest();
        let router = ChunkRouter::build(&m);
        // Simulate VRAM currently holding [core_curated, expanded_kv_01, expanded_kv_02]
        let vram = vec![
            "core_curated".to_string(),
            "expanded_kv_01".to_string(),
            "expanded_kv_02".to_string(),
        ];
        // Query hits web_01 strongly + expanded_kv_01 via link/text
        let d = router.route(
            "Compare NVIDIA L40S PCIe Gen4 with W4404782141 L2 norm KV cache compression",
            &vram,
            400_000,
            2,
        );
        // expanded_kv_01 was already in VRAM at index 1, so it should precede newly swapped web_01!
        assert_eq!(d.chunk_ids[0], "core_curated");
        assert_eq!(d.chunk_ids[1], "expanded_kv_01");
        assert_eq!(d.chunk_ids[2], "web_01");
    }

    #[test]
    fn test_router_graph_1hop_propagation() {
        let m = sample_manifest();
        let router = ChunkRouter::build(&m);
        // Query mentions only TurboQuant (in core_curated), which links to W4404782141 (in expanded_kv_01)!
        let d = router.route(
            "Explain TurboQuant 3.5 bits residual quantization",
            &[],
            250_000,
            1,
        );
        assert_eq!(d.chunk_ids, vec!["core_curated", "expanded_kv_01"]);
    }

    #[test]
    fn test_router_anchor_only_when_explicit_md_in_pinned() {
        let m = sample_manifest();
        let router = ChunkRouter::build(&m);
        let d = router.route(
            "According to notes/papers/cacheblend.md, what TTFT improvement is reported?",
            &[],
            250_000,
            1,
        );
        assert_eq!(d.chunk_ids, vec!["core_curated"]);
    }

    #[test]
    fn test_f16_roundtrip_and_far_v_u3_bit_exact_expansion() {
        for &v in &[0.0f32, 1e-4, 0.015625, 0.25, 1.0, 3.5, 12.75, 100.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            let tol = (v * 1e-3).max(1e-6);
            assert!((back - v).abs() <= tol, "f16 roundtrip failed for {v}: got {back}");
        }

        // Build a realistic 128-dim Gaussian-like WHT-KV4 vector (`68 B`)
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u0 = ((rng >> 40) as f32) / 16777216.0;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = ((rng >> 40) as f32) / 16777216.0;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((rng >> 40) as f32) / 16777216.0;
            (u0 + u1 + u2 - 1.5) * 2.0
        };
        let mut orig = [0.0f32; 128];
        let mut mx = 0.0f32;
        for x in &mut orig {
            *x = next_f();
            mx = mx.max(x.abs());
        }
        let sc_in = mx / 7.0;
        let mut kv4_in = [0u8; 68];
        let mut orig_kv4 = [0.0f32; 128];
        for w in 0..16 {
            let mut word = 0u32;
            for j in 0..8 {
                let d = w * 8 + j;
                let q = (orig[d] / sc_in).round().clamp(-7.0, 7.0) as i32;
                orig_kv4[d] = q as f32 * sc_in;
                word |= ((q + 8) as u32 & 0xF) << (j * 4);
            }
            kv4_in[w * 4..(w + 1) * 4].copy_from_slice(&word.to_le_bytes());
        }
        kv4_in[64..68].copy_from_slice(&sc_in.to_le_bytes());

        // Pack into 3-bit far-V, then simulate the exact CUDA k_slab_gather_wht4 unpacker!
        let (cw, sc_h) = pack_kv4_vec_to_u3(&kv4_in);
        let scale = f16_to_f32(sc_h);
        let sc4 = scale * 0.5f32;
        let mut expanded = [0.0f32; 128];
        for g4 in 0..4 {
            let ws = [cw[g4 * 3], cw[g4 * 3 + 1], cw[g4 * 3 + 2]];
            for r in 0..4 {
                for j in 0..8 {
                    let d_loc = r * 8 + j;
                    let b = d_loc * 3;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let mut q = (ws[wi] >> bo) & 7;
                    if bo > 29 {
                        q |= (ws[wi + 1] << (32 - bo)) & 7;
                    }
                    let nib = (q << 1) | 1;
                    let via_kv4 = (nib as i32 - 8) as f32 * sc4;
                    let direct_u3 = (q as f32 - 3.5) * scale;
                    // Bit-exact algebraic equivalence: (2*q+1 - 8) * (scale/2) == (q - 3.5) * scale
                    assert!((via_kv4 - direct_u3).abs() < 1e-6);
                    expanded[g4 * 32 + d_loc] = via_kv4;
                }
            }
        }
        // Check cosine similarity between WHT-KV4 and 3-bit far-V (> 0.985 expected on Gaussian WHT!)
        let dot: f32 = orig_kv4.iter().zip(expanded.iter()).map(|(a, b)| a * b).sum();
        let n0: f32 = orig_kv4.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n1: f32 = expanded.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (n0 * n1);
        assert!(cos > 0.985, "expected far-V u3 cosine > 0.985, got {cos:.4}");
    }

    #[test]
    fn test_pool_invalidate_vram_clears_header_and_chunks() {
        let m = sample_manifest();
        let mut pool = RamCartridgePool::new(&m, 1 << 30, false);
        pool.vram_header_len = 16;
        pool.vram_header_key = "hdr".into();
        pool.vram_chunks = vec!["core_curated".into()];
        pool.vram_chunk_starts = vec![16];
        pool.vram_chunk_ends = vec![35016];

        assert_eq!(pool.vram_header_len(), 16);
        assert_eq!(pool.vram_resident_ids(), &["core_curated".to_string()]);

        pool.invalidate_vram();
        assert_eq!(pool.vram_header_len(), 0);
        assert!(pool.vram_resident_ids().is_empty());
        assert!(pool.vram_header_key.is_empty());
        assert!(pool.vram_chunk_starts.is_empty());
        assert!(pool.vram_chunk_ends.is_empty());
    }
}
