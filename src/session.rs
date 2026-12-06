//! Generation session: owns context position, chunked WMMA prefill,
//! decode loop (with optional LoopCD), and UTF-8 / thinking renderer.
//! Ported from Eriskii/erisinky (GPL-3.0-or-later).

use crate::engine::Engine;
use crate::sampler::{apply_loopcd, Sampler};
use crate::tokenizer::Tokenizer;
use std::time::{Duration, Instant};

pub struct Session<'a> {
    pub eng: &'a Engine,
    pub tk: &'a Tokenizer,
    pub n_past: usize,
    pending: Option<u32>,
    pub stats: Stats,
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub prompt_time: Duration,
    pub mounted_tokens: usize,
    pub mount_time: Duration,
    pub gen_tokens: usize,
    pub gen_time: Duration,
    pub peak_scratch: usize,
}

impl<'a> Session<'a> {
    pub fn new(eng: &'a Engine, tk: &'a Tokenizer) -> Session<'a> {
        eng.reset();
        Session {
            eng,
            tk,
            n_past: 0,
            pending: None,
            stats: Stats::default(),
        }
    }

    /// Create a session starting right after an already-mounted VRAM KV prefix (without
    /// resetting `cs` or `sparse_sum`, preserving 0-ms VRAM prefix cache hits).
    pub fn from_mounted(eng: &'a Engine, tk: &'a Tokenizer, n_past: usize) -> Session<'a> {
        Session {
            eng,
            tk,
            n_past,
            pending: None,
            stats: Stats::default(),
        }
    }

    pub fn ctx_left(&self) -> usize {
        self.eng.max_ctx.saturating_sub(self.n_past + 1)
    }

    /// Mount or blind-stitch a slice of an `.ikv` cartridge at `self.n_past`.
    /// - Whole-file or EOF slice (`slice_end == n_tokens`): zero prefill (restores SWA tail + CS if `mount_tail`).
    /// - Mid-file slice (`slice_end < n_tokens`): hybrid mount (`kv_full[slice_start..end-1024)` zero-prefill +
    ///   prefill only the last `min(1024, len)` tokens to rebuild SWA/CS!).
    pub fn mount_ikv_slice(
        &mut self,
        cart: &crate::ikv::IkvCartridge,
        slice_start: usize,
        slice_end: usize,
        mount_tail: bool,
    ) -> Result<usize, String> {
        let t0 = Instant::now();
        let n_tot = cart.header.n_tokens as usize;
        if slice_end < n_tot && mount_tail {
            // Hybrid mid-file slice: zero-prefill prefix + rebuild final SWA window (<= 1024 tok)
            let len = slice_end.saturating_sub(slice_start);
            let tail = len.min(crate::engine::EXT);
            let split = slice_end - tail;
            if split > slice_start {
                let np = self.eng.mount_ikv_at(self.n_past, cart, slice_start, split, false)?;
                self.stats.mounted_tokens += split - slice_start;
                self.n_past = np;
            }
            self.stats.mount_time += t0.elapsed();
            if tail > 0 {
                let _ = self.prefill(&cart.toks[split..slice_end]);
            }
            Ok(self.n_past)
        } else {
            let np = self.eng.mount_ikv_at(self.n_past, cart, slice_start, slice_end, mount_tail)?;
            let mounted = np - self.n_past;
            self.n_past = np;
            self.stats.mounted_tokens += mounted;
            self.stats.mount_time += t0.elapsed();
            Ok(np)
        }
    }

    pub fn prefill(&mut self, toks: &[u32]) -> u32 {
        let mut all: Vec<u32> = self.pending.take().into_iter().collect();
        all.extend_from_slice(toks);
        assert!(!all.is_empty());
        assert!(
            self.n_past + all.len() < self.eng.max_ctx,
            "context full ({} tokens)",
            self.eng.max_ctx
        );
        let t0 = Instant::now();
        self.eng.set_tokens(self.n_past, &all);
        let end = self.n_past + all.len();
        if self.n_past == 0 {
            self.eng.reserve_fresh(end + 1, true);
        } else {
            self.eng.reserve(end + 1, true);
        }
        self.eng.ensure_batch(all.len().min(self.eng.chunk));
        self.stats.peak_scratch = self.stats.peak_scratch.max(self.eng.mem().1);

        let mut p0 = self.n_past;
        while p0 < end {
            let t = (end - p0).min(self.eng.chunk);
            self.eng.encode_prefill(p0, t, p0 + t == end, true);
            p0 += t;
        }
        self.eng.gpu.sync();
        self.n_past = end;
        self.stats.prompt_tokens += all.len();
        self.stats.prompt_time += t0.elapsed();
        self.eng.token_at(end)
    }

    pub fn generate(
        &mut self,
        first: u32,
        max: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> usize {
        let t0 = Instant::now();
        let eng = self.eng;
        let eos = self.tk.eos;
        eng.release_batch();

        if max == 0 {
            return 0;
        }

        let lcd = eng.loopcd.get();
        let mut blend_buf = Vec::new();
        let is_greedy = sampler.greedy();

        // Note: prefill does not populate logits_early; first token uses standard logits
        let mut tok = if is_greedy {
            first
        } else {
            let zf = eng.fetch_logits();
            sampler.sample(&zf)
        };
        let mut n = 1usize;
        let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;

        if stop {
            self.pending = Some(tok);
        } else {
            let gpu_greedy = is_greedy && !(lcd.enabled() && lcd.adaptive);
            while !stop {
                // In gpu_greedy mode, k_argmax2 already wrote `tok` to toks[self.n_past] on GPU,
                // avoiding an extra host-to-device upload + stream sync every token.
                if !gpu_greedy {
                    eng.set_tokens(self.n_past, &[tok]);
                }
                eng.reserve(self.n_past + 2, true);
                eng.encode_step(self.n_past, true, gpu_greedy);
                if gpu_greedy {
                    // token_at() syncs the stream and reads back 4 bytes from pinned host mem
                    tok = eng.token_at(self.n_past + 1);
                } else {
                    eng.gpu.sync();
                    let zf = eng.fetch_logits();
                    tok = if lcd.enabled() {
                        let ze = eng.fetch_logits_early();
                        apply_loopcd(&zf, &ze, lcd.omega, lcd.adaptive, &mut blend_buf);
                        sampler.sample(&blend_buf)
                    } else {
                        sampler.sample(&zf)
                    };
                }
                self.n_past += 1;
                n += 1;
                stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
            }
            self.pending = Some(tok);
        }

        self.stats.gen_tokens += n;
        self.stats.gen_time += t0.elapsed();
        n
    }
}

/// Streams model output: hides protocol tokens, dims reasoning, emits valid UTF-8 only.
pub struct Renderer {
    buf: Vec<u8>,
    pub thinking: bool,
    pub show_thinking: bool,
    pub raw: bool,
    think_note: bool,
}

impl Renderer {
    pub fn new(show_thinking: bool, raw: bool) -> Renderer {
        Renderer {
            buf: Vec::new(),
            thinking: false,
            show_thinking,
            raw,
            think_note: false,
        }
    }

    pub fn push(&mut self, tk: &Tokenizer, t: u32, out: &mut impl std::io::Write) {
        if self.raw {
            self.emit(&tk.decode_bytes(t), out);
            return;
        }
        if tk.is_special(t) {
            let s = String::from_utf8_lossy(&tk.decode_bytes(t)).to_string();
            match s.as_str() {
                "<|content_thinking|>" => {
                    self.thinking = true;
                    if self.show_thinking {
                        let _ = write!(out, "\x1b[2m");
                    } else if !self.think_note {
                        let _ = write!(out, "\x1b[2m(thinking...)\x1b[0m ");
                        self.think_note = true;
                    }
                }
                "<|content_text|>" => {
                    self.thinking = false;
                }
                "<|end_message|>" => {
                    if self.thinking && self.show_thinking {
                        let _ = write!(out, "\x1b[0m\n\n");
                    }
                    self.thinking = false;
                }
                "<|message_model|>" | "<|content_model_end_sampling|>" => {}
                _ => {
                    let _ = write!(out, "{s}");
                }
            }
            let _ = out.flush();
            return;
        }
        if self.thinking && !self.show_thinking {
            return;
        }
        self.emit(&tk.decode_bytes(t), out);
    }

    fn emit(&mut self, bytes: &[u8], out: &mut impl std::io::Write) {
        self.buf.extend_from_slice(bytes);
        let mut wrote = false;
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(_) => {
                    if !self.buf.is_empty() {
                        let _ = out.write_all(&self.buf);
                        self.buf.clear();
                        wrote = true;
                    }
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        let _ = out.write_all(&self.buf[..valid]);
                        self.buf.drain(..valid);
                        wrote = true;
                    }
                    match e.error_len() {
                        Some(invalid_len) => {
                            let _ = out.write_all("\u{FFFD}".as_bytes());
                            self.buf.drain(..invalid_len);
                            wrote = true;
                        }
                        None => break, // incomplete trailing UTF-8 sequence; wait for more bytes
                    }
                }
            }
        }
        if wrote {
            let _ = out.flush();
        }
    }

    pub fn end(&mut self, out: &mut impl std::io::Write) {
        if !self.buf.is_empty() {
            let _ = out.write_all("\u{FFFD}".as_bytes());
            self.buf.clear();
        }
        if self.thinking && self.show_thinking {
            let _ = write!(out, "\x1b[0m");
        }
        let _ = out.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_renderer_preserves_valid_text_after_invalid_utf8_byte() {
        // Reproduces F10: lone invalid byte 0x80 followed by valid ASCII must not drop the ASCII.
        let mut r = Renderer::new(true, true);
        let mut out = Vec::new();
        r.emit(&[0x80], &mut out);
        r.emit(b" hello", &mut out);
        r.emit(b" world", &mut out);
        r.end(&mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "\u{FFFD} hello world");
    }

    #[test]
    fn test_renderer_handles_split_multibyte_utf8() {
        let mut r = Renderer::new(true, true);
        let mut out = Vec::new();
        let crab = "🦀".as_bytes();
        r.emit(&crab[..2], &mut out);
        assert!(out.is_empty());
        r.emit(&crab[2..], &mut out);
        r.end(&mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "🦀");
    }
}
