// SPDX-License-Identifier: Apache-2.0
//! Thin C ABI over the Hugging Face tokenizer of openai/privacy-filter
//! (o200k_base exported by transformers' TikTokenConverter). Adapted from
//! mecattaf/hy-memory-gufo-extension src/hymemory/tokenizer-rs (Apache-2.0):
//! the chat-template half is removed; encoding never adds special tokens and
//! each id's raw bytes are exposed so the host can compute byte and
//! character offsets exactly as the reference runtime does from tiktoken's
//! decode_single_token_bytes.
use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use tokenizers::Tokenizer;

#[repr(C)]
pub struct PfBytes { pub data: *mut u8, pub len: usize, pub capacity: usize }
#[repr(C)]
pub struct PfIds { pub data: *mut i32, pub len: usize, pub capacity: usize }
pub struct PfTokenizer {
    tokenizer: Tokenizer,
    vocab_size: u32,
    added: HashSet<u32>,
    byte_decoder: HashMap<char, u8>,
}
fn bytes(mut v: Vec<u8>) -> PfBytes {
    let b = PfBytes { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity() };
    std::mem::forget(v);
    b
}
fn ids(mut v: Vec<i32>) -> PfIds {
    let b = PfIds { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity() };
    std::mem::forget(v);
    b
}
unsafe fn input<'a>(p: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 { return Ok(""); }
    if p.is_null() { return Err("null input".into()); }
    std::str::from_utf8(std::slice::from_raw_parts(p, len)).map_err(|e| e.to_string())
}
unsafe fn handle<'a>(p: *const PfTokenizer) -> Result<&'a PfTokenizer, String> {
    p.as_ref().ok_or_else(|| "null tokenizer".into())
}
unsafe fn run(error: *mut PfBytes, f: impl FnOnce() -> Result<(), String>) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(f));
    let message = match result {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => "panic in native tokenizer".into(),
    };
    if !error.is_null() { *error = bytes(message.into_bytes()); }
    -1
}
// Matches tokenizers 0.23.1 pre_tokenizers/byte_level.rs bytes_char() exactly.
fn byte_decoder() -> HashMap<char, u8> {
    let visible = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut extra = 0;
    (0..=255).map(|b| {
        let cp = if visible(b) { b } else { let cp = 256 + extra; extra += 1; cp };
        (char::from_u32(cp).unwrap(), b as u8)
    }).collect()
}

#[no_mangle]
pub unsafe extern "C" fn pf_tokenizer_open(p: *const u8, len: usize, error: *mut PfBytes) -> *mut PfTokenizer {
    let mut result = ptr::null_mut();
    run(error, || {
        let root = Path::new(input(p, len)?);
        let mut tokenizer = Tokenizer::from_file(root.join("tokenizer.json")).map_err(|e| e.to_string())?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
        let vocab_size = tokenizer.get_vocab(true).values().copied().max().ok_or("empty vocabulary")?.checked_add(1).ok_or("vocabulary overflow")?;
        if vocab_size > i32::MAX as u32 { return Err("vocabulary exceeds int32".into()); }
        let added = tokenizer.get_added_tokens_decoder().keys().copied().collect();
        result = Box::into_raw(Box::new(PfTokenizer { tokenizer, vocab_size, added, byte_decoder: byte_decoder() }));
        Ok(())
    });
    result
}
#[no_mangle]
pub unsafe extern "C" fn pf_tokenizer_close(p: *mut PfTokenizer) { if !p.is_null() { drop(Box::from_raw(p)); } }
#[no_mangle]
pub unsafe extern "C" fn pf_bytes_free(b: PfBytes) { if !b.data.is_null() { drop(Vec::from_raw_parts(b.data, b.len, b.capacity)); } }
#[no_mangle]
pub unsafe extern "C" fn pf_ids_free(b: PfIds) { if !b.data.is_null() { drop(Vec::from_raw_parts(b.data, b.len, b.capacity)); } }
/// Encodes without adding special tokens; special-token text in the input is
/// matched as the special token (tiktoken allowed_special="all").
#[no_mangle]
pub unsafe extern "C" fn pf_tokenizer_encode(p: *const PfTokenizer, text: *const u8, len: usize, out: *mut PfIds, error: *mut PfBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null output".into()); }
        let t = handle(p)?;
        let encoding = t.tokenizer.encode(input(text, len)?, false).map_err(|e| e.to_string())?;
        *out = ids(encoding.get_ids().iter().map(|id| *id as i32).collect());
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn pf_tokenizer_vocab_size(p: *const PfTokenizer) -> u32 { p.as_ref().map_or(0, |t| t.vocab_size) }
/// The raw bytes of one token: added tokens as their UTF-8 content, others
/// through the ByteLevel alphabet. Ids without a token give no bytes.
#[no_mangle]
pub unsafe extern "C" fn pf_tokenizer_piece(p: *const PfTokenizer, id: u32, out: *mut PfBytes, error: *mut PfBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null piece output".into()); }
        let t = handle(p)?;
        if id >= t.vocab_size { return Err("piece id out of range".into()); }
        let token = t.tokenizer.id_to_token(id).unwrap_or_default();
        let piece = if t.added.contains(&id) { token.into_bytes() } else {
            token.chars().map(|c| t.byte_decoder.get(&c).copied().ok_or_else(|| format!("base token {id} is not ByteLevel"))).collect::<Result<Vec<u8>, _>>()?
        };
        *out = bytes(piece);
        Ok(())
    })
}
