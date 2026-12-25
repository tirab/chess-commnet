#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::{LogOptions, send_logs_to_tracing};

use crate::CommentaryError;
use crate::provider::{CommentaryProvider, strip_think_blocks};
use crate::types::ChatMessage;

static LLAMA_BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();

const CTX_LEN: u32 = 2048;
const BATCH_CAP: usize = 512;

fn global_backend() -> Result<&'static LlamaBackend, CommentaryError> {
    let res = LLAMA_BACKEND.get_or_init(|| {
        send_logs_to_tracing(LogOptions::default());
        LlamaBackend::init().map_err(|e| e.to_string())
    });
    match res {
        Ok(b) => Ok(b),
        Err(e) => Err(CommentaryError::Inference(format!("backend init failed: {e}"))),
    }
}

/// Cumulative KV-cache prefix reuse telemetry for a loaded [`EmbeddedLlm`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvCacheStats {
    pub total_calls: u64,
    pub total_prompt_tokens: u64,
    pub reused_prefix_tokens: u64,
}

/// Returns the longest matching prefix between `cached` and `prompt`, capped at
/// `prompt.len() - 1` so at least the final prompt token is decoded with `logits = true`.
pub(crate) fn compute_kv_reuse_prefix<T: PartialEq>(cached: &[T], prompt: &[T]) -> usize {
    let common = cached
        .iter()
        .zip(prompt.iter())
        .take_while(|(a, b)| a == b)
        .count();
    common.min(prompt.len().saturating_sub(1))
}

struct InferJob {
    messages: Vec<ChatMessage>,
    max_gen: usize,
    temp: f32,
    allow_think: bool,
    cancel_flag: Arc<AtomicBool>,
    reply_tx: mpsc::Sender<Result<String, CommentaryError>>,
}

struct ScoreChoicesJob {
    messages: Vec<ChatMessage>,
    assistant_prefix: String,
    choices: Vec<String>,
    cancel_flag: Arc<AtomicBool>,
    reply_tx: mpsc::Sender<Result<Vec<f32>, CommentaryError>>,
}

enum WorkerRequest {
    Generate(InferJob),
    ScoreChoices(ScoreChoicesJob),
}

struct LlmWorker {
    tx: Mutex<Option<mpsc::Sender<WorkerRequest>>>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for LlmWorker {
    fn drop(&mut self) {
        if let Ok(mut tx_guard) = self.tx.lock() {
            tx_guard.take();
        }
        if let Ok(mut join_guard) = self.join.lock()
            && let Some(handle) = join_guard.take()
        {
            let _ = handle.join();
        }
    }
}

fn is_qwen35(model: &LlamaModel) -> bool {
    model
        .meta_val_str("general.architecture")
        .map(|a| a.eq_ignore_ascii_case("qwen35"))
        .unwrap_or(false)
}

fn format_prompt_with_think(
    model: &LlamaModel,
    display_name: &str,
    messages: &[ChatMessage],
    allow_think: bool,
) -> String {
    let mut prepared = messages.to_vec();
    let qwen35 = is_qwen35(model);
    if !allow_think
        && !qwen35
        && display_name.to_ascii_lowercase().contains("qwen3")
        && let Some(last_user) = prepared.iter_mut().rev().find(|m| m.role == "user")
        && !last_user.content.contains("/no_think")
    {
        last_user.content.push_str("\n/no_think");
    }

    // Qwen3.5's Jinja template has no built-in entry in llama.cpp's legacy
    // `llama_chat_apply_template`, which falls back to plain chatml and drops
    // the thinking-control suffixes. Render it explicitly instead.
    if qwen35 {
        let mut out = String::new();
        for m in &prepared {
            out.push_str("<|im_start|>");
            out.push_str(&m.role);
            out.push('\n');
            out.push_str(&m.content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        if allow_think {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
        return out;
    }

    let mut llama_msgs = Vec::with_capacity(prepared.len());
    for m in &prepared {
        if let Ok(cm) = LlamaChatMessage::new(m.role.clone(), m.content.clone()) {
            llama_msgs.push(cm);
        }
    }
    if !llama_msgs.is_empty() {
        if let Ok(tmpl) = model.chat_template(None)
            && let Ok(rendered) = model.apply_chat_template(&tmpl, &llama_msgs, true)
        {
            return rendered;
        }
        if let Ok(chatml) = LlamaChatTemplate::new("chatml")
            && let Ok(rendered) = model.apply_chat_template(&chatml, &llama_msgs, true)
        {
            return rendered;
        }
    }
    let mut out = String::new();
    for m in &prepared {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn run_worker_job(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    batch: &mut LlamaBatch<'_>,
    cached_tokens: &mut Vec<LlamaToken>,
    display_name: &str,
    stats: &Arc<Mutex<KvCacheStats>>,
    job: &InferJob,
) -> Result<String, CommentaryError> {
    if job.cancel_flag.load(Ordering::Relaxed) {
        return Err(CommentaryError::Cancelled);
    }

    let prompt = format_prompt_with_think(model, display_name, &job.messages, job.allow_think);
    let vocab = model.vocab();
    let mut prompt_tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    if prompt_tokens.is_empty() {
        return Err(CommentaryError::Inference("prompt tokenized to empty".into()));
    }

    let max_gen = job.max_gen.clamp(16, 1024);
    if prompt_tokens.len() > (CTX_LEN as usize - max_gen - 16) {
        let keep = CTX_LEN as usize - max_gen - 16;
        prompt_tokens.drain(..prompt_tokens.len() - keep);
    }

    let mut keep = compute_kv_reuse_prefix(cached_tokens, &prompt_tokens);
    if keep == 0 {
        ctx.clear_kv_cache();
        cached_tokens.clear();
    } else if keep < cached_tokens.len() {
        if ctx.kv_cache_seq_rm(0, Some(keep as u32), None).is_ok() {
            cached_tokens.truncate(keep);
        } else {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            keep = 0;
        }
    }

    if let Ok(mut s) = stats.lock() {
        s.total_calls += 1;
        s.total_prompt_tokens += prompt_tokens.len() as u64;
        s.reused_prefix_tokens += keep as u64;
    }

    let mut n_cur: i32 = keep as i32;
    let total_prompt = prompt_tokens.len();
    for chunk in prompt_tokens[keep..].chunks(BATCH_CAP) {
        if job.cancel_flag.load(Ordering::Relaxed) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Cancelled);
        }
        batch.clear();
        for (idx, &tok) in chunk.iter().enumerate() {
            let global_idx = n_cur as usize + idx;
            let is_last = global_idx + 1 == total_prompt;
            if let Err(e) = batch.add(tok, n_cur + idx as i32, &[0], is_last) {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                return Err(CommentaryError::Inference(format!("batch add: {e}")));
            }
        }
        if let Err(e) = ctx.decode(batch) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Inference(format!("prompt decode: {e}")));
        }
        cached_tokens.extend_from_slice(chunk);
        n_cur += chunk.len() as i32;
    }

    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_nanos() & 0xFFFF_FFFF) as u32)
        .unwrap_or(42);

    let mut sampler = if job.temp <= 0.01 {
        LlamaSampler::chain_simple([
            LlamaSampler::penalties(vocab.n_tokens(), 64, 1.05, 0.0, 0.0),
            LlamaSampler::greedy(),
        ])
    } else {
        LlamaSampler::chain_simple([
            LlamaSampler::penalties(vocab.n_tokens(), 64, 1.10, 0.0, 0.0),
            LlamaSampler::top_p(0.85, 1),
            LlamaSampler::temp(job.temp),
            LlamaSampler::dist(seed),
        ])
    };

    let mut pending_bytes: Vec<u8> = Vec::new();
    let mut raw_full = String::new();
    const ANSWER_RESERVE: usize = 56;
    let think_limit = max_gen.saturating_sub(ANSWER_RESERVE);
    let mut forced_close = false;

    for step in 0..max_gen {
        if job.cancel_flag.load(Ordering::Relaxed) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Cancelled);
        }
        if job.allow_think
            && !forced_close
            && step >= think_limit
            && raw_full.contains("<think>")
            && !raw_full.contains("</think>")
        {
            forced_close = true;
            let close_tokens = vocab.tokenize(b"\n</think>\n", false, true);
            if !close_tokens.is_empty() && n_cur as usize + close_tokens.len() < CTX_LEN as usize {
                batch.clear();
                for (idx, &ctok) in close_tokens.iter().enumerate() {
                    let is_last = idx + 1 == close_tokens.len();
                    if let Err(e) = batch.add(ctok, n_cur + idx as i32, &[0], is_last) {
                        ctx.clear_kv_cache();
                        cached_tokens.clear();
                        return Err(CommentaryError::Inference(format!(
                            "think-close batch add: {e}"
                        )));
                    }
                }
                if let Err(e) = ctx.decode(batch) {
                    ctx.clear_kv_cache();
                    cached_tokens.clear();
                    return Err(CommentaryError::Inference(format!(
                        "think-close decode: {e}"
                    )));
                }
                cached_tokens.extend_from_slice(&close_tokens);
                n_cur += close_tokens.len() as i32;
                pending_bytes.clear();
                raw_full.push_str("\n</think>\n");
                continue;
            }
        }
        if n_cur as u32 >= CTX_LEN {
            break;
        }
        let token = sampler.sample(ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        vocab.token_to_piece_into(token, &mut pending_bytes, false, None);
        let valid_up_to = match std::str::from_utf8(&pending_bytes) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid_up_to > 0 {
            let piece = std::str::from_utf8(&pending_bytes[..valid_up_to])
                .expect("validated UTF-8 prefix")
                .to_string();
            pending_bytes.drain(..valid_up_to);
            raw_full.push_str(&piece);
        }

        batch.clear();
        if let Err(e) = batch.add(token, n_cur, &[0], true) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Inference(format!("token batch add: {e}")));
        }
        if let Err(e) = ctx.decode(batch) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Inference(format!("decode: {e}")));
        }
        cached_tokens.push(token);
        n_cur += 1;
    }

    let cleaned = strip_think_blocks(&raw_full);
    if cleaned.is_empty() {
        return Err(CommentaryError::Inference(
            "embedded model produced empty output".into(),
        ));
    }
    Ok(cleaned)
}

fn softmax_probs(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        vec![1.0 / logits.len() as f32; logits.len()]
    } else {
        exps.into_iter().map(|e| e / sum).collect()
    }
}

fn run_score_choices_job(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    batch: &mut LlamaBatch<'_>,
    cached_tokens: &mut Vec<LlamaToken>,
    display_name: &str,
    stats: &Arc<Mutex<KvCacheStats>>,
    job: &ScoreChoicesJob,
) -> Result<Vec<f32>, CommentaryError> {
    if job.cancel_flag.load(Ordering::Relaxed) {
        return Err(CommentaryError::Cancelled);
    }

    let mut prompt = format_prompt_with_think(model, display_name, &job.messages, false);
    if display_name.to_ascii_lowercase().contains("qwen3") && !prompt.ends_with("</think>\n\n") {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    prompt.push_str(&job.assistant_prefix);

    let vocab = model.vocab();
    let mut prompt_tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    if prompt_tokens.is_empty() {
        return Err(CommentaryError::Inference("prompt tokenized to empty".into()));
    }
    if prompt_tokens.len() > (CTX_LEN as usize - 8) {
        let keep_len = CTX_LEN as usize - 8;
        prompt_tokens.drain(..prompt_tokens.len() - keep_len);
    }

    let mut keep = compute_kv_reuse_prefix(cached_tokens, &prompt_tokens);
    if keep == 0 {
        ctx.clear_kv_cache();
        cached_tokens.clear();
    } else if keep < cached_tokens.len() {
        if ctx.kv_cache_seq_rm(0, Some(keep as u32), None).is_ok() {
            cached_tokens.truncate(keep);
        } else {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            keep = 0;
        }
    }

    if let Ok(mut s) = stats.lock() {
        s.total_calls += 1;
        s.total_prompt_tokens += prompt_tokens.len() as u64;
        s.reused_prefix_tokens += keep as u64;
    }

    let mut n_cur: i32 = keep as i32;
    let total_prompt = prompt_tokens.len();
    for chunk in prompt_tokens[keep..].chunks(BATCH_CAP) {
        if job.cancel_flag.load(Ordering::Relaxed) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Cancelled);
        }
        batch.clear();
        for (idx, &tok) in chunk.iter().enumerate() {
            let global_idx = n_cur as usize + idx;
            let is_last = global_idx + 1 == total_prompt;
            if let Err(e) = batch.add(tok, n_cur + idx as i32, &[0], is_last) {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                return Err(CommentaryError::Inference(format!("score batch add: {e}")));
            }
        }
        if let Err(e) = ctx.decode(batch) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(CommentaryError::Inference(format!("score prompt decode: {e}")));
        }
        cached_tokens.extend_from_slice(chunk);
        n_cur += chunk.len() as i32;
    }

    let logits = ctx.get_logits_ith(batch.n_tokens() - 1);
    let mut choice_logits = Vec::with_capacity(job.choices.len());
    for ch in &job.choices {
        let mut best = f32::NEG_INFINITY;
        for variant in [ch.as_str(), &format!(" {ch}")] {
            let toks = vocab.tokenize(variant.as_bytes(), false, false);
            if toks.len() == 1 {
                let id = toks[0].0 as usize;
                if let Some(&val) = logits.get(id)
                    && val > best
                {
                    best = val;
                }
            }
        }
        if !best.is_finite() {
            best = -1e6;
        }
        choice_logits.push(best);
    }

    Ok(softmax_probs(&choice_logits))
}

/// In-process Apple Metal LLM powered by `llama-cpp-2` with a persistent
/// worker context, quantized `Q8_0` KV cache (auto Metal Flash Attention), and prefix reuse.
#[derive(Clone)]
pub struct EmbeddedLlm {
    worker: Arc<LlmWorker>,
    stats: Arc<Mutex<KvCacheStats>>,
    display_name: String,
    path: PathBuf,
}

impl EmbeddedLlm {
    pub fn load(path: &Path, display_name: impl Into<String>) -> Result<Self, CommentaryError> {
        let backend = global_backend()?;
        let display_name = display_name.into();
        let path_owned = path.to_path_buf();
        let worker_name = display_name.clone();
        let stats = Arc::new(Mutex::new(KvCacheStats::default()));
        let worker_stats = Arc::clone(&stats);

        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), CommentaryError>>(1);
        let (job_tx, job_rx) = mpsc::channel::<WorkerRequest>();

        let handle = thread::Builder::new()
            .name("chess-llm-worker".to_string())
            .spawn(move || {
                let model_params = LlamaModelParams::default().with_n_gpu_layers(999);
                let model = match LlamaModel::load_from_file(backend, &path_owned, &model_params) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = init_tx.send(Err(CommentaryError::Inference(format!(
                            "load {}: {e}",
                            path_owned.display()
                        ))));
                        return;
                    }
                };

                let ctx_params = LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(CTX_LEN))
                    .with_n_batch(BATCH_CAP as u32)
                    .with_n_ubatch(BATCH_CAP as u32)
                    .with_n_threads(4)
                    .with_n_threads_batch(4)
                    .with_type_k(KvCacheType::Q8_0)
                    .with_type_v(KvCacheType::Q8_0)
                    .with_offload_kqv(true);

                let mut ctx = match model.new_context(backend, ctx_params) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = init_tx.send(Err(CommentaryError::Inference(format!(
                            "new_context: {e}"
                        ))));
                        return;
                    }
                };

                if init_tx.send(Ok(())).is_err() {
                    return;
                }

                let mut batch = LlamaBatch::new(BATCH_CAP, 1);
                let mut cached_tokens: Vec<LlamaToken> = Vec::new();
                while let Ok(req) = job_rx.recv() {
                    match req {
                        WorkerRequest::Generate(job) => {
                            let res = run_worker_job(
                                &model,
                                &mut ctx,
                                &mut batch,
                                &mut cached_tokens,
                                &worker_name,
                                &worker_stats,
                                &job,
                            );
                            let _ = job.reply_tx.send(res);
                        }
                        WorkerRequest::ScoreChoices(job) => {
                            let res = run_score_choices_job(
                                &model,
                                &mut ctx,
                                &mut batch,
                                &mut cached_tokens,
                                &worker_name,
                                &worker_stats,
                                &job,
                            );
                            let _ = job.reply_tx.send(res);
                        }
                    }
                }
            })
            .map_err(|e| CommentaryError::Inference(format!("spawn LLM worker: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                worker: Arc::new(LlmWorker {
                    tx: Mutex::new(Some(job_tx)),
                    join: Mutex::new(Some(handle)),
                }),
                stats,
                display_name,
                path: path.to_path_buf(),
            }),
            Ok(Err(e)) => {
                drop(job_tx);
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                drop(job_tx);
                let _ = handle.join();
                Err(CommentaryError::Inference(
                    "LLM worker exited during initialization".into(),
                ))
            }
        }
    }

    pub fn display_name(&self) -> &str {
        &self.display_name
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn supports_native_think(&self) -> bool {
        let d = self.display_name.to_ascii_lowercase();
        d.contains("qwen3") && !d.contains("ft")
    }

    pub fn kv_cache_stats(&self) -> KvCacheStats {
        self.stats.lock().map(|s| *s).unwrap_or_default()
    }

    /// Runs Metal inference on the persistent worker context, aborting cleanly if `is_cancelled()` becomes true.
    pub fn complete_cancellable(
        &self,
        messages: &[ChatMessage],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<String, CommentaryError> {
        self.complete_with_options(messages, 200, 0.25, false, is_cancelled)
    }

    /// Runs Metal inference with explicit generation limit, temperature (`<= 0.01` uses greedy decoding),
    /// and Qwen3 `/no_think` vs `<think>` toggle.
    pub fn complete_with_options(
        &self,
        messages: &[ChatMessage],
        max_gen: usize,
        temp: f32,
        allow_think: bool,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<String, CommentaryError> {
        if is_cancelled() {
            return Err(CommentaryError::Cancelled);
        }

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = InferJob {
            messages: messages.to_vec(),
            max_gen,
            temp,
            allow_think,
            cancel_flag: Arc::clone(&cancel_flag),
            reply_tx,
        };

        {
            let guard = self
                .worker
                .tx
                .lock()
                .map_err(|e| CommentaryError::Inference(format!("worker lock poisoned: {e}")))?;
            let Some(tx) = guard.as_ref() else {
                return Err(CommentaryError::Inference("LLM worker stopped".into()));
            };
            tx.send(WorkerRequest::Generate(job))
                .map_err(|_| CommentaryError::Inference("LLM worker channel closed".into()))?;
        }

        loop {
            match reply_rx.recv_timeout(Duration::from_millis(15)) {
                Ok(res) => return res,
                Err(RecvTimeoutError::Timeout) => {
                    if is_cancelled() {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return Err(CommentaryError::Cancelled);
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(CommentaryError::Inference("LLM worker terminated".into()));
                }
            }
        }
    }

    /// Computes exact normalized next-token probabilities (`softmax` over `choices`) right after
    /// prompt prefill + `assistant_prefix` with **zero decode steps** — fast & exact for MC debiasing.
    pub fn score_choice_probs(
        &self,
        messages: &[ChatMessage],
        assistant_prefix: &str,
        choices: &[&str],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, CommentaryError> {
        if is_cancelled() {
            return Err(CommentaryError::Cancelled);
        }

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = ScoreChoicesJob {
            messages: messages.to_vec(),
            assistant_prefix: assistant_prefix.to_string(),
            choices: choices.iter().map(|s| (*s).to_string()).collect(),
            cancel_flag: Arc::clone(&cancel_flag),
            reply_tx,
        };

        {
            let guard = self
                .worker
                .tx
                .lock()
                .map_err(|e| CommentaryError::Inference(format!("worker lock poisoned: {e}")))?;
            let Some(tx) = guard.as_ref() else {
                return Err(CommentaryError::Inference("LLM worker stopped".into()));
            };
            tx.send(WorkerRequest::ScoreChoices(job))
                .map_err(|_| CommentaryError::Inference("LLM worker channel closed".into()))?;
        }

        loop {
            match reply_rx.recv_timeout(Duration::from_millis(15)) {
                Ok(res) => return res,
                Err(RecvTimeoutError::Timeout) => {
                    if is_cancelled() {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return Err(CommentaryError::Cancelled);
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(CommentaryError::Inference("LLM worker terminated".into()));
                }
            }
        }
    }
}

/// Wrapper implementing `CommentaryProvider` with cooperative cancellation support.
pub struct CancellableLlm<'a, F: Fn() -> bool> {
    pub llm: &'a EmbeddedLlm,
    pub is_cancelled: &'a F,
}

impl<'a, F: Fn() -> bool> CommentaryProvider for CancellableLlm<'a, F> {
    fn name(&self) -> &str {
        &self.llm.display_name
    }

    fn complete_stream(
        &self,
        messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError> {
        let res = self.llm.complete_with_options(messages, 200, 0.25, false, self.is_cancelled)?;
        on_token(&res);
        Ok(res)
    }

    fn complete_qa_stream(
        &self,
        messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError> {
        let allow_think = self.llm.supports_native_think();
        let max_gen = if allow_think { 320 } else { 240 };
        let res = self.llm.complete_with_options(
            messages,
            max_gen,
            0.20,
            allow_think,
            self.is_cancelled,
        )?;
        on_token(&res);
        Ok(res)
    }
}

impl CommentaryProvider for EmbeddedLlm {
    fn name(&self) -> &str {
        &self.display_name
    }

    fn complete_stream(
        &self,
        messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError> {
        let res = self.complete_cancellable(messages, &|| false)?;
        on_token(&res);
        Ok(res)
    }

    fn complete_qa_stream(
        &self,
        messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError> {
        let allow_think = self.supports_native_think();
        let max_gen = if allow_think { 320 } else { 240 };
        let res = self.complete_with_options(messages, max_gen, 0.20, allow_think, &|| false)?;
        on_token(&res);
        Ok(res)
    }
}
