//! Synchronous native module boundary. Rust allocations stay with their owner.

use serde_json::{json, Value};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice};

pub type Result<T> = std::result::Result<T, String>;
#[derive(serde::Serialize, serde::Deserialize)]
struct Reply(Result<Value>);

/// Leading text of the error for a prompt longer than the context. Clients
/// recognize this OpenAI wording and shorten the conversation.
pub const CONTEXT_EXCEEDED: &str = "This model's maximum context length is ";

/// Output tokens a request may generate after a `prompt` of token IDs. A limit
/// beyond the remaining context ends there, and the reply finishes with
/// `length`. The last output token needs no context position.
pub fn output_budget(capacity: usize, prompt: usize, requested: usize) -> Result<usize> {
    if prompt == 0 {
        return Err("Supply a nonempty prompt".into());
    }
    if prompt > capacity {
        return Err(format!(
            "{CONTEXT_EXCEEDED}{capacity} tokens. However, your prompt resulted in {prompt} tokens. Reduce the length of the prompt"
        ));
    }
    Ok(requested.min(capacity - prompt + 1))
}

/// Error of a module that has no `embed` operation. Hosts match this text to
/// report the missing capability as a client error.
pub const EMBEDDINGS_UNSUPPORTED: &str = "This module does not provide embeddings";

/// Error of a module that has no `counter`.
pub const COUNTING_UNSUPPORTED: &str = "This module does not count tokens";

/// Gives the tokens of the prompt that a `run` request would read.
pub type Counter = Box<dyn Fn(&Value) -> Result<usize> + Send>;

/// The numbers that a setting takes. What a client reads about the setting and
/// what checks a value both come from here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Domain {
    pub range: Range,
    /// The minimum itself is outside.
    pub exclusive_minimum: bool,
    /// A whole number that turns the setting off. It can be outside the range.
    pub disabled: Option<u64>,
    /// Null leaves the choice to the module.
    pub nullable: bool,
}

/// From the minimum to the maximum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Range {
    Whole(u64, u64),
    Real(f64, f64),
}

impl Domain {
    pub const fn new(range: Range) -> Self {
        Self {
            range,
            exclusive_minimum: false,
            disabled: None,
            nullable: false,
        }
    }

    /// The fields of a setting's description.
    pub fn describe(&self) -> serde_json::Map<String, Value> {
        let (kind, minimum, maximum) = match self.range {
            Range::Whole(low, high) => ("integer", json!(low), json!(high)),
            Range::Real(low, high) => ("number", json!(low), json!(high)),
        };
        let bound = if self.exclusive_minimum {
            "exclusive_minimum"
        } else {
            "minimum"
        };
        let mut fields = serde_json::Map::new();
        fields.insert("type".into(), json!(kind));
        fields.insert(bound.into(), minimum);
        fields.insert("maximum".into(), maximum);
        if let Some(value) = self.disabled {
            fields.insert("disabled".into(), json!(value));
        }
        if self.nullable {
            fields.insert("nullable".into(), json!(true));
        }
        fields
    }

    pub fn admits(&self, value: &Value) -> bool {
        fn within<N: PartialOrd>(value: N, low: N, high: N, open: bool) -> bool {
            value <= high && if open { value > low } else { value >= low }
        }
        let open = self.exclusive_minimum;
        value.is_null() && self.nullable
            || self.disabled.is_some() && value.as_u64() == self.disabled
            || match self.range {
                Range::Whole(low, high) => {
                    value.as_u64().is_some_and(|n| within(n, low, high, open))
                }
                Range::Real(low, high) => {
                    value.as_f64().is_some_and(|n| within(n, low, high, open))
                }
            }
    }
}

pub type Output<'a> = dyn FnMut(u32, &[u8]) -> bool + 'a;

/// Read one embedding delivered by `Emit::vector`: little-endian `f32` values.
pub fn vector(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err("Expected a nonempty array of 32-bit values".into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

pub trait Module: Sized {
    /// What `prepare` leaves for `load`.
    type Prepared;
    fn describe() -> Value;
    fn probe(path: &str) -> Result<Value>;
    /// Check all that can be known about a load before it reads a weight: the
    /// settings, the generation settings, the files they name and the memory.
    /// The host still holds its current model, and retires it once this passes.
    fn prepare(
        path: &str,
        settings: &Value,
        template: &str,
        generation: &Value,
    ) -> Result<Self::Prepared>;
    fn load(prepared: Self::Prepared) -> Result<Self>;
    fn status(&self) -> Value {
        json!({})
    }
    /// Check the settings of a request without a prompt. Generates nothing.
    fn check(&self, request: &Value) -> Result<()>;
    fn run(&mut self, request: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value>;
    /// Pool one vector per input with the resident weights and deliver each
    /// through `Emit::vector`, in input order. Text inputs arrive in
    /// `request["input"]`. Token inputs arrive concatenated in `ids`, with
    /// their sizes in `request["lengths"]`. The vectors are unnormalized.
    fn embed(&mut self, _request: &Value, _ids: &[u32], _emit: &mut Emit<'_>) -> Result<Value> {
        Err(EMBEDDINGS_UNSUPPORTED.into())
    }
    /// Count the prompts of a model without loading it. The counter reads no weight and
    /// shares nothing with a loaded instance, so it can work beside a generation.
    fn counter(_path: &str, _template: &str) -> Result<Counter> {
        Err(COUNTING_UNSUPPORTED.into())
    }
}

/// V1 sends one JSON control record per operation. Token IDs use a borrowed
/// array, and output tokens reach the host synchronously as raw bytes.
#[repr(C)]
pub struct Frame {
    handle: *mut c_void,
    command: *const u8,
    length: usize,
    ids: *const u32,
    count: usize,
    context: *mut c_void,
    output: unsafe extern "C" fn(*mut c_void, u32, *const u8, usize) -> bool,
    finish: unsafe extern "C" fn(*mut c_void, *const u8, usize),
}

pub type Entry = unsafe extern "C" fn(*mut Frame);
pub const SYMBOL: &[u8] = b"lwie_module_v1\0";

pub struct Emit<'a>(&'a Frame);

impl Emit<'_> {
    pub fn token(&mut self, id: u32, bytes: &[u8]) -> bool {
        // SAFETY: the host's context and callbacks remain live for this call.
        unsafe { (self.0.output)(self.0.context, id, bytes.as_ptr(), bytes.len()) }
    }
    /// Deliver the embedding of input `index` as little-endian `f32` bytes.
    pub fn vector(&mut self, index: u32, values: &[f32]) -> bool {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.token(index, &bytes)
    }
}

/// What a handle points to.
enum State<M: Module> {
    Prepared(M::Prepared),
    Loaded(M),
    Counting(Counter),
}

/// # Safety
/// `handle` is null or the unique handle that `keep` made for this module.
unsafe fn take<M: Module>(handle: &mut *mut c_void) -> Option<State<M>> {
    let raw = std::mem::replace(handle, ptr::null_mut()).cast::<State<M>>();
    // SAFETY: the caller passes the unique handle, and it is cleared here.
    (!raw.is_null()).then(|| *unsafe { Box::from_raw(raw) })
}

fn keep<M: Module>(state: State<M>) -> *mut c_void {
    Box::into_raw(Box::new(state)).cast()
}

/// # Safety
/// As for `take`. The caller uses the model for the current call only.
unsafe fn loaded<'a, M: Module>(handle: *mut c_void) -> Result<&'a mut M> {
    // SAFETY: the owner serializes calls, so nothing else borrows the state.
    match unsafe { handle.cast::<State<M>>().as_mut() } {
        Some(State::Loaded(model)) => Ok(model),
        _ => Err("Load a model first".into()),
    }
}

fn dispatch<M: Module>(frame: &mut Frame) -> Result<Value> {
    // SAFETY: entry provides valid borrowed input for the entire call.
    let bytes = unsafe { slice::from_raw_parts(frame.command, frame.length) };
    let request: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let path = || request["path"].as_str().ok_or("Supply a model path");
    let handle = frame.handle;
    match request["op"].as_str() {
        Some("describe") => Ok(M::describe()),
        Some("probe") => M::probe(path()?),
        // SAFETY: only this module sets the handle.
        Some("validate" | "load" | "counter") if unsafe { loaded::<M>(handle) }.is_ok() => {
            Err("Release the resident instance first".into())
        }
        Some("validate") => {
            // SAFETY: only this module sets the handle.
            drop(unsafe { take::<M>(&mut frame.handle) });
            let prepared = M::prepare(
                path()?,
                &request["settings"],
                request["template"].as_str().ok_or("Select a template")?,
                &request["generation"],
            )?;
            frame.handle = keep::<M>(State::Prepared(prepared));
            Ok(Value::Null)
        }
        Some("load") => {
            // SAFETY: only this module sets the handle.
            let Some(State::Prepared(prepared)) = (unsafe { take::<M>(&mut frame.handle) }) else {
                return Err("Validate the model first".into());
            };
            let model = M::load(prepared)?;
            let info = model.status();
            frame.handle = keep(State::Loaded(model));
            Ok(info)
        }
        Some("counter") => {
            // SAFETY: only this module sets the handle.
            drop(unsafe { take::<M>(&mut frame.handle) });
            let template = request["template"].as_str().ok_or("Select a template")?;
            frame.handle = keep::<M>(State::Counting(M::counter(path()?, template)?));
            Ok(Value::Null)
        }
        Some("count") => {
            // SAFETY: the owner serializes calls, so nothing else borrows the state.
            match unsafe { handle.cast::<State<M>>().as_ref() } {
                Some(State::Counting(count)) => Ok(json!({"prompt_tokens":count(&request)?})),
                _ => Err("Open a counter first".into()),
            }
        }
        Some("close") => {
            // SAFETY: only this module sets the handle.
            drop(unsafe { take::<M>(&mut frame.handle) });
            Ok(Value::Null)
        }
        Some("check") => {
            // SAFETY: only this module sets the handle.
            unsafe { loaded::<M>(handle) }?.check(&request)?;
            Ok(Value::Null)
        }
        Some("run") => {
            // SAFETY: the owner serializes calls and retains input IDs until return.
            let (model, ids) = unsafe {
                (
                    loaded::<M>(handle)?,
                    slice::from_raw_parts(frame.ids, frame.count),
                )
            };
            model.run(&request, ids, &mut Emit(frame))
        }
        Some("embed") => {
            // SAFETY: the owner serializes calls and retains input IDs until return.
            let (model, ids) = unsafe {
                (
                    loaded::<M>(handle)?,
                    slice::from_raw_parts(frame.ids, frame.count),
                )
            };
            model.embed(&request, ids, &mut Emit(frame))
        }
        _ => Err("Unknown module operation".into()),
    }
}

/// # Safety
/// The caller supplies one exclusive, initialized frame and a handle from this module.
#[doc(hidden)]
pub unsafe fn serve<M: Module>(raw: *mut Frame) {
    // SAFETY: the caller keeps the frame alive until finish returns.
    let frame = unsafe { &mut *raw };
    let result = catch_unwind(AssertUnwindSafe(|| dispatch::<M>(frame)))
        .unwrap_or_else(|_| Err("Module panicked".into()));
    let response = serde_json::to_vec(&Reply(result)).expect("JSON response");
    // SAFETY: the callback consumes all bytes synchronously.
    unsafe { (frame.finish)(frame.context, response.as_ptr(), response.len()) }
}

#[macro_export]
macro_rules! export_module {
    ($implementation:ty) => {
        /// # Safety
        /// The SDK owns the frame and serializes access to its instance.
        #[no_mangle]
        pub unsafe extern "C" fn lwie_module_v1(frame: *mut $crate::Frame) {
            // SAFETY: this is the versioned entry point for this implementation.
            unsafe { $crate::serve::<$implementation>(frame) }
        }
    };
}

struct Receiver<'a> {
    output: &'a mut Output<'a>,
    response: Option<Result<Value>>,
    panicked: bool,
}

unsafe extern "C" fn output(raw: *mut c_void, id: u32, data: *const u8, len: usize) -> bool {
    // SAFETY: call supplied the Receiver and the module borrows the token bytes.
    let (receiver, bytes) = unsafe {
        (
            &mut *raw.cast::<Receiver<'_>>(),
            slice::from_raw_parts(data, len),
        )
    };
    catch_unwind(AssertUnwindSafe(|| (receiver.output)(id, bytes))).unwrap_or_else(|_| {
        receiver.panicked = true;
        false
    })
}
unsafe extern "C" fn finish(raw: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: response bytes and receiver are live through this callback.
    let (receiver, bytes) = unsafe {
        (
            &mut *raw.cast::<Receiver<'_>>(),
            slice::from_raw_parts(data, len),
        )
    };
    receiver.response = Some(
        serde_json::from_slice::<Reply>(bytes)
            .map(|r| r.0)
            .unwrap_or_else(|e| Err(e.to_string())),
    );
}

/// A single owner of one module handle. Calls require exclusive access.
pub struct Instance {
    entry: Entry,
    handle: *mut c_void,
}

impl Instance {
    /// # Safety
    /// The caller must retain a trusted V1 library through the drop of this object.
    pub unsafe fn new(entry: Entry) -> Self {
        Self {
            entry,
            handle: ptr::null_mut(),
        }
    }

    pub fn control(&mut self, request: &Value) -> Result<Value> {
        self.call(request, &[], &mut |_, _| true)
    }

    pub fn call(&mut self, request: &Value, ids: &[u32], sink: &mut Output<'_>) -> Result<Value> {
        let command = serde_json::to_vec(request).map_err(|e| e.to_string())?;
        let mut receiver = Receiver {
            output: sink,
            response: None,
            panicked: false,
        };
        let mut frame = Frame {
            handle: self.handle,
            command: command.as_ptr(),
            length: command.len(),
            ids: ids.as_ptr(),
            count: ids.len(),
            context: ptr::from_mut(&mut receiver).cast(),
            output,
            finish,
        };
        // SAFETY: self owns the handle, local arrays and receiver outlive the call.
        unsafe { (self.entry)(&mut frame) };
        self.handle = frame.handle;
        if receiver.panicked {
            return Err("Token callback panicked".into());
        }
        receiver.response.ok_or("Missing module response")?
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = self.control(&json!({"op":"close"}));
        }
    }
}

#[cfg(test)]
mod budget {
    use super::*;
    #[test]
    fn output_ends_at_the_context_and_long_prompts_fail() {
        assert_eq!(output_budget(100, 40, 20), Ok(20));
        assert_eq!(output_budget(100, 40, 61), Ok(61));
        assert_eq!(output_budget(100, 40, 32_000), Ok(61));
        assert_eq!(output_budget(100, 100, usize::MAX), Ok(1));
        let error = output_budget(100, 101, 1).unwrap_err();
        assert!(error.starts_with(CONTEXT_EXCEEDED) && error.contains("101 tokens"));
        assert!(output_budget(100, 0, 1).is_err());
    }
}
