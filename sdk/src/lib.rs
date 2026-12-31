//! Embedded, single-resident inference SDK.
mod config;
#[cfg(test)]
mod tests;
use config::{apply, configuration, draws_seed, generation, select};
pub use config::{profiles, Profile};
use libloading::Library;
use lwie_module_api::{Entry, Instance, SYMBOL};
pub use lwie_module_api::{
    Fault, FaultKind, Output, Result, CONTEXT_EXCEEDED, COUNTING_UNSUPPORTED,
    EMBEDDINGS_UNSUPPORTED,
};
use serde_json::{json, Value};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::path::{Path, PathBuf};
use std::sync::Arc;

enum Source {
    Library(PathBuf),
    #[cfg(test)]
    Fixture(Entry),
}

// Fields drop in declaration order. The library must outlive the module-owned instance.
struct Backend {
    instance: Instance,
    _library: Option<Arc<Library>>,
    path: PathBuf,
}
impl Source {
    fn connect(&self, cached: Option<&Backend>) -> Result<Backend> {
        let (entry, library, path) = match self {
            Self::Library(path) => {
                let library = if let Some(current) = cached.filter(|c| c.path == *path) {
                    current
                        ._library
                        .clone()
                        .ok_or_else(|| Fault::internal("Missing module library"))?
                } else {
                    // SAFETY: module paths are an explicitly trusted installation source.
                    Arc::new(unsafe { Library::new(path) }.map_err(Fault::internal)?)
                };
                // SAFETY: the module's V1 symbol has the shared Entry contract.
                let entry = unsafe { *library.get::<Entry>(SYMBOL).map_err(Fault::internal)? };
                (entry, Some(library), path.clone())
            }
            #[cfg(test)]
            Self::Fixture(entry) => (*entry, None, PathBuf::new()),
        };
        // SAFETY: Backend retains the library until the instance drops.
        Ok(Backend {
            instance: unsafe { Instance::new(entry) },
            _library: library,
            path,
        })
    }
}

/// The feature of a module that follows `response_format` and `tool_choice`.
const DECLARED_OUTPUT: &str = "declared-output";

/// Whether a module that ignores the fields for the output would break the request.
fn declares_output(req: &Value) -> bool {
    let format = &req["response_format"];
    let choice = &req["tool_choice"];
    !(format.is_null() || format["type"] == "text")
        || !(choice.is_null() || choice == "auto" || choice == "none")
}

/// The feature of a module that returns the scores of the tokens it reads and writes.
const TOKEN_SCORES: &str = "token-scores";

/// Refuse a request for the scores of its tokens if the loaded model, with the
/// configuration that `Engine::info` returns, has a module that gives none.
pub fn check_token_scores(req: &Value, config: &Value) -> Result<()> {
    let asked = req["logprobs"] == true || req["lwie_prompt_logprobs"] == true;
    if asked && !has_feature(config, TOKEN_SCORES) {
        return Err(Fault::invalid(format!("This module does not have the feature {TOKEN_SCORES}. Send the request without logprobs and lwie_prompt_logprobs")));
    }
    Ok(())
}

fn has_feature(config: &Value, name: &str) -> bool {
    let listed = config["features"].as_array();
    listed.is_some_and(|all| all.iter().any(|feature| feature == name))
}

struct Resident {
    backend: Backend,
    config: Value,
    initial: Value,
}

impl Resident {
    /// Add the settings of `config` to a request, and the seed drawn for it if it needs one.
    fn request(mut req: Value, config: &Value, drawn: Option<u64>) -> Value {
        req["module"] = select(config, "module");
        req["generation"] = generation(config, drawn);
        req["template"] = config["template"].clone();
        // A module can be faster when a reply need not repeat, so it learns whether
        // the application or its client chose the seed.
        req["seeded"] =
            json!(config["sources"]["seed"] != "profile" && !config["settings"]["seed"].is_null());
        req
    }
    fn update(&mut self, candidate: Value) -> Result<Value> {
        let request = Self::request(json!({"op":"check"}), &candidate, None);
        self.backend.instance.control(&request)?;
        self.config = candidate;
        Ok(self.config.clone())
    }
}

/// Counts the prompts of a loaded model beside its engine, on any thread. It keeps the
/// tokenizer of the model and none of its weights.
pub struct Counter {
    backend: Backend,
    path: Value,
    template: Value,
}

// SAFETY: the counter is the only owner of its module handle, whose state the module
// interface requires to be `Send`. Its methods that call the module take `&mut self`.
unsafe impl Send for Counter {}

impl Counter {
    /// Open the module and the file that the configuration of a loaded model names, as
    /// `Engine::info` returns it.
    pub fn open(config: &Value) -> Result<Self> {
        let library = config["library"]
            .as_str()
            .ok_or_else(|| Fault::invalid("Load a model first"))?;
        Self::connect(&Source::Library(library.into()), config)
    }
    fn connect(source: &Source, config: &Value) -> Result<Self> {
        let mut backend = source.connect(None)?;
        let (path, template) = (config["path"].clone(), config["template"].clone());
        backend
            .instance
            .control(&json!({"op":"counter","path":path,"template":template}))?;
        Ok(Self {
            backend,
            path,
            template,
        })
    }
    /// Whether the counter was opened for the model of this configuration.
    pub fn serves(&self, config: &Value) -> bool {
        config["library"] == json!(self.backend.path)
            && config["path"] == self.path
            && config["template"] == self.template
    }
    /// The tokens of the prompt that `Engine::run` would read for `req` with the settings
    /// of `config`. A prompt longer than the context counts too.
    pub fn count(&mut self, config: &Value, req: &Value) -> Result<u64> {
        let mut config = config.clone();
        if let Some(changes) = req.get("overrides") {
            apply(&mut config, changes, "request").map_err(Fault::invalid)?;
        }
        let mut body = req.clone();
        body["op"] = json!("count");
        let request = Resident::request(body, &config, None);
        let counted = self.backend.instance.control(&request)?;
        counted["prompt_tokens"]
            .as_u64()
            .ok_or_else(|| Fault::internal("The module returned no count"))
    }
}

/// Models, module handles and GPU resources belong to this engine's thread.
pub struct Engine {
    device: String,
    roots: Vec<PathBuf>,
    sources: Vec<Source>,
    profiles: Vec<Profile>,
    active: Option<Resident>,
    /// Where a new seed for a generation comes from.
    seeds: Box<dyn FnMut() -> u64>,
}

/// A random seed of 53 bits. A client that keeps numbers as doubles, as JavaScript does,
/// returns such a seed unchanged.
fn fresh_seed() -> u64 {
    // A hasher of the standard library starts from random keys.
    RandomState::new().build_hasher().finish() >> 11
}

impl Engine {
    /// Discover trusted modules next to the executable or in LWIE_MODULE_PATH.
    pub fn discover() -> Result<Self> {
        let mut paths = Vec::new();
        if let Some(var) = std::env::var_os("LWIE_MODULE_PATH") {
            paths.extend(std::env::split_paths(&var).filter(|p| !p.as_os_str().is_empty()));
        } else {
            let exe = std::env::current_exe().map_err(Fault::internal)?;
            let dir = exe
                .parent()
                .ok_or_else(|| Fault::internal("Missing installation directory"))?;
            paths.push(dir.to_owned());
            if dir.ends_with("examples") || dir.ends_with("deps") {
                paths.push(dir.parent().unwrap().to_owned());
            }
        }
        Self::from_paths(paths)
    }

    /// The caller selects trusted native library files or installation directories.
    pub fn from_paths(paths: impl IntoIterator<Item = PathBuf>) -> Result<Self> {
        let mut libraries = Vec::new();
        let roots: Vec<_> = paths
            .into_iter()
            .map(|p| std::path::absolute(p).map_err(Fault::internal))
            .collect::<Result<_>>()?;
        for path in &roots {
            if path.is_file() {
                libraries.push(path.clone());
            } else {
                for file in std::fs::read_dir(path)
                    .map_err(|e| Fault::internal(format!("{}: {e}", path.display())))?
                {
                    let path = file.map_err(Fault::internal)?.path();
                    let name = path.file_name().unwrap().to_string_lossy();
                    if name.starts_with(&format!("{}lwie_module_", std::env::consts::DLL_PREFIX))
                        && name.ends_with(std::env::consts::DLL_SUFFIX)
                    {
                        libraries.push(path);
                    }
                }
            }
        }
        libraries.sort();
        libraries.dedup();
        let mut models = profiles();
        if let Some(dir) = std::env::var_os("LWIE_PROFILE_DIR") {
            // The application names this folder and can correct its files.
            for entry in std::fs::read_dir(dir).map_err(Fault::invalid)? {
                let p = entry.map_err(Fault::invalid)?.path();
                if p.extension().is_some_and(|e| e == "json") {
                    models.push(
                        serde_json::from_slice(&std::fs::read(p).map_err(Fault::invalid)?)
                            .map_err(Fault::invalid)?,
                    );
                }
            }
        }
        Ok(Self {
            device: hardware(),
            roots,
            sources: libraries.into_iter().map(Source::Library).collect(),
            profiles: models,
            active: None,
            seeds: Box::new(fresh_seed),
        })
    }

    /// Rescan trusted installation locations. The active instance retains its
    /// loaded library and original configuration until replacement or eject.
    pub fn refresh(&mut self) -> Result<()> {
        let catalog = Self::from_paths(self.roots.clone())?;
        self.replace_catalog(catalog);
        Ok(())
    }
    fn replace_catalog(&mut self, catalog: Self) {
        self.sources = catalog.sources;
        self.profiles = catalog.profiles;
        log::debug!(
            "Discovered {} modules and {} profiles",
            self.sources.len(),
            self.profiles.len()
        );
    }

    pub fn device(&self) -> &str {
        &self.device
    }

    /// Select the module and the profile of a file and resolve its settings.
    fn propose(&self, path: &str, changes: &Value) -> Result<(Backend, Value)> {
        let mut reasons = Vec::new();
        for source in &self.sources {
            let mut backend = match source.connect(self.active.as_ref().map(|r| &r.backend)) {
                Ok(x) => x,
                Err(e) => {
                    reasons.push(e.message);
                    continue;
                }
            };
            let manifest = backend.instance.control(&json!({"op":"describe"}))?;
            if manifest["hardware"] != self.device {
                reasons.push(format!(
                    "{} targets {}",
                    manifest["id"], manifest["hardware"]
                ));
                continue;
            }
            let meta = match backend.instance.control(&json!({"op":"probe","path":path})) {
                Ok(x) => x,
                Err(e) => {
                    reasons.push(e.message);
                    continue;
                }
            };
            let mut compatible = self.profiles.iter().filter(|p| {
                meta["header_sha256"] == p.header_sha256
                    && manifest["architecture"] == p.architecture
            });
            let profile = compatible.next().ok_or_else(|| {
                Fault::invalid(format!(
                    "Install a profile for GGUF header {}",
                    meta["header_sha256"]
                ))
            })?;
            if compatible.next().is_some() {
                return Err(Fault::invalid("Multiple profiles match this GGUF header"));
            }
            let mut config = configuration(&manifest, profile).map_err(Fault::internal)?;
            apply(&mut config, changes, "load").map_err(Fault::invalid)?;
            config["library"] = json!(backend.path);
            config["engine_version"] = json!(env!("CARGO_PKG_VERSION"));
            config["path"] = json!(path);
            config["artifact"] = meta;
            config["reused"] = json!(false);
            log::debug!(
                "Resolved {} on {} with {}",
                config["profile"],
                self.device,
                config["module"]
            );
            return Ok((backend, config));
        }
        Err(Fault::invalid(format!(
            "No compatible module for {}. Check LWIE_MODULE_PATH. {}",
            self.device,
            reasons.join(". ")
        )))
    }

    /// Report the module, the profile and the settings of a file, also when a
    /// load with those settings would fail.
    pub fn inspect(&self, path: &str) -> Result<Value> {
        Ok(self.propose(path, &json!({}))?.1)
    }
    /// Validate the replacement before releasing the old weights: its settings,
    /// the files they name and its memory. At most one model is resident. A
    /// failure after that, such as a device allocation, leaves an empty engine.
    pub fn load(&mut self, path: &str, changes: &Value) -> Result<Value> {
        if let Some(r) = &mut self.active {
            if r.config["path"] == path {
                if changes != &json!({}) {
                    let mut next = r.config.clone();
                    apply(&mut next, changes, "session").map_err(Fault::invalid)?;
                    r.update(next)?;
                }
                let mut state = r.config.clone();
                state["reused"] = json!(true);
                return Ok(state);
            }
        }
        let (mut backend, mut config) = self.propose(path, changes)?;
        backend
            .instance
            .control(&json!({"op":"validate","path":path,
            "settings":select(&config,"module"),"template":config["template"],
            "generation":generation(&config, None)}))?;
        self.eject();
        config["device"] = backend.instance.control(&json!({"op":"load"}))?;
        self.active = Some(Resident {
            backend,
            config: config.clone(),
            initial: config.clone(),
        });
        log::info!("Loaded {} with {}", config["profile"], config["module"]);
        Ok(config)
    }
    pub fn eject(&mut self) -> bool {
        let released = self.active.take().is_some();
        if released {
            log::info!("Released the resident model");
        }
        released
    }
    pub fn info(&self) -> Result<Value> {
        self.active
            .as_ref()
            .map(|r| r.config.clone())
            .ok_or_else(|| Fault::invalid("Load a model first"))
    }
    pub fn export(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&self.info()?).map_err(Fault::internal)?,
        )
        .map_err(Fault::internal)
    }
    pub fn set(&mut self, changes: &Value) -> Result<Value> {
        let mut next = self.info()?;
        apply(&mut next, changes, "session").map_err(Fault::invalid)?;
        self.active.as_mut().unwrap().update(next)
    }
    pub fn reset(&mut self) -> Result<Value> {
        let r = self
            .active
            .as_mut()
            .ok_or_else(|| Fault::invalid("Load a model first"))?;
        r.update(r.initial.clone())
    }
    /// Resolve a request snapshot with the same precedence as generation.
    pub fn resolve(&self, overrides: &Value) -> Result<Value> {
        let mut config = self.info()?;
        apply(&mut config, overrides, "request").map_err(Fault::invalid)?;
        Ok(config)
    }
    pub fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Output<'_>) -> Result<Value> {
        if !req.is_object() {
            return Err(Fault::invalid("Expected a request object"));
        }
        let config = match req.get("overrides") {
            Some(changes) => self.resolve(changes)?,
            None => self.info()?,
        };
        if declares_output(req) && !has_feature(&config, DECLARED_OUTPUT) {
            return Err(Fault::invalid("This module does not hold the output to a declared format. Use plain text, and tool_choice auto or none"));
        }
        check_token_scores(req, &config)?;
        log::debug!("Starting generation with {}", config["profile"]);
        let mut body = req.clone();
        body["op"] = json!("run");
        let drawn = draws_seed(&config).then(|| (self.seeds)());
        let request = Resident::request(body, &config, drawn);
        let resident = self.active.as_mut().unwrap();
        let mut result = resident.backend.instance.call(&request, ids, emit)?;
        if let Some(seed) = drawn {
            result["seed"] = json!(seed);
        }
        Ok(result)
    }
    /// Pool one vector per input with the resident weights. Pass texts in
    /// `req["input"]`, or token inputs concatenated in `ids` with their sizes
    /// in `req["lengths"]`. `sink` receives each input's index and its
    /// unnormalized values in order. Return `false` to cancel.
    pub fn embed(
        &mut self,
        req: &Value,
        ids: &[u32],
        sink: &mut dyn FnMut(usize, &[f32]) -> bool,
    ) -> Result<Value> {
        let resident = self
            .active
            .as_mut()
            .ok_or_else(|| Fault::invalid("Load a model first"))?;
        if resident.config["embeddings"].is_null() {
            return Err(Fault::invalid(EMBEDDINGS_UNSUPPORTED));
        }
        let mut body = json!({"op":"embed","module":select(&resident.config, "module")});
        for key in ["input", "lengths", "pooling"] {
            if let Some(value) = req.get(key) {
                body[key] = value.clone();
            }
        }
        log::debug!("Starting embeddings with {}", resident.config["profile"]);
        let declared = resident.config["embeddings"]["dimensions"].clone();
        let mut malformed = None;
        let stats = resident
            .backend
            .instance
            .call(
                &body,
                ids,
                &mut |index, bytes| match lwie_module_api::vector(bytes) {
                    Ok(values) if declared == values.len() => sink(index as usize, &values),
                    Ok(values) => {
                        malformed = Some(Fault::internal(format!(
                            "The module declares {declared} embedding values and returned {}",
                            values.len()
                        )));
                        false
                    }
                    Err(e) => {
                        malformed = Some(e);
                        false
                    }
                },
            );
        match malformed {
            Some(e) => Err(e),
            None => stats,
        }
    }
}

/// Scale a vector to unit Euclidean length. The norm accumulates in `f64`,
/// like the llama.cpp reference. A zero vector stays zero.
pub fn normalize(values: &mut [f32]) {
    let norm = values
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let scale = if norm > 0. { (1. / norm) as f32 } else { 0. };
    for v in values {
        *v *= scale;
    }
}

fn hardware() -> String {
    #[cfg(target_os = "macos")]
    if let Ok(result) = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
    {
        return String::from_utf8_lossy(&result.stdout).trim().to_owned();
    }
    std::env::consts::ARCH.to_owned()
}

/// Local control client for applications managing a separate daemon.
#[cfg(feature = "service")]
pub use lwie_control as service;
