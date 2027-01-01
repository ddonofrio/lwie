use lwie_control::Result;
use std::collections::BTreeMap;
use std::{
    env, fs,
    io::{self, IsTerminal, Read, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

pub struct Candidate {
    pub path: PathBuf,
    library: String,
    names: Vec<String>,
}

impl Candidate {
    fn new(path: PathBuf, library: &str) -> Self {
        let mut names = vec![path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string()];
        if let Some(repo) = path
            .ancestors()
            .filter_map(|p| p.file_name()?.to_str()?.strip_prefix("models--"))
            .next()
        {
            let repo = repo.replace("--", "/");
            if let Some(short) = repo.rsplit('/').next() {
                names.push(short.to_owned());
            }
            names.push(repo);
        } else if let Some(parent) = path
            .parent()
            .filter(|_| !path.is_dir())
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
        {
            if library != "Current directory" {
                names.push(parent.to_owned());
            }
        }
        let mut header = Vec::new();
        if let Ok(file) = fs::File::open(&path) {
            let _ = file.take(65536).read_to_end(&mut header);
            if let Some(name) = display_name(&header).filter(|s| {
                *s != "Model" && !s.is_empty() && s.len() <= 256 && !s.chars().any(char::is_control)
            }) {
                names.push(name.into());
            }
        }
        Self {
            path,
            library: library.into(),
            names,
        }
    }
    fn score(&self, query: &str) -> Option<u8> {
        let q = query.to_lowercase();
        self.names
            .iter()
            .filter_map(|name| {
                if name == query {
                    Some(0)
                } else if name.to_lowercase() == q {
                    Some(1)
                } else if name.contains(query) {
                    Some(2)
                } else if name.to_lowercase().contains(&q) {
                    Some(3)
                } else {
                    None
                }
            })
            .min()
    }
    pub fn label(&self) -> String {
        let display = self.names.last().unwrap();
        format!("{} · {} · {}", self.library, display, self.path.display())
            .chars()
            .map(|c| if c.is_control() { '�' } else { c })
            .collect()
    }
}

// Read bounded scalar metadata only. The daemon validates the complete directory.
fn display_name(mut b: &[u8]) -> Option<&str> {
    fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (x, rest) = b.split_at_checked(n)?;
        *b = rest;
        Some(x)
    }
    fn u64le(b: &mut &[u8]) -> Option<u64> {
        Some(u64::from_le_bytes(take(b, 8)?.try_into().ok()?))
    }
    fn string<'a>(b: &mut &'a [u8]) -> Option<&'a str> {
        let n = usize::try_from(u64le(b)?).ok()?;
        std::str::from_utf8(take(b, n)?).ok()
    }
    if take(&mut b, 4)? != b"GGUF"
        || !matches!(u32::from_le_bytes(take(&mut b, 4)?.try_into().ok()?), 2 | 3)
    {
        return None;
    }
    u64le(&mut b)?;
    for _ in 0..u64le(&mut b)?.min(256) {
        let key = string(&mut b)?;
        let kind = u32::from_le_bytes(take(&mut b, 4)?.try_into().ok()?);
        if kind == 8 {
            let value = string(&mut b)?;
            if key == "general.name" {
                return Some(value);
            }
        } else {
            let len = match kind {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                _ => return None,
            };
            take(&mut b, len)?;
        }
    }
    None
}

fn roots() -> Vec<(String, PathBuf)> {
    let mut list = Vec::new();
    if let Some(paths) = env::var_os("LWIE_MODEL_PATH") {
        for p in env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()) {
            if let Ok(p) = std::path::absolute(p) {
                list.push(("LWIE_MODEL_PATH".into(), p))
            }
        }
    }
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        let hf = env::var_os("HF_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache/huggingface"));
        let hub = env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| hf.join("hub"));
        list.push((
            "Hugging Face cache (shared with Unsloth Studio)".into(),
            hub,
        ));
        for (name, path) in [
            ("Unsloth Studio", ".unsloth/studio/models"),
            ("Unsloth Studio", ".unsloth/studio/library"),
            ("Unsloth Studio", ".unsloth/studio/exports"),
            ("LM Studio", ".lmstudio/models"),
            ("LM Studio", ".cache/lm-studio/models"),
        ] {
            list.push((name.into(), home.join(path)));
        }
    }
    list
}

fn is_model(path: &Path) -> bool {
    is_gguf(path) || is_folder(path)
}

/// A folder of safetensors, as Hugging Face and MLX publish a model.
fn is_folder(path: &Path) -> bool {
    let has = |name: &str| path.join(name).is_file();
    has("config.json") && (has("model.safetensors") || has("model.safetensors.index.json"))
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        && path.is_file()
}

/// `foo-00002-of-00003.gguf` is a part of the model that `foo-00001-of-00003.gguf` starts.
/// A module takes the path of the first part and finds the others by name.
fn is_later_part(path: &Path) -> bool {
    let number = |s: &str| {
        (s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().unwrap_or(0))
    };
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(|stem| {
            let (rest, parts) = stem.rsplit_once("-of-")?;
            let (_, part) = rest.rsplit_once('-')?;
            Some(number(part)? > 1u32 && number(parts)? > 1)
        })
        .unwrap_or(false)
}

fn find(query: &str, cwd: &Path, roots: &[(String, PathBuf)]) -> Result<Vec<Candidate>> {
    if query.is_empty() {
        return Err("Specify a model name or path".into());
    }
    let path = cwd.join(query);
    if is_model(&path)
        && (query.contains('/')
            || fs::read_dir(cwd)
                .is_ok_and(|mut dir| dir.any(|entry| entry.is_ok_and(|e| e.file_name() == query))))
    {
        return Ok(vec![Candidate::new(
            path,
            if query.contains('/') {
                "Explicit path"
            } else {
                "Current directory"
            },
        )]);
    }
    if query.contains('/') {
        return Err(format!(
            "Check the path {}. A model is a GGUF file, or a folder with config.json and model.safetensors",
            path.display()
        ));
    }
    // A GGUF comes before every folder, so that other copies of a model do not make its name
    // ambiguous.
    let mut matches = BTreeMap::new();
    let mut best = (true, u8::MAX);
    let mut paths = vec![("Current directory".to_string(), cwd.to_owned())];
    paths.extend_from_slice(roots);
    for (i, (library, root)) in paths.iter().enumerate() {
        let mut dirs = vec![root.clone()];
        while let Some(dir) = dirs.pop() {
            let Ok(entries) = fs::read_dir(dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let folder = is_folder(&path);
                if !folder && entry.file_type().is_ok_and(|t| t.is_dir()) {
                    if i != 0 && !entry.file_name().to_string_lossy().starts_with('.') {
                        dirs.push(path)
                    }
                    continue;
                }
                if !folder && (!is_gguf(&path) || is_later_part(&path)) {
                    continue;
                }
                let Ok(meta) = path.metadata() else { continue };
                let item = Candidate::new(path, library);
                let Some(score) = item.score(query) else {
                    continue;
                };
                let rank = (folder, score);
                if rank < best {
                    matches.clear();
                    best = rank
                }
                if rank == best {
                    matches.entry((meta.dev(), meta.ino())).or_insert(item);
                }
            }
        }
    }
    let mut list: Vec<_> = matches.into_values().collect();
    if list.is_empty() {
        let folders = paths
            .iter()
            .map(|(_, p)| p.display().to_string())
            .collect::<Vec<_>>()
            .join("\n  ");
        return Err(format!("Try a more specific name or lwie -m ./model.gguf. Searched for {query:?} in\n  {folders}"));
    }
    list.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(list)
}

pub fn resolve(query: &str) -> Result<Candidate> {
    let mut list = find(
        query,
        &env::current_dir().map_err(|e| e.to_string())?,
        &roots(),
    )?;
    if list.len() == 1 {
        return Ok(list.remove(0));
    }
    for (i, item) in list.iter().enumerate() {
        eprintln!("  {}. {}", i + 1, item.label())
    }
    if !io::stdin().is_terminal() {
        return Err("Several models matched. Use -m with one of the full paths above".into());
    }
    eprint!("Choose a model [1-{}]: ", list.len());
    io::stderr().flush().map_err(|e| e.to_string())?;
    let mut s = String::new();
    io::stdin().read_line(&mut s).map_err(|e| e.to_string())?;
    let index = s
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|i| (1..=list.len()).contains(i))
        .ok_or("Choose a listed number")?;
    Ok(list.remove(index - 1))
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    #[test]
    fn exact_first_preserve_separators() {
        let folder = std::env::temp_dir().join(format!("lwie-lookup-{}", std::process::id()));
        let library = folder.join("library");
        let cwd = folder.join("caller");
        fs::create_dir_all(library.join("variants")).unwrap();
        fs::create_dir_all(&cwd).unwrap();
        for path in [
            "Foo-9B-Q8.gguf",
            "Foo 9B-Q8.gguf",
            "Foo-9B.gguf",
            "variants/foo-9b.gguf",
        ] {
            fs::write(library.join(path), b"test").unwrap();
        }
        let roots = vec![("test".into(), library.clone())];
        let query = |q: &str| {
            find(q, &cwd, &roots)
                .unwrap()
                .into_iter()
                .map(|m| m.path)
                .collect::<Vec<_>>()
        };
        assert_eq!(query("Foo-9B.gguf"), [library.join("Foo-9B.gguf")]);
        assert_eq!(query("FOO-9B.GGUF").len(), 2);
        assert_eq!(query("foo 9b"), [library.join("Foo 9B-Q8.gguf")]);
        assert_eq!(query("foo-9b"), [library.join("variants/foo-9b.gguf")]);
        assert_eq!(query("FOO").len(), 4);
        assert!(find("./Foo-9B.gguf", &cwd, &roots).is_err());
        fs::write(cwd.join("Foo-9B.gguf"), b"test").unwrap();
        assert_eq!(query("Foo-9B.gguf"), [cwd.join("Foo-9B.gguf")]);
        assert_eq!(query("foo-9b.gguf"), [library.join("variants/foo-9b.gguf")]);
        symlink(library.join("Foo-9B-Q8.gguf"), cwd.join("also-Q8.gguf")).unwrap();
        assert_eq!(query("Q8").len(), 2);
        assert!(find("foo_9b", &cwd, &roots).is_err());
        fs::remove_dir_all(folder).unwrap();
    }
    #[test]
    fn a_name_selects_the_first_part_of_a_model() {
        let folder = std::env::temp_dir().join(format!("lwie-parts-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let first = folder.join("Foo-35B-00001-of-00002.gguf");
        let second = folder.join("Foo-35B-00002-of-00002.gguf");
        let similar = folder.join("Bar-2-of-3.gguf");
        for path in [&first, &second, &similar] {
            fs::write(path, b"test").unwrap();
        }
        let roots = [("test".into(), folder.clone())];
        let query =
            |q: &str| find(q, Path::new("/nowhere"), &roots).map(|found| found[0].path.clone());
        assert_eq!(
            find("foo-35b", Path::new("/nowhere"), &roots)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(query("foo-35b").unwrap(), first);
        assert_eq!(query("bar").unwrap(), similar);
        // A path still names any file, so the module can say what is wrong with it.
        assert_eq!(query(second.to_str().unwrap()).unwrap(), second);
        fs::remove_dir_all(folder).unwrap();
    }
    #[test]
    fn a_name_selects_a_folder_when_no_gguf_has_it() {
        let folder = std::env::temp_dir().join(format!("lwie-folders-{}", std::process::id()));
        let cwd = folder.join("caller");
        let root = folder.join("library");
        let snapshot = root.join("models--Maker--Foo-9B-MLX/snapshots/abc");
        let local = root.join("maker/Bar-9B-MLX");
        for (path, weights) in [
            (&snapshot, "model.safetensors.index.json"),
            (&local, "model.safetensors"),
            (&cwd.join("Here-MLX"), "model.safetensors"),
        ] {
            fs::create_dir_all(path).unwrap();
            fs::write(path.join("config.json"), "{}").unwrap();
            fs::write(path.join(weights), "").unwrap();
        }
        fs::create_dir_all(root.join("Foo-9B-MLX-unfinished")).unwrap();
        let roots = [("test".into(), root.clone())];
        let query = |q: &str| {
            find(q, &cwd, &roots).map(|found| found.into_iter().map(|m| m.path).collect::<Vec<_>>())
        };
        assert_eq!(query("foo-9b").unwrap(), [snapshot]);
        assert_eq!(query("bar-9b").unwrap(), std::slice::from_ref(&local));
        assert_eq!(query(local.to_str().unwrap()).unwrap(), [local]);
        assert_eq!(query("Here-MLX").unwrap(), [cwd.join("Here-MLX")]);
        assert_eq!(query("here").unwrap(), [cwd.join("Here-MLX")]);
        assert!(query("maker").is_ok_and(|found| found.len() == 1));
        let error = query("./library").unwrap_err();
        assert!(error.contains("config.json"), "{error}");
        // The exact name of a folder gives way to a fragment of a GGUF.
        let gguf = root.join("Foo-9B-MLX-Q8_0.gguf");
        fs::write(&gguf, b"test").unwrap();
        assert_eq!(query("Foo-9B-MLX").unwrap(), [gguf]);
        fs::remove_dir_all(folder).unwrap();
    }
    #[test]
    fn gguf_header_supplies_a_literal_display_name() {
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(12u64.to_le_bytes());
        bytes.extend(b"general.name");
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(10u64.to_le_bytes());
        bytes.extend(b"Example 9B");
        assert_eq!(display_name(&bytes).unwrap(), "Example 9B");
        assert_eq!(display_name(&bytes[..22]), None);
    }
}
