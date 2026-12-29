//! `lwie-fan`: the helper that launchd runs as root, and the step that installs it.

#[cfg(target_os = "macos")]
mod macos;

fn main() {
    #[cfg(target_os = "macos")]
    let result = macos::run();
    #[cfg(not(target_os = "macos"))]
    let result: lwie_fan::Result<()> = Err("The fan helper needs macOS".into());
    if let Err(error) = result {
        eprintln!("lwie-fan: {error}");
        std::process::exit(1);
    }
}
