# Keep local inputs and build products private

The [Git exclusions](../../.gitignore) separated model weights, measurements, credentials and build outputs from reviewable sources. The [editor defaults](../../.editorconfig) and [Git attributes](../../.gitattributes) aligned text and binary handling. We checked positive and negative cases with `git check-ignore`, including the Rust lockfile and development notes.
