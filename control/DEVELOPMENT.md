# Developing local control

Run `cargo test -p lwie-control` and `cargo check -p lwie --features service`. Keep the client independent of native inference and HTTP libraries. Exercise a private directory per test, validate each permission separately and check the previous policy after a rejected change.

A connection carries one newline-terminated JSON request with an `op` field. The daemon sends progress objects followed by a single `result` or `error` envelope. Treat socket access as operator authority for policy changes. Apply the selected key checks before model commands. Restrict key material to the credential file, process environment and private command envelope.
