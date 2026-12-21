# Developing the fixture

Run `cargo build --workspace` and `python3 -B scripts/service_test.py`. Use an isolated temporary directory for the two synthetic inputs. Exercise the same [native interface](../../module-api/README.md) as a device module. Keep hardware evidence separate from these protocol tests.
