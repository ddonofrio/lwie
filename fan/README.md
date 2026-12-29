# Fan at its maximum while the model works

The GPU of a Mac slows down when it is hot, and macOS raises the fan too late to prevent it. `lwie-fan` is a small helper that holds the fan at its maximum while `lwied` answers requests. It is worth up to 8.6% of the time of sustained long prompts, and nothing on a first cold one ([TESTBED-01](../.agents/investigations/testbed-01.md)).

**LWIE asks for it by default. macOS lets only root set the fan, so the helper has to be installed once.** Without it LWIE works as before, and `lwie status` says why the fan is automatic. LWIE itself never asks for a password.

## Install

From a checkout of LWIE, with the installed `lwied` on the path:

```sh
cargo build --release --locked -p lwie-fan
sudo target/release/lwie-fan install "$(command -v lwied)"
```

The helper accepts one program and one user: that `lwied`, and the user who ran `sudo`. LWIE builds have no signature of a developer, so the helper knows them by their exact build. **Install it again after you build or update `lwied`.** Until then `lwie status` says that the helper does not know this one.

```sh
target/release/lwie-fan read           # each fan, and who sets it; needs no right
sudo target/release/lwie-fan remove    # gives the fan back and deletes every file
```

`install` writes these files, and `remove` deletes them:

| File | Content |
| --- | --- |
| `/Library/PrivilegedHelperTools/io.github.ddonofrio.lwie-fan` | The helper |
| `/Library/LaunchDaemons/io.github.ddonofrio.lwie-fan.plist` | Tells launchd to run it as root |
| `/Library/Application Support/lwie-fan/` | The accepted program and user, and a mark while the fan is held |
| `/Library/Logs/lwie-fan.log` | Each change of state, and each refused client |

## When the fan is held

- From the start of a reply or an embedding until two minutes after the last one, for every model and module, while a model is loaded. The next request of a conversation then starts on a cooler chip.
- Releasing the model gives the fan back within a second.
- **On battery the fan stays automatic.**
- To turn it off, set `"fan": {"hold": false}` in the [local policy](../daemon/README.md#local-policy). It applies at `reload`, without a restart.

A fan at its maximum is loud and draws a little power. On the Mac mini with M5 Pro it turns at 4,900 rpm, against 1,000 at rest.

## How it goes back

The request is a connection. The helper holds the fan while at least one is open, reads no command and accepts no speed.

| What happens | What the helper does |
| --- | --- |
| `lwied` stops, crashes or is killed | macOS closes the connection, and the fan goes back |
| The helper ends or is updated | It gives the fan back first |
| The helper crashes or is killed | launchd starts it again, and the mark tells it to give the fan back before anything else. `lwied` then asks again |
| The controller refuses a release | The helper tries again every second, and says so. The mark stays until the fan reads as automatic |
| The Mac restarts or loses power | The same, at the start of the system |
| The Mac sleeps, or macOS takes the fan back | The helper sets it again if it is still wanted, five times at once and then after half a minute, as after an error |
| Another program sets the fan before or during a hold | It keeps the fan. The helper steps back until the next hold |

A program that also wants exactly the maximum cannot be told apart from the helper, and loses it at the release. The [benchmark tool](../benchmarks/steady.md) is one: it takes the fan again within a second, but wait two minutes after the last request, or turn the hold off, before you start it.

## Interfaces

macOS has no public interface for the fan. [The helper](src/macos/smc.rs) uses the `AppleSMC` service of IOKit and the keys `F0md`, `F0Tg` and `F0Mx`, which Apple does not document. It checks the type of each key, reads back what it wrote, and leaves the fan automatic if anything differs. The keys were tried on the Mac mini with M5 Pro alone. M3 and M4 need another key first, so the helper reports an error there and leaves the fan automatic. [FAN-01](../.agents/investigations/fan-01.md) compares the other settings and ways.

The check of the program keeps the fan to `lwied`. It is no wall against the user who installed it, who can run that `lwied` with other settings, and all that anyone can gain is a loud fan.

The helper checks the user of a connection with `getpeereid`, and its program with the Security framework by the audit token of the process.

[`Keeper`](src/keeper.rs) and [the server](src/server.rs) know nothing of macOS. Another system needs its own `Fans`, its own check of the client and its own installation.

## Tests

```sh
cargo test -p lwie-fan                              # with fans of the test
cargo build --workspace && python3 -B scripts/service_test.py    # the daemon against a socket of the test
```
