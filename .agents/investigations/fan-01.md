# FAN-01 · Let LWIE hold the Mac in its fastest state

**Status.** Open · **Stage.** Validation · **Scope.** `lwied` on Apple M5 Pro · **Opened.** 2026-12-29

## Reason

The maintainer asked in [issue #209](https://github.com/ddonofrio/lwie/issues/209) that LWIE puts the Mac in its fastest state by itself while it serves, and gives back what it changed. On 2026-12-29 the maintainer added that it is on by default, with the fan at its maximum during any inference on M5.

## Explanation

The GPU slows at about 101 °C, and the automatic fan needs about two minutes to reach full speed. [TESTBED-01](testbed-01.md) measured what each setting is worth on the Mac mini.

| Setting | Gain | Interface to change it | Right | Verdict |
| --- | --- | --- | --- | --- |
| Fan at its maximum | Up to 8.6% of the time in sustained prompts of 32,000 tokens, none on a first cold one | `AppleSMC` user client of IOKit, keys `F0md`, `F0Tg`, `F0Mx`. Undocumented | root | **Held** |
| Power mode High against Automatic | None shown | `IOPMSetPMPreferences`, private | root | Left out by the stop rule |
| Low Power Mode off | Low Power takes about twice the time | The same | root | Left to the user, who chose it |
| Fixed GPU clock | Not measured | None for a program, by Apple's own answers in the issue | | No correct way |
| Idle sleep while serving | It is no gain in speed | `IOPMAssertionCreateWithName`, public | none | Outside this question |

### The right to set the fan

| Way | Verdict |
| --- | --- |
| A LaunchDaemon that an explicit step installs, reached over a Unix socket | **Chosen.** It works for a command line program that is built from source |
| `SMAppService.daemon` | It registers a daemon from inside an application bundle, which LWIE does not have |
| XPC in place of the socket | It gives the same check of the caller, and needs a launchd name and Apple's block interface. The audit token of a Unix socket gives the check without them |
| `lwied` as root | It would give the HTTP server and every module all rights for one key of the fan |

### Design

- The connection is the request. A process that dies closes it, so the fan goes back without any action of `lwied`, and connections count the holders.
- The caller is the program that the installation named: by its signer if it has one, and otherwise by its exact build. The socket belongs to the user who installed it.
- A mark on disk exists before the fan is touched. A helper that finds it at its start gives the fan back.
- The previous state is always automatic, because a fan that another program sets is left alone.
- **During work and two minutes after it, and not while a model is only loaded**, as the issue first said. A loaded model can stay for days, and an idle GPU gains nothing from a loud fan. The two minutes were chosen, not measured.

## Evidence

- [The helper and its guide](../../fan/README.md), [its tests](../../fan/tests/helper.rs), [the client in the daemon](../../daemon/src/fan.rs)
- [TESTBED-01](testbed-01.md) for the gain
- A run in the foreground on the Mac mini, with a crash of each side: [the note](../notes/2026-12-29-fan-helper.md)
- **Missing.** The installation, the start by launchd, a restart and a sleep. The gain through `lwied` with the helper.

## History

- 2026-12-29 · Opened with the design and the implementation, after the measurements of TESTBED-01.
- 2026-12-29 · The helper held the fan and gave it back in every case of a run in the foreground. The controller shows a new speed only after 20 to 200 ms, so the helper waits for it.

## Next step

Install the helper on the Mac mini and try a restart and a sleep. Then time sustained prompts through `lwied` with the hold on and off. Reopen the verdict on the power mode only if a test with the fan held shows a gain.
