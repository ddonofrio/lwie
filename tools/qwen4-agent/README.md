# Qwen4 on LWIE as a coding agent

A development tool for one machine, the Mac mini with M5 Pro of the maintainer. It lives on its own branch and does not go to `main`. [The ticket](https://github.com/ddonofrio/lwie/issues/305) has the functional test.

LWIE serves the model. Kilo 7.11, a fork of [OpenCode](https://opencode.ai), gives it the tools of an agent: read, edit and run. The script takes the Kilo that the VS Code extension brings, so nothing has to be installed.

```sh
tools/qwen4-agent/qwen4-agent build            # LWIE at origin/main, or name a commit
tools/qwen4-agent/qwen4-agent up               # Qwen4 with 128K of context, on port 8080
tools/qwen4-agent/qwen4-agent hello            # one question, without the agent
tools/qwen4-agent/qwen4-agent run pong "Write a Pong game in one HTML file, pong.html"
tools/qwen4-agent/qwen4-agent again pong "The ball goes through the left paddle. Correct it"
tools/qwen4-agent/qwen4-agent down             # frees the memory and the lock
```

Everything it writes is under `~/lwie-agent`: the checkout in `src`, the programs in `bin`, the results in `work/TASK`, the service in `lwie` and the state of the agent in `private`. To remove it, run `down`, then `git worktree remove ~/lwie-agent/src`, and delete the folder.

## What to know

- **It never runs beside a measurement.** `build` and `up` take `/private/tmp/lwie-native-$UID.lock`, the lock of the benchmark tools, and stop if another job holds it. Not every measurement takes that lock, so they also stop if they see one of its programs. They cannot see the pause between two runs of a chain: ask the other threads first. While Qwen4 is up, a measurement cannot start.
- **Settings.** The defaults of the module are the fastest verified ones, draft included. The script adds `prefix-snapshots=3`, so that a turn after a tool call reads only what is new. That costs 0.5% of the rate at 32,000 tokens.
- **The fan helper is not installed by it**, because that needs `sudo` and names one exact build. Without it the agent works the same, and long work can be up to 8.6% slower. [Its guide](../../fan/README.md) has the command, for `~/lwie-agent/bin/lwied`.
- **The agent asks for no permission**, so [a sandbox](agent.sb) holds it: it writes only in the folder of its task and its private one, cannot read the rest of the home folder, and reaches no address but this Mac. It gets no key and none of the settings of the usual Kilo, so it cannot use a paid model.
- **One request at a time.** A second agent waits for the first.
- [The configuration](agent.json) gives the client 131,056 tokens, what the model holds with a context of 131,072. Port 8081 is for embeddings only.
