# Show the reasoning apart from the answer in the console

[Issue 300](https://github.com/ddonofrio/lwie/issues/300). `lwie --console` with Qwen4 printed `</think>` stuck to the answer. The HTTP routes ask the module to mark the reasoning and split it, and the local `chat` operation passed the raw text on.

[The operation](../../daemon/src/control.rs) now asks for the mark too and uses the same split. Its events carry `reasoning` beside `text`. [The console](../../cli/src/console.rs) is its only client in the repository. It prints the reasoning, a blank line and the answer, dims the reasoning in a terminal, and sends it back as `reasoning_content` with the history.

Qwen3.5 does not mark its reasoning, so its replies keep `</think>` in the text, as they do over HTTP.

The [service test](../../scripts/service_test.py) asks the fixture through the console for a reply with reasoning whose end mark is cut in two. Generation is unchanged, so nothing was timed. It was not tried with the real model.
