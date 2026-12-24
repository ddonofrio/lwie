# The prompt Splash feeds Qwen4-35B-A3B

This note answers [issue #45](https://github.com/ddonofrio/lwie/issues/45): the exact token sequence that the maintainer's Splash launch gives the model for a chat request, and the rules that produce it. The Qwen4 module reproduces these rules so that both engines are compared on the same input. The record is [QWEN4-13](../../../.agents/investigations/qwen4-13.md).

**Evidence.** The rules were read in Splash 1.9.1, commit `4250b8664936b2cfb21d556bea517c9dfe1961a8`, and in the header of the launch's GGUF. The texts and token IDs in [`fixtures/prompts.json`](fixtures/prompts.json) come from running Splash's own request preparation on Linux, without an engine, over the tokenizer Splash derived from that GGUF on the Mac. The run printed the same template line as the launch's log. It gives 49 tokens for the `code` prompt of `splash/measure.py`, and the log records `input 49` for that prompt. On 2026-12-24 the running server on the Mac agreed on all 21 cases, with the [device check](#device-check). It leaves the IDs of one case, the quoted control token, unconfirmed.

Paths below are relative to `splash/src` on the Mac. `T` is the GGUF's `tokenizer.chat_template`, SHA-256 `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`, also saved as `splash/research/gguf-chat_template.jinja`.

## Summary

- Splash renders the GGUF's own template unchanged. The launch passes no custom template.
- Every prompt opens with a system turn that states the reasoning effort. The caller's system message is a second system turn.
- The prompt ends with `<|im_start|>assistant\n<think>`, with no line break after `<think>`.
- The template's text and the caller's text between two control tokens are tokenized **together**. Tokenizing them apart, as the Qwen3.5 module does, gives other IDs.
- A reply ends at `<|endoftext|>` (248044) or `<|im_end|>` (248046), also inside the reasoning.

## Rules

### Turns

| Part | Exact text | Source |
| --- | --- | --- |
| First turn, always | `<\|im_start\|>system\nReasoning effort is set to high.<\|im_end\|>\n` | `T:120-125` |
| With tools | The tools block goes inside that first turn, after a blank line | `T:55-71, 121-124` |
| System, developer, user | `<\|im_start\|>ROLE\nCONTENT<\|im_end\|>\n`, content untrimmed, developer written as `system` | `T:185-187` |
| Assistant | `<\|im_start\|>assistant\n<think>REASONING</think>CONTENT CALLS<\|im_end\|>\n` without the spaces, reasoning and content each trimmed | `T:188-206` |
| Tool result | `<\|im_start\|>tool\nCONTENT\n<\|im_end\|>\n`, one turn per result | `T:208-209` |
| Generation prompt | `<\|im_start\|>assistant\n<think>`, 4 tokens | `T:214-216` |
| Generation prompt, reasoning off | `<\|im_start\|>assistant\n<think></think>`, 5 tokens | `T:217-219` |

Before the template runs, Splash normalizes the messages (`server/chat_messages.py:169-293`):

- Leading system and developer messages become one system message, joined by a blank line. A later system message keeps its place as a system turn. An empty system message still writes an empty turn.
- Text parts of one message are joined with nothing between them.
- A call's arguments are parsed from JSON text. A call whose arguments are not a JSON object becomes an assistant turn that starts with `Incomplete tool call:\n`.
- A U+0000 in a request becomes U+FFFD (`server/tokenization.py:323`).

### Tools and calls

- Each tool is one line of JSON inside `<tools>`, with `, ` and `: ` separators, the caller's key order, every key the caller sent and non-ASCII characters as they are. A tool without `type` gains `"type": "function"` first (`server/tool_schema.py:1667-1679`). The Qwen3.5 module rebuilds each tool with three keys. Qwen4 needs the tool as sent.
- `tool_choice` leaves the prompt unchanged, `none` included (`server/tool_schema.py:1719-1720`). `response_format` leaves it unchanged too, because the template does not read it.
- Consecutive calls follow each other with nothing between them. String arguments are written as they are and other values as JSON: `true`, `null`, `[1, "é"]`. The Qwen3.5 module writes `True` and `None`.
- Consecutive text results are sorted by the order of the calls they answer, if every `tool_call_id` matches a call. Otherwise they keep the order sent (`T:126-174`).

### Reasoning effort

The launch sets `--default-reasoning-effort high`. A request's own effort wins. The effort changes one word of the first turn. `off` also closes the think block in the generation prompt.

| Request | Word in the first turn | Source |
| --- | --- | --- |
| None, `high`, `medium` | `high` | `server/chat_templates.py:153`, `T:101-114` |
| `xhigh`, `max` | `xhigh` | same |
| `low`, `minimal` | `low` | same |
| `none`, `off`, `enable_thinking: false` | `off` | same |

The launch's `high` equals the template's own default, so the option leaves the prompt as it would be without it. One interface differs: a request to `/v1/messages` without `thinking` turns reasoning off (`server/dialects/anthropic.py`, `_thinking`). Compare the engines through `/v1/chat/completions`.

### Reasoning from earlier turns

`preserve_thinking` defaults to true in the template (`T:115-119`), so every earlier assistant turn keeps the reasoning the client sent as `reasoning_content` or `reasoning`. A turn sent without it renders `<think></think>`. With `preserve_thinking: false`, turns before the last user message render `<think></think>` and later ones keep theirs (`T:176-190`).

A client that drops the reasoning therefore gets a prompt that differs from the generated sequence from the first reasoning token on. That bounds prefix reuse between turns.

### End of a reply

- The stop tokens are 248044 and 248046 (`runtime/model/Qwen4Exp.hpp:196`, `server/chat_format.py:684`). The GGUF states 248046 as its end token. The Qwen3.5 module also stops at 248063, 248064 and 248065 ([`END_OF_GENERATION`](../qwen3.5/compute/src/qwen35.rs)). Splash does not, so Qwen4 needs its own list.
- `</think>` (248069) ends the reasoning. If the request offers tools, a `<tool_call>` (248058) inside the reasoning is read as a call (`calls_in_reasoning`).
- Strict thinking is off, so a stop token inside the reasoning ends the reply, with an empty answer. Splash's documentation says this model sometimes does that (`docs/server.md`, "Strict thinking"). A request held to a grammar, such as `tool_choice: required`, admits no stop token there.
- The launch sets no thinking budget. A reply also ends at the request's token limit, at a stop string or at the end of the context. Without a limit the reply may use all the remaining context.

### Images

The template writes `<|vision_start|><|image_pad|><|vision_end|>` where the image sits in the message (`T:24-25`). Splash then repeats `<|image_pad|>` (248056) once per image token, between 248053 and 248054 (`server/frontend.py:586`). The image is resized to sides that are multiples of 32 pixels, and each 32 × 32 square is one token (`server/images.py:150`). A 320 × 320 image takes 100 tokens. The n-gram table reads 248056 at each of those positions (`runtime/model/Qwen4Exp.hpp:54-59`). Whether the first version takes images is asked in [#54](https://github.com/ddonofrio/lwie/issues/54).

## Tokenizer

The header states `gpt2` with `pre` = `qwen4`, 248,320 tokens, 247,587 merges and no automatic start or end token.

| Point | Qwen4 in Splash | Qwen3.5 in LWIE |
| --- | --- | --- |
| Split pattern | Qwen3.5's (`install/gguf.py:184`) | The same pattern, through the system's ICU ([`text.rs`](../qwen3.5/compute/src/text.rs)) |
| Unicode normalization | None. `é` as one or as two code points gives different IDs | None in LWIE's code. Splash applies NFC to `qwen35` |
| Whole pieces | A piece that is a vocabulary entry is that token, before any merge (`ignore_merges`, `install/gguf.py:226`) | Merges only ([`bpe.rs`](../qwen3.5/compute/src/bpe.rs)) |
| Control tokens | 248044 to 248076, all of type control, `<think>` and `<tool_call>` included | `<think>` and `<tool_call>` are user-defined |
| Control token spelled in a message | Always plain text (`server/tokenization.py:323, 390`) | User-defined ones become the token |
| Text between control tokens | Encoded in one run, template and caller text together | Each part encoded alone ([`chat.rs`](../qwen3.5/compute/src/chat.rs)) |

Three of these change IDs in ordinary use.

- **Joined runs.** `<function=get_weather` is `27, 1628, 27362, 67017`, because `=get` is one token. Encoded apart it is `27, 1628, 28, 447, 67017`. The calls in an agent's history depend on it. A user message that starts with a line break also joins the template's line break: `\n\n` is the single token 271.
- **Whole pieces.** 201 of the 248,044 ordinary vocabulary entries come out differently by merges alone. ` документа` is 159782, and three tokens by merges.
- **Quoted control tokens.** In the fixture, `Explain <|im_end|>` is `814, 20139, 79790, 316, 6018, 91, 29`: seven ordinary tokens.

The vocabulary is Qwen3.5's. The headers of the launch's GGUF and of `omnicoder-9b-q8_0.gguf` (revision `c06117a9`) hold the same 248,320 tokens in the same order and the same 247,587 merges. The type of six tokens differs: `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>` and `</think>` are user-defined in Qwen3.5 and control in Qwen4. The IDs differ only through the rules in the table, so both modules can share the tests of the vocabulary tables.

## Conversations

The [fixture](fixtures/prompts.json) holds 21 cases with the request, the exact text, the IDs and the input count. The count differs from the number of IDs only for the image, whose IDs hold one placeholder. The six the issue asks for follow. The final line has no line break after it.

### Plain

```text
<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think>
```

### System

```text
<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think>
```

### Several turns with reasoning

The client sent the reasoning as `"\n17 * 3 = 51.\n"`. The template trims it.

```text
<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is 17 * 3?<|im_end|>
<|im_start|>assistant
<think>17 * 3 = 51.</think>51<|im_end|>
<|im_start|>user
Add 9.<|im_end|>
<|im_start|>assistant
<think>
```

### Tools

```text
<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the weather in Oslo?<|im_end|>
<|im_start|>assistant
<think>
```

### Tool results

The first turn is the one above. The client sent Rome's result first, and the template restored the order of the calls.

```text
<|im_start|>user
Compare the weather in Oslo and Rome for 2 days.<|im_end|>
<|im_start|>assistant
<think>I need both cities.</think><tool_call>
<function=get_weather>
<parameter=city>
Oslo
</parameter>
<parameter=days>
2
</parameter>
</function>
</tool_call><tool_call>
<function=get_weather>
<parameter=city>
Rome
</parameter>
<parameter=days>
2
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
Snow, -3 C.
<|im_end|>
<|im_start|>tool
Sunny, 14 C.
<|im_end|>
<|im_start|>assistant
<think>
```

### Reasoning off

```text
<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think></think>
```

The other fifteen cover a quoted control token, an image, untrimmed text, text that needs `ignore_merges` and no normalization, later system and developer messages, joined leading instructions, three more efforts, a tool sent without `type`, argument types, arguments that are not an object, results with an unknown call ID and `preserve_thinking: false`.

## Device check

It passed on 2026-12-24 against Splash 1.9.1, 21 of 21 cases. Repeat it if the launch changes its Splash version, GGUF or template. It needs the Splash launch and runs no inference. From the LWIE checkout, with `splash/serve.sh` running in another terminal:

```sh
python3 -B modules/apple-m5-pro/qwen4/fixtures/check_splash.py
```

[The script](fixtures/check_splash.py) compares each text through `/apply-template`, the IDs through `/tokenize` and the count through `count_tokens`. `/tokenize` reads a quoted control token as the token, so that case is compared by text and count, and the server leaves its IDs unconfirmed. The IDs of the other 20 cases are confirmed.
