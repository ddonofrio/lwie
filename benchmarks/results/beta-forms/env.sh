# The folders of the Mac mini, for run.sh. Set your own.
export OUT=$HOME/lwie-beta-forms PYTHONDONTWRITEBYTECODE=1
export GGUF=/private/var/tmp/lwie-v5/default/model.gguf HEAD=/private/var/tmp/lwie-v5/default/nextn-only.gguf
export MODEL=$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
export DRAFT=$HOME/code/lwie/.build/qwen4-drafts-evidence/incoai LONG=$HOME/lwie-prompt-results/turn-1/long.txt
I=/private/var/tmp/lwie-v5/inputs/individual
export IDS_10=$I/code-10000-lane1.json IDS_50=$I/code-50000-lane1.json
export INPUTS=$I/prose-10000-lane1-d.json,$I/conversation-10000-lane1-d.json,$I/code-10000-lane1.json
export OLD=$HOME/lwie-joined SEQUENCES=$HOME/lwie-speculation-results/sequences.txt
export READER_INPUTS="$I/prose-10000-lane1.json $I/conversation-10000-lane1.json $I/prose-10000-lane1-d.json $I/conversation-10000-lane1-d.json $I/code-10000-lane1.json $I/code-50000-lane1.json $I/code-100000-lane1.json"
# The recorded replies to the prompts of issue 42: prose, then code
export SHORT=$OUT/short.txt OLD_HEADS=/private/tmp/lwie-162
export AHEAD=$HOME/lwie-ahead
# Three texts a kind for issue 294
T=/private/tmp/lwie-forms/benchmarks/results/beta-forms/texts
export REQUEST_INPUTS="$I/prose-10000-lane1-d.json $T/prose-novel.txt $T/prose-essay.txt $I/conversation-10000-lane1-d.json $T/conversation-novel.txt $T/conversation-guide.txt $I/code-10000-lane1.json $I/code-10000-lane2.json $I/code-10000-lane3.json"
export PYTHON=$HOME/code/lwie/.build/qwen4-drafts-evidence/venv/bin/python
export BLOCK_DATA=$HOME/code/lwie/.build/issue-121
