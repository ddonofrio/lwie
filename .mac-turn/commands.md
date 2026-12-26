# Mac turn for issues 223 and 224: 25 + 13 + 20 minutes

Files come from the commit "Files of the Mac turn" of `claude/project-thread-rz85hu`. The Mac needs no other thread's engine running. Keep everything in ~/lwie-matrix. Delete nothing else.

## 0. Setup and builds (no timing, before the turn if the Mac allows it)

```sh
set -eu
ROOT=$HOME/lwie-matrix; mkdir -p "$ROOT"; cd "$ROOT"
test -d src || git clone https://github.com/ddonofrio/lwie src
git -C src fetch origin claude/project-thread-rz85hu
MT=$(git -C src log -1 --format=%H --grep='^Files of the Mac turn' origin/claude/project-thread-rz85hu)
mkdir -p turn; git -C src archive "$MT" .mac-turn | tar -xf - -C turn --strip-components 1
git -C src checkout -q --detach origin/claude/project-thread-rz85hu
git -C src fetch "$ROOT/turn/wide.bundle" wide:wide
test -d wide || git -C src worktree add ../wide wide

export WORK=/private/var/tmp/lwie-v4.heVr9bPl
. /private/var/tmp/lwie-v4.env            # BENCHPY; read it first
export V4=/private/var/tmp/lwie-v4-src    # checkout of PR 222
export LWIE_TEST_GGUF=$WORK/plain/model.gguf LWIE_MTP_GGUF=$WORK/heads/head.gguf
OUT=/private/var/tmp/lwie-matrix-out; mkdir -p "$OUT"
for t in src wide; do (cd $t/modules/apple-m5-pro/qwen3.5/compute && cargo test --release --lib --no-run); done
```

## 1. Shapes (7 min)

```sh
cd "$ROOT/src" && sh ../turn/turn.sh "$OUT/223" shapes
```

Report `$OUT/223/summary.txt` and every `place-*.judged.json` and `wide-*.judged.json` whole. The thread then puts the shapes in `EIGHT` (and `SIXTEEN` for 224), pushes, and gives the revision.

## 2. Whole steps, first choices, answers (17 min)

```sh
cd "$ROOT/src" && git fetch origin claude/project-thread-rz85hu && git checkout -q --detach origin/claude/project-thread-rz85hu
sh ../turn/turn.sh "$OUT/223" steps
export OURS=$ROOT/src
"$BENCHPY" -B ../turn/beside.py build "$OUT/beside-223"
"$BENCHPY" -B ../turn/beside.py answers "$OUT/beside-223"
```

## 3. Beside llama.cpp without MTP (13 min), only if step 2 wins

```sh
"$BENCHPY" -B ../turn/beside.py run "$OUT/beside-223"
```

## 4. Issue 224 (20 min)

```sh
cd "$ROOT/wide/modules/apple-m5-pro/qwen3.5/compute"
cargo test --release --lib -- --ignored --nocapture --test-threads=1 group_tails_of_eight d02_paired_draft_tails 2>&1 | tee "$OUT/224-bits.log"
cd "$ROOT/wide" && RUNS="1 2" CONTEXTS=512 LWIE_MATRIX_HOLDS= sh ../turn/turn.sh "$OUT/224" steps
export OURS=$ROOT/wide
"$BENCHPY" -B ../turn/beside.py build "$OUT/beside-224"
"$BENCHPY" -B ../turn/beside.py run-mtp "$OUT/beside-224"
```

## 5. End

```sh
cd "$ROOT/src" && PYTHONPATH=$PWD/benchmarks python3 -m tools.steady release
```

## How the form is chosen (coordinator, 2026-12-26)

Among the forms that keep 98% of the first choices and beat llama.cpp's step of 51.8 ms at eight requests of 10K, take the one that rounds least, even if another is faster.
