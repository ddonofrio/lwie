#!/bin/sh
# sh run.sh: device tests of the client changes and the walk of the Qwen4 guide.
# Every step writes a log in ~/lwie-clients-results, and a failure does not stop the next.
set -u
WORK=$HOME/lwie-clients; OUT=$HOME/lwie-clients-results; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
step() { name=$1; shift; start=$(date +%s); "$@" >"$OUT/$name.log" 2>&1; echo "$name exit $? after $(($(date +%s) - start)) s" | tee -a "$OUT/summary.txt"; }
COMPUTE=$WORK/modules/apple-m5-pro/qwen4/compute
tests() { cd "$COMPUTE" && cargo test --locked --release "$@" -- --test-threads=1 --nocapture; }
service() { cd "$WORK" && cargo build --release --locked -p lwie-cli -p lwied -p lwie-module-qwen4; }
install_it() {
  cd "$WORK" && install -d -m 755 "$LWIE_BIN" && install -m 755 target/release/lwie target/release/lwied "$LWIE_BIN/" &&
  install -m 644 target/release/liblwie_module_qwen4.dylib "$LWIE_BIN/"
}
step build-service service
step head_parts tests --test head_parts
step output tests --test output
step verify tests --test verify
export QWEN4="$HOME/lwie-clients-guide/model" LWIE_HOME="$HOME/lwie-clients-guide/home" LWIE_BIN="$HOME/lwie-clients-guide/bin"
unset LWIE_PROFILE_DIR
mkdir -p "$QWEN4"; install -d -m 700 "$LWIE_HOME"
for part in 1 2; do name=Qwen4-35B-A3B-UD-IQ4_XS-0000$part-of-00002.gguf; ln -sf "/Users/diego/code/splash/models/gguf/$name" "$QWEN4/$name"; done
[ -e "$QWEN4/dflash2" ] || ln -s /Users/diego/code/lwie/.build/qwen4-drafts-evidence/incoai "$QWEN4/dflash2"
step install install_it
export PATH="$LWIE_BIN:$PATH" MODEL="$QWEN4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
if lsof -nP -iTCP:8080 -sTCP:LISTEN; then echo "port 8080 is in use, the walk stops" | tee -a "$OUT/summary.txt"; exit 1; fi
step help lwie -m "$MODEL" --help
# The first load shows its log until Ctrl+C, so it runs apart and the walk waits for the catalog.
lwie -m "$MODEL" >"$OUT/load.log" 2>&1 & LOG=$!
step walk python3 "$HERE/walk.py" "$OUT"
kill -INT $LOG 2>/dev/null
step status lwie status
step footprint sh -c 'footprint -p "$(pgrep -x lwied)" | head -20; sysctl vm.swapusage'
step eject lwie eject qwen4-35b-a3b
lwie -m "$MODEL" --set draft=off --set memory-ceiling=18000000000 >"$OUT/load-other.log" 2>&1 & LOG=$!
step walk-other python3 "$HERE/walk.py" "$OUT" short
kill -INT $LOG 2>/dev/null
step status-other lwie status
step eject-other lwie eject qwen4-35b-a3b
step stop lwie stop
step splash sh -c 'cd /Users/diego/code/splash && git rev-parse HEAD && sed -n 113,143p runtime/ops/Sampling.cpp'
du -sh "$WORK/target" "$COMPUTE/target" >>"$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"; grep -h "^FAIL\|^ok\|test result\|panicked" "$OUT"/*.log
