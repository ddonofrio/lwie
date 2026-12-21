"""Prepare isolated diagnostic source copies. This tool does not build or run them."""

import argparse
import shutil
from pathlib import Path

from tools.metrics import require

CANDIDATE = "a8eb13d0255e0100f3be0251149dcc1d5dc3f376"
REFERENCE = "90e0a7e5fd2ea73707fb7364d315ad538c88de9c"
MODEL = Path("modules/apple-m5-pro/qwen3.5")


def insert_once(source, anchor, addition):
    require(source.count(anchor) == 1, f"Unique source anchor: {anchor.strip()}")
    return source.replace(anchor, anchor + addition, 1)


def instrument(work, destination):
    require(not destination.exists(), "Use a fresh destination outside the live and archived sources")
    protected = (work / CANDIDATE, work / REFERENCE)
    require(
        not any(destination.resolve().is_relative_to(root.resolve()) for root in protected),
        "Preserve the original source archives",
    )
    # Use the same Rust and stock adapter source archives that built the original arms.
    lw = destination / "lwie"
    shutil.copytree(work / CANDIDATE, lw, symlinks=True, ignore=shutil.ignore_patterns("target"))
    stock = destination / "stock"
    stock.mkdir()
    for name in ("llama.cpp", "build-llama.sh"):
        shutil.copyfile(work / REFERENCE / "benchmarks" / "adapters" / name, stock / name)
    native = lw / MODEL / "compute" / "src" / "native_model.rs"
    fragment = Path(__file__).with_name("score_probe.rs")
    native.write_text(native.read_text() + "\n" + fragment.read_text())
    plugin = lw / MODEL / "plugin" / "src" / "metal.rs"
    source = insert_once(
        plugin.read_text(),
        '        let reset_start = native_phase_clock(measured && self.used);\n',
        '        let score_probe_reset = self.used;\n',
    )
    source = insert_once(source, "        let reason = loop {\n", '''            if input.len() == 10_000 && max == 1_024 && count == 770 {
                let ids = [49813, 29262];
                let (kept_bits, score_bits) = self.model.diagnostic_vocab_scores(ids)?;
                eprintln!("score-probe {}", json!({
                    "visit": if score_probe_reset { "reset" } else { "first" },
                    "index": count, "position": self.model.position(), "selected": id,
                    "ids": ids, "score_bits": score_bits, "kept_bits": kept_bits,
                }));
            }
''')
    plugin.write_text(source)
    stock_adapter = stock / "llama.cpp"
    source = insert_once(stock_adapter.read_text(), "#include <ctime>\n", "#include <cstring>\n")
    source = insert_once(
        source,
        "            llama_token id = llama_sampler_sample(sampler.get(), ctx, lane.logit);\n",
        '''            if (n == 10000 && budget == 1024 && count == 1 && step == 770) {
                const float * logits = llama_get_logits_ith(ctx, lane.logit);
                check(logits != nullptr, "Read original stock logits");
                uint32_t scores[2]{};
                static_assert(sizeof(float) == sizeof(uint32_t), "FP32 score bits");
                std::memcpy(&scores[0], &logits[49813], sizeof(float));
                std::memcpy(&scores[1], &logits[29262], sizeof(float));
                std::cerr << "score-probe " << json({
                    {"visit", reset ? "reset" : "first"}, {"index", step},
                    {"position", n + step}, {"selected", id}, {"ids", {49813, 29262}},
                    {"score_bits", {scores[0], scores[1]}}
                }).dump() << std::endl;
            }
''',
    )
    stock_adapter.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    instrument(args.work, args.destination)
