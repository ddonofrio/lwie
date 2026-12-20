import Foundation
import Metal

// The blocked prefill's block attention (src/prefill_attention_block.metal)
// against a Float64 oracle and today's per-query kernel, with FP32 and FP16
// caches. Blocks start at position 0 and deep in the table, and straddle the
// kernel's key chunks and position tiles. Every cache slot past the block is
// NaN, so a read beyond a threadgroup's last position shows. Then, for some
// rows, every later slot of the block (later positions of the same block) is
// overwritten with large finite values: the row must come out bit-identical.
// Build and run from the repository root:
//   swiftc -O tests/prefill_attention_block_metal.swift -o /tmp/pab && /tmp/pab src
func check(_ condition: Bool, _ message: @autoclosure () -> String = "check failed") {
    if !condition { print(message()); fflush(stdout); exit(1) }
}
setvbuf(stdout, nil, _IOLBF, 0)
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
func source(_ name: String) -> String {
    try! String(contentsOf: directory.appendingPathComponent(name), encoding: .utf8)
}
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let legacyLibrary = try! device.makeLibrary(source: source("residual_rms.metal") + "\n" + source("prefill.metal"), options: nil)
// Positions per threadgroup and keys per chunk, read from src/metal.rs so the
// test covers the shipped geometry.
func constant(_ name: String) -> Int {
    let line = source("metal.rs").components(separatedBy: "\n").first { $0.contains("pub const \(name): u32 =") }!
    return Int(line.components(separatedBy: "=")[1].trimmingCharacters(in: CharacterSet(charactersIn: " ;")))!
}
let tileRows = constant("PREFILL_ATTENTION_BLOCK_ROWS"), chunk = constant("PREFILL_ATTENTION_BLOCK_KEYS")
let blockLibrary: MTLLibrary = {
    let defines = "#define LWIE_PREFILL_ATTENTION_BLOCK_ROWS \(tileRows)\n#define LWIE_PREFILL_ATTENTION_BLOCK_KEYS \(chunk)\n"
    do { return try device.makeLibrary(source: defines + source("prefill_attention_block.metal"), options: nil) }
    catch { print("block attention does not compile: \(error)"); exit(1) }
}()
func pipeline(_ library: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}

// Verify the late entry against the original entry from this same library and
// with the same argument bindings. One allocation set serves all test shapes.
func checkHeadMajorABI() {
    let boundaries = stride(from: 22528, through: 47104, by: 2048).map { ($0, 2048) }
    let edges = [(0, 1), (22527, 7), (22528, 8), (22529, 9), (22529, 2048), (47105, 9)]
    let cases = boundaries + edges
    let capacity = cases.map { $0 + $1 }.max()!
    let maxRows = 2048
    let guardBytes = 256
    func plane(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
    let query = plane(maxRows * 8192 * 4)
    let keys = plane(capacity * 1024 * 2), values = plane(capacity * 1024 * 2)
    let baselineOut = plane(maxRows * 4096 * 4 + guardBytes)
    let candidateOut = plane(maxRows * 4096 * 4 + guardBytes)
    var seed: UInt32 = 1254632
    func next() -> Float {
        seed = 1664525 &* seed &+ 1013904223
        return Float(seed >> 8) * (1.0 / 16777216.0) - 0.5
    }
    let q = query.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(maxRows * 8192) { q[i] = next() * 8 }
    for (index, cache) in [keys, values].enumerated() {
        let v = cache.contents().assumingMemoryBound(to: Float16.self)
        let scale: Float = index == 0 ? 2 : 8
        for i in 0..<(capacity * 1024) { v[i] = Float16(next() * scale) }
    }
    let baseline = pipeline(blockLibrary, "lwie_prefill_attention_block_half")
    let candidate = pipeline(blockLibrary, "lwie_prefill_attention_block_half_head_major")
    print("HEAD_MAJOR_TG baseline=\(baseline.staticThreadgroupMemoryLength) candidate=\(candidate.staticThreadgroupMemoryLength)")
    func capture(_ state: MTLComputePipelineState, _ output: MTLBuffer, _ first: Int, _ rows: Int) {
        memset(output.contents(), 0xaa, output.length)
        let cb = queue.makeCommandBuffer()!
        let encoder = cb.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(state)
        for (i, data) in [query, keys, values, output].enumerated() {
            encoder.setBuffer(data, offset: 0, index: i)
        }
        var params = (UInt32(first), UInt32(rows))
        encoder.setBytes(&params, length: 8, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: 4 * ((rows + tileRows - 1) / tileRows), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        check(cb.status == .completed, String(describing: cb.error))
        let count = rows * 4096
        let bits = output.contents().assumingMemoryBound(to: Float.self)
        check((0..<count).allSatisfy { bits[$0].isFinite }, "non-finite output at \(first)+\(rows)")
        let guardArea = output.contents().advanced(by: count * 4).assumingMemoryBound(to: UInt8.self)
        check((0..<guardBytes).allSatisfy { guardArea[$0] == 0xaa }, "output past extent at \(first)+\(rows)")
    }
    for (first, rows) in cases {
        capture(baseline, baselineOut, first, rows)
        capture(candidate, candidateOut, first, rows)
        check(memcmp(baselineOut.contents(), candidateOut.contents(), rows * 4096 * 4) == 0,
              "head-major result differs at \(first)+\(rows)")
        print("HEAD_MAJOR_EXACT first=\(first) rows=\(rows) floats=\(rows * 4096)")
    }
}

if CommandLine.arguments.dropFirst(2).first == "--head-major" {
    checkHeadMajorABI()
    exit(0)
}

let capacity = 3200
let maxBlock = 520
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
let qkv = buffer(maxBlock * 8192 * 4)
let keys32 = buffer(capacity * 1024 * 4), values32 = buffer(capacity * 1024 * 4)
let keys16 = buffer(capacity * 1024 * 2), values16 = buffer(capacity * 1024 * 2)
let legacyOut = buffer(maxBlock * 4096 * 4), blockOut = buffer(maxBlock * 4096 * 4), hiddenOut = buffer(maxBlock * 4096 * 4)

var rng: UInt32 = 2026
func random() -> Float {
    rng = rng &* 1664525 &+ 1013904223
    return Float(rng >> 8) / Float(1 << 24) - 0.5
}
let q = qkv.contents().assumingMemoryBound(to: Float.self)
let k32 = keys32.contents().assumingMemoryBound(to: Float.self)
let v32 = values32.contents().assumingMemoryBound(to: Float.self)
let k16 = keys16.contents().assumingMemoryBound(to: Float16.self)
let v16 = values16.contents().assumingMemoryBound(to: Float16.self)

func store(_ t: Int, _ i: Int, _ key: Float, _ value: Float) {
    let index = t * 1024 + i
    k32[index] = key; v32[index] = value
    k16[index] = Float16(key); v16[index] = Float16(value)
}

// A block of n query rows at positions first ..< first + n. With `peak`,
// query head 0 of row 0 meets one key at +60 and every other at -60.
func fill(_ first: Int, _ n: Int, peak: Bool) {
    for i in 0..<(n * 8192) { q[i] = random() * 8 }
    let q0 = (0..<256).map { q[$0] }
    let norm = q0.reduce(0) { $0 + $1 * $1 }
    for t in 0..<capacity {
        for i in 0..<1024 {
            var key = random(), value = random()
            if peak && i < 256 { key = q0[i] * 960 / norm * (t == first / 2 ? 1 : -1) }
            if t >= first + n { key = .nan; value = .nan }
            store(t, i, key, value)
        }
    }
}

func run(_ name: String, _ library: MTLLibrary, half: Bool, first: Int, n: Int, out: MTLBuffer, groups: Int, block: Bool) {
    let command = queue.makeCommandBuffer()!
    let e = command.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipeline(library, name + (half ? "_half" : "")))
    let (k, v) = half ? (keys16, values16) : (keys32, values32)
    for (i, b) in [qkv, k, v, out].enumerated() { e.setBuffer(b, offset: 0, index: i) }
    if block {
        var p: (UInt32, UInt32) = (UInt32(first), UInt32(n))
        e.setBytes(&p, length: 8, index: 4)
    } else {
        var f = UInt32(first)
        e.setBytes(&f, length: 4, index: 4)
    }
    e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    check(command.status == .completed, "Metal failed: \(String(describing: command.error))")
}
func runBlock(_ half: Bool, _ first: Int, _ n: Int, _ out: MTLBuffer) {
    run("lwie_prefill_attention_block", blockLibrary, half: half, first: first, n: n, out: out,
        groups: 4 * ((n + tileRows - 1) / tileRows), block: true)
}

// Softmax(q.K/16).V * sigmoid(gate) in Float64 from the stored keys and values.
func oracle(_ half: Bool, _ first: Int, _ row: Int) -> [Double] {
    var out = [Double](repeating: 0, count: 4096)
    let length = first + row + 1
    let base = row * 8192
    for head in 0..<16 {
        let kv = head / 4
        var scores = [Double](repeating: 0, count: length)
        for t in 0..<length {
            var dot = 0.0
            for c in 0..<256 {
                let index = t * 1024 + kv * 256 + c
                dot += Double(q[base + head * 512 + c]) * (half ? Double(k16[index]) : Double(k32[index]))
            }
            scores[t] = dot / 16
        }
        let m = scores.max()!
        let w = scores.map { exp($0 - m) }
        let sum = w.reduce(0, +)
        for c in 0..<256 {
            var acc = 0.0
            for t in 0..<length {
                let index = t * 1024 + kv * 256 + c
                acc += w[t] * (half ? Double(v16[index]) : Double(v32[index]))
            }
            out[head * 256 + c] = acc / sum / (1 + exp(-Double(q[base + head * 512 + 256 + c])))
        }
    }
    return out
}

// Largest error of one row relative to the largest output of the same head.
func relativeError(_ x: UnsafeMutablePointer<Float>, _ row: Int, _ reference: [Double]) -> Double {
    var worst = 0.0
    for head in 0..<16 {
        let range = (head * 256)..<(head * 256 + 256)
        let scale = max(range.map { abs(reference[$0]) }.max()!, 1e-30)
        for i in range {
            let value = x[row * 4096 + i]
            check(value.isFinite, "non-finite output at row \(row), \(i)")
            worst = max(worst, abs(Double(value) - reference[i]) / scale)
        }
    }
    return worst
}

// (first, n): blocks from 0, across chunk and tile edges, and deep ones.
let cases: [(Int, Int, Bool)] = [
    (0, 1, false), (0, 7, false), (0, 17, false), (0, 32, false), (0, 75, false), (0, 130, false),
    (61, 40, false), (64, 64, false), (127, 9, false), (1000, 33, false), (2990, 100, false),
    (0, 512, false), (2600, 512, false), (300, 40, true),
]
let tolerance = 4e-3
var worst = (legacy: 0.0, block: 0.0)
for (first, n, peak) in cases {
    fill(first, n, peak: peak)
    // The oracle is costly; check every row of a short block, a sample otherwise.
    let rows = n <= 40 ? Array(0..<n) : Array(Set([0, 1, 7, 8, 9, n / 3, n / 2, n - 9, n - 2, n - 1])).sorted()
    for half in [false, true] {
        let label = "first=\(first) n=\(n)\(peak ? " peak" : "") \(half ? "FP16" : "FP32") cache"
        run("lwie_prefill_attention", legacyLibrary, half: half, first: first, n: n, out: legacyOut, groups: 4 * n, block: false)
        runBlock(half, first, n, blockOut)
        let a = legacyOut.contents().assumingMemoryBound(to: Float.self)
        let b = blockOut.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<(n * 4096) { check(b[i].isFinite, "\(label): non-finite block output at \(i)") }
        var caseWorst = (legacy: 0.0, block: 0.0)
        for row in rows {
            let reference = oracle(half, first, row)
            let legacyError = relativeError(a, row, reference), blockError = relativeError(b, row, reference)
            caseWorst = (max(caseWorst.legacy, legacyError), max(caseWorst.block, blockError))
            check(blockError <= tolerance, "\(label): row \(row) block error \(blockError) against the oracle")
        }
        worst = (max(worst.legacy, caseWorst.legacy), max(worst.block, caseWorst.block))
        // Hidden slots: later positions of the same block hold large finite values.
        let probes = Array(Set([0, n / 2, max(n - 2, 0)])).sorted().filter { $0 + 1 < n }
        for row in probes {
            var saved: [(Float, Float, Float16, Float16)] = []
            for t in (first + row + 1)..<(first + n) {
                for i in 0..<1024 {
                    let index = t * 1024 + i
                    saved.append((k32[index], v32[index], k16[index], v16[index]))
                    store(t, i, random() * 2000, random() * 60000)
                }
            }
            runBlock(half, first, n, hiddenOut)
            let h = hiddenOut.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<4096 {
                check(h[row * 4096 + i] == b[row * 4096 + i],
                      "\(label): row \(row) sees a later slot (\(h[row * 4096 + i]) against \(b[row * 4096 + i]) at \(i))")
            }
            var s = 0
            for t in (first + row + 1)..<(first + n) {
                for i in 0..<1024 {
                    let index = t * 1024 + i
                    (k32[index], v32[index], k16[index], v16[index]) = saved[s]; s += 1
                }
            }
        }
        // Determinism.
        runBlock(half, first, n, hiddenOut)
        let r = hiddenOut.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<(n * 4096) { check(r[i].bitPattern == b[i].bitPattern, "\(label): repeated run differs at \(i)") }
        print(String(format: "%@: %d rows against Float64: per-query %.2e, block %.2e; later slots unseen in %d rows; repeat bit-equal",
                     label, rows.count, caseWorst.legacy, caseWorst.block, probes.count))
    }
}
print(String(format: "PASS: worst error against Float64: per-query %.2e, block %.2e (bound %.0e)", worst.legacy, worst.block, tolerance))
