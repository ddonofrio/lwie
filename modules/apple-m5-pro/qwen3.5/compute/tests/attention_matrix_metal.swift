import Foundation
import Metal

// The matrix attention reader (src/attention_matrix.metal) against a Float64
// oracle and today's chunked reader, FP16 cache. Lanes of 1, 2, 4 and 8 rows
// at consecutive positions, at table lengths that straddle the span
// boundaries, with rows that start in one span and end in the next. Every
// slot at or after the lane's last position is NaN, so a read past the
// tensors' extents shows. Then, for each row, the slots after its own
// position (the later rows of its lane) are overwritten with large finite
// values: the row must come out bit-identical. Each row of a lane is also
// compared bit for bit with a one-row launch at its position.
// Build and run from the repository root:
//   swiftc -O tests/attention_matrix_metal.swift -o /tmp/am && /tmp/am src [span] [split]
// The span and the weight split default to the values in src/metal.rs.
func check(_ condition: Bool, _ message: @autoclosure () -> String = "check failed") {
    if !condition { print(message()); fflush(stdout); exit(1) }
}
setvbuf(stdout, nil, _IOLBF, 0)
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
func source(_ name: String) -> String {
    try! String(contentsOf: directory.appendingPathComponent(name), encoding: .utf8)
}
func constant(_ name: String, _ type: String = "u32") -> Int {
    let line = source("metal.rs").components(separatedBy: "\n").first { $0.contains("pub const \(name): \(type) =") }!
    let value = line.components(separatedBy: "=")[1].trimmingCharacters(in: CharacterSet(charactersIn: " ;"))
    return value == "true" ? 1 : value == "false" ? 0 : Int(value)!
}
let chunk = constant("ATTENTION_CHUNK")
let span = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2])! : constant("ATTENTION_SPAN")
let split = CommandLine.arguments.count > 3 ? Int(CommandLine.arguments[3])! : constant("ATTENTION_MATRIX_SPLIT", "bool")
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
func library(_ text: String) -> MTLLibrary {
    do { return try device.makeLibrary(source: text, options: nil) }
    catch { print("does not compile: \(error)"); exit(1) }
}
let chunkedLibrary = library("#define LWIE_ATTENTION_CHUNK \(chunk)\n" + source("attention_chunked.metal"))
let matrixLibrary = library("#define LWIE_ATTENTION_SPAN \(span)\n#define LWIE_ATTENTION_MATRIX_SPLIT \(split)\n"
    + source("attention_matrix.metal"))
func pipeline(_ library: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
let chunkedA = pipeline(chunkedLibrary, "lwie_attention_chunks_f16")
let chunkedB = pipeline(chunkedLibrary, "lwie_attention_merge")
let matrixA = [8, 16, 32].map { pipeline(matrixLibrary, "lwie_attention_matrix_\($0)") }
let matrixB = pipeline(matrixLibrary, "lwie_attention_matrix_merge")
// The engine's choice: 4 query rows per position, padded to 8, 16 or 32.
func variant(_ rows: Int) -> Int { rows <= 2 ? 0 : rows <= 4 ? 1 : 2 }

let capacity = 3400
let maxRows = 8
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
let queries = buffer(maxRows * 8192 * 4)
let keys = buffer(capacity * 1024 * 2), values = buffer(capacity * 1024 * 2)
let partials = buffer(maxRows * 16 * ((capacity + chunk - 1) / chunk) * 260 * 4)
let lane = buffer(maxRows * 4096 * 4), single = buffer(maxRows * 4096 * 4), old = buffer(maxRows * 4096 * 4)
let q = queries.contents().assumingMemoryBound(to: Float.self)
let k = keys.contents().assumingMemoryBound(to: Float16.self)
let v = values.contents().assumingMemoryBound(to: Float16.self)

var rng: UInt32 = 2026
func random() -> Float {
    rng = rng &* 1664525 &+ 1013904223
    return Float(rng >> 8) / Float(1 << 24) - 0.5
}

enum Kind { case random, wide, peakLast, peakFirst }
// Keys and values for positions [0, end), NaN after; queries for every row.
func fill(_ end: Int, _ kind: Kind) {
    for i in 0..<(maxRows * 8192) { q[i] = random() * 4 }
    let q0 = (0..<256).map { q[$0] }
    let norm = q0.reduce(0) { $0 + $1 * $1 }
    let peak = kind == .peakLast ? end - 1 : 0
    for t in 0..<capacity {
        for i in 0..<1024 {
            var key = random() * (kind == .wide ? 8 : 1), value = random()
            if (kind == .peakLast || kind == .peakFirst) && i < 256 {
                // K/V head 0, query head 0 of row 0: score +60 at the peak, -60 elsewhere.
                key = q0[i] * 960 / norm * (t == peak ? 1 : -1)
            }
            if t >= end { key = .nan; value = .nan }
            k[t * 1024 + i] = Float16(key); v[t * 1024 + i] = Float16(value)
        }
    }
}

func encodeMatrix(_ e: MTLComputeCommandEncoder, tokens: Int, rows: Int, queryRow: Int, out: MTLBuffer, outRow: Int, pick: Int) {
    var params: (UInt32, UInt32) = (UInt32(tokens), UInt32(rows))
    let spans = (tokens + rows - 1 + span - 1) / span
    e.setComputePipelineState(matrixA[pick])
    e.setBuffer(queries, offset: queryRow * 8192 * 4, index: 0)
    e.setBuffer(keys, offset: 0, index: 1); e.setBuffer(values, offset: 0, index: 2)
    e.setBuffer(out, offset: outRow * 4096 * 4, index: 3); e.setBuffer(partials, offset: 0, index: 4)
    e.setBytes(&params, length: 8, index: 5)
    e.dispatchThreadgroups(MTLSize(width: spans * 4, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    if spans > 1 {
        e.memoryBarrier(scope: .buffers)
        e.setComputePipelineState(matrixB)
        e.setBuffer(queries, offset: queryRow * 8192 * 4, index: 0)
        e.setBuffer(partials, offset: 0, index: 1)
        e.setBuffer(out, offset: outRow * 4096 * 4, index: 2)
        e.setBytes(&params, length: 8, index: 3)
        e.dispatchThreadgroups(MTLSize(width: rows * 16, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}

func encodeChunked(_ e: MTLComputeCommandEncoder, tokens: Int, rows: Int, out: MTLBuffer) {
    var params: (UInt32, UInt32) = (UInt32(tokens), UInt32(rows))
    let chunks = (tokens + rows - 1 + chunk - 1) / chunk
    e.setComputePipelineState(chunkedA)
    e.setBuffer(queries, offset: 0, index: 0)
    e.setBuffer(keys, offset: 0, index: 1); e.setBuffer(values, offset: 0, index: 2)
    e.setBuffer(out, offset: 0, index: 3); e.setBuffer(partials, offset: 0, index: 4)
    e.setBytes(&params, length: 8, index: 5)
    e.dispatchThreadgroups(MTLSize(width: rows * chunks * 4, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    if chunks > 1 {
        e.memoryBarrier(scope: .buffers)
        e.setComputePipelineState(chunkedB)
        e.setBuffer(queries, offset: 0, index: 0)
        e.setBuffer(partials, offset: 0, index: 1)
        e.setBuffer(out, offset: 0, index: 2)
        e.setBytes(&params, length: 8, index: 3)
        e.dispatchThreadgroups(MTLSize(width: rows * 16, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}

func run(_ body: (MTLComputeCommandEncoder) -> Void) {
    let command = queue.makeCommandBuffer()!
    let e = command.makeComputeCommandEncoder()!
    body(e)
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    check(command.status == .completed, "Metal failed: \(String(describing: command.error))")
}

// Row r of the lane: softmax(q.K/16).V * sigmoid(gate) over positions
// [0, start + r], in Float64 from the stored values and the FP32 queries.
func oracle(_ start: Int, _ r: Int) -> [Double] {
    let length = start + r + 1
    var out = [Double](repeating: 0, count: 4096)
    var scores = [Double](repeating: 0, count: length)
    for head in 0..<16 {
        let kv = head / 4
        let query = r * 8192 + head * 512
        for t in 0..<length {
            var dot = 0.0
            let base = t * 1024 + kv * 256
            for c in 0..<256 { dot += Double(q[query + c]) * Double(k[base + c]) }
            scores[t] = dot / 16
        }
        let m = scores.max()!
        var sum = 0.0
        for t in 0..<length { scores[t] = exp(scores[t] - m); sum += scores[t] }
        for c in 0..<256 {
            var acc = 0.0
            for t in 0..<length { acc += scores[t] * Double(v[t * 1024 + kv * 256 + c]) }
            out[head * 256 + c] = acc / sum / (1 + exp(-Double(q[query + 256 + c])))
        }
    }
    return out
}

// Largest and root-mean-square error of a row, each relative to the largest
// output of the same head; the worst head of the row.
func errors(_ x: UnsafeMutablePointer<Float>, _ row: Int, _ reference: [Double]) -> (Double, Double) {
    var worst = (0.0, 0.0)
    for head in 0..<16 {
        let range = (head * 256)..<(head * 256 + 256)
        let scale = max(range.map { abs(reference[$0]) }.max()!, 1e-30)
        var largest = 0.0, squares = 0.0
        for i in range {
            let value = x[row * 4096 + i]
            check(value.isFinite, "non-finite output at row \(row) channel \(i)")
            let e = abs(Double(value) - reference[i]) / scale
            largest = max(largest, e); squares += e * e
        }
        worst = (max(worst.0, largest), max(worst.1, (squares / 256).squareRoot()))
    }
    return worst
}

print("span \(span), chunk \(chunk), weights \(split == 1 ? "split hi+lo" : "rounded to FP16")")
var worst = (matrix: (0.0, 0.0), chunked: (0.0, 0.0))
var lanes = 0, identical = 0, compared = 0
let starts = { (n: Int) in [0, 62, span - n / 2, span, 2 * span + 3, 3000 - n] }
for n in [1, 2, 4, 8] {
    for start in starts(n) {
        let kinds: [Kind] = start == 3000 - n ? [.random, .wide, .peakLast, .peakFirst] : [.random, .wide]
        for kind in kinds {
            let end = start + n
            fill(end, kind)
            let pick = variant(n)
            run { e in
                encodeMatrix(e, tokens: start + 1, rows: n, queryRow: 0, out: lane, outRow: 0, pick: pick)
                encodeChunked(e, tokens: start + 1, rows: n, out: old)
            }
            let a = lane.contents().assumingMemoryBound(to: Float.self)
            let o = old.contents().assumingMemoryBound(to: Float.self)
            let label = "n=\(n) start=\(start) \(kind)"
            var line = (matrix: (0.0, 0.0), chunked: (0.0, 0.0))
            for r in 0..<n {
                let reference = oracle(start, r)
                let m = errors(a, r, reference), c = errors(o, r, reference)
                line = ((max(line.matrix.0, m.0), max(line.matrix.1, m.1)), (max(line.chunked.0, c.0), max(line.chunked.1, c.1)))
            }
            worst = ((max(worst.matrix.0, line.matrix.0), max(worst.matrix.1, line.matrix.1)),
                     (max(worst.chunked.0, line.chunked.0), max(worst.chunked.1, line.chunked.1)))
            check(line.matrix.0 < 1e-2, "\(label): matrix error \(line.matrix.0) against Float64")
            // The same rows one at a time, with the variant the same lane uses and
            // with the variant a one-row launch uses.
            let saved = Array(UnsafeBufferPointer(start: a, count: n * 4096))
            for (index, singlePick) in Set([pick, variant(1)]).sorted().enumerated() {
                run { e in
                    for r in 0..<n {
                        encodeMatrix(e, tokens: start + r + 1, rows: 1, queryRow: r, out: single, outRow: r, pick: singlePick)
                    }
                }
                let b = single.contents().assumingMemoryBound(to: Float.self)
                let same = (0..<(n * 4096)).allSatisfy { saved[$0].bitPattern == b[$0].bitPattern }
                if singlePick == pick {
                    check(same, "\(label): a row differs from its one-row launch with the same variant")
                } else {
                    compared += 1
                    if same { identical += 1 }
                }
                _ = index
            }
            // Row r with the later rows' slots overwritten by large finite values.
            let kept = (Array(UnsafeBufferPointer(start: k + start * 1024, count: n * 1024)),
                        Array(UnsafeBufferPointer(start: v + start * 1024, count: n * 1024)))
            for r in 0..<(n - 1) {
                for i in 0..<(n * 1024) { k[start * 1024 + i] = kept.0[i]; v[start * 1024 + i] = kept.1[i] }
                for t in (start + r + 1)..<end {
                    for i in 0..<1024 { k[t * 1024 + i] = 30000; v[t * 1024 + i] = -30000 }
                }
                run { e in encodeMatrix(e, tokens: start + 1, rows: n, queryRow: 0, out: lane, outRow: 0, pick: pick) }
                for i in (r * 4096)..<((r + 1) * 4096) {
                    check(a[i].bitPattern == saved[i].bitPattern, "\(label): row \(r) read past its position at \(i % 4096)")
                }
            }
            lanes += 1
            print(String(format: "%@: matrix max %.2e rms %.2e, chunked max %.2e rms %.2e; rows equal one-row launches; later slots unread",
                         label, line.matrix.0, line.matrix.1, line.chunked.0, line.chunked.1))
        }
    }
}
print(String(format: "all %d lanes passed; worst against Float64: matrix max %.2e rms %.2e, chunked max %.2e rms %.2e",
             lanes, worst.matrix.0, worst.matrix.1, worst.chunked.0, worst.chunked.1))
print("rows of a lane equal to one-row launches with the one-row variant: \(identical) of \(compared) lanes")
