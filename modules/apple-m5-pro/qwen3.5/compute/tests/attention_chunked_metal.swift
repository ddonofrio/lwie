import Foundation
import Metal

// Chunked attention (kernels A and B) against a Float64 oracle and today's
// single-query kernels, with FP32 and FP16 caches. Run from the repository
// root: swift tests/attention_chunked_metal.swift src
// The chunk size is read from src/metal.rs, so the test covers the shipped one.
// The second part launches n query rows at consecutive positions in one pass
// and checks each row bit for bit against a single-row launch.
// Optimized builds drop precondition messages; report and exit instead.
func check(_ condition: Bool, _ message: @autoclosure () -> String = "check failed") {
    if !condition { print(message()); fflush(stdout); exit(1) }
}
setvbuf(stdout, nil, _IOLBF, 0)
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
func source(_ name: String) -> String {
    try! String(contentsOf: directory.appendingPathComponent(name), encoding: .utf8)
}
let chunk: Int = {
    let rust = source("metal.rs")
    let line = rust.components(separatedBy: "\n").first { $0.contains("pub const ATTENTION_CHUNK: u32 =") }!
    return Int(line.components(separatedBy: "=")[1].trimmingCharacters(in: CharacterSet(charactersIn: " ;")))!
}()
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!

// Today's kernels, with a trace of each score written by lane 0.
func traced(_ text: String) -> String {
    let score = "const float score = simd_sum(product) * 0.0625f;"
    check(text.contains(score))
    return text
        .replacingOccurrences(of: "constant uint &tokens [[buffer(4)]],",
                              with: "constant uint &tokens [[buffer(4)]], device float *trace [[buffer(5)]],")
        .replacingOccurrences(of: score, with: score + " if (lane == 0) trace[head * 8192 + token] = score;")
}
let legacyLibrary = try! device.makeLibrary(
    source: traced(source("attention_step.metal")) + "\n" + traced(source("attention_fp16.metal")), options: nil)
let chunked = "#define LWIE_ATTENTION_CHUNK \(chunk)\n" + source("attention_chunked.metal")
let chunkedLibrary = try! device.makeLibrary(source: chunked, options: nil)
let traceLibrary = try! device.makeLibrary(source: "#define LWIE_ATTENTION_TRACE_SCORES 1\n" + chunked, options: nil)
func pipeline(_ library: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}

let capacity = 6100
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
let query = buffer(8192 * 4)
let keys32 = buffer(capacity * 1024 * 4), values32 = buffer(capacity * 1024 * 4)
let keys16 = buffer(capacity * 1024 * 2), values16 = buffer(capacity * 1024 * 2)
let partials = buffer(16 * ((capacity + chunk - 1) / chunk) * 260 * 4)
let legacyOut = buffer(4096 * 4), chunkOut = buffer(4096 * 4), repeatOut = buffer(4096 * 4)
let legacyTrace = buffer(16 * 8192 * 4), chunkTrace = buffer(16 * 8192 * 4)

var rng: UInt32 = 2024
func random() -> Float {
    rng = rng &* 1664525 &+ 1013904223
    return Float(rng >> 8) / Float(1 << 24) - 0.5
}
let q = query.contents().assumingMemoryBound(to: Float.self)
let k32 = keys32.contents().assumingMemoryBound(to: Float.self)
let v32 = values32.contents().assumingMemoryBound(to: Float.self)
let k16 = keys16.contents().assumingMemoryBound(to: Float16.self)
let v16 = values16.contents().assumingMemoryBound(to: Float16.self)

enum Case { case random, peakLast, peakFirst }

// Fill a case and poison every slot at or beyond `length` with NaN.
func fill(_ length: Int, _ kind: Case) {
    for i in 0..<8192 { q[i] = random() * 4 }
    let q0 = (0..<256).map { q[$0] }
    let norm = q0.reduce(0) { $0 + $1 * $1 }
    let peak = kind == .peakLast ? length - 1 : 0
    for t in 0..<capacity {
        for i in 0..<1024 {
            let index = t * 1024 + i
            var key = random(), value = random()
            if kind != .random && i < 256 {
                // K/V head 0, query head 0: score +60 at the peak, -60 elsewhere.
                key = q0[i] * 960 / norm * (t == peak ? 1 : -1)
            }
            if t >= length { key = .nan; value = .nan }
            k32[index] = key; v32[index] = value
            k16[index] = Float16(key); v16[index] = Float16(value)
        }
    }
}

func run(_ half: Bool, _ length: Int) {
    var count = UInt32(length)
    var params: (UInt32, UInt32) = (UInt32(length), 1)
    let groups = (length + chunk - 1) / chunk
    let (k, v) = half ? (keys16, values16) : (keys32, values32)
    let suffix = half ? "_f16" : ""
    let command = queue.makeCommandBuffer()!
    let e = command.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipeline(legacyLibrary, "lwie_attention_step" + suffix))
    for (i, b) in [query, k, v, legacyOut].enumerated() { e.setBuffer(b, offset: 0, index: i) }
    e.setBytes(&count, length: 4, index: 4)
    // The traced legacy kernel takes the trace at index 5 after the count.
    e.setBuffer(legacyTrace, offset: 0, index: 5)
    e.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    for (library, out) in [(traceLibrary, chunkOut), (chunkedLibrary, chunkOut), (chunkedLibrary, repeatOut)] {
        e.setComputePipelineState(pipeline(library, "lwie_attention_chunks" + suffix))
        for (i, b) in [query, k, v, out, partials].enumerated() { e.setBuffer(b, offset: 0, index: i) }
        e.setBytes(&params, length: 8, index: 5)
        if library === traceLibrary { e.setBuffer(chunkTrace, offset: 0, index: 6) }
        e.dispatchThreadgroups(MTLSize(width: groups * 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        if groups > 1 {
            e.setComputePipelineState(pipeline(chunkedLibrary, "lwie_attention_merge"))
            for (i, b) in [query, partials, out].enumerated() { e.setBuffer(b, offset: 0, index: i) }
            e.setBytes(&params, length: 8, index: 3)
            e.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
    }
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    check(command.status == .completed, "Metal failed: \(String(describing: command.error))")
}

// Softmax(q.K/16).V * sigmoid(gate) in Float64 from the stored values.
func oracle(_ half: Bool, _ length: Int) -> [Double] {
    var out = [Double](repeating: 0, count: 4096)
    for head in 0..<16 {
        let kv = head / 4
        var scores = [Double](repeating: 0, count: length)
        for t in 0..<length {
            var dot = 0.0
            for c in 0..<256 {
                let index = t * 1024 + kv * 256 + c
                dot += Double(q[head * 512 + c]) * (half ? Double(k16[index]) : Double(k32[index]))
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
            out[head * 256 + c] = acc / sum / (1 + exp(-Double(q[head * 512 + 256 + c])))
        }
    }
    return out
}

// Largest error relative to the largest output of the same head.
func relativeError(_ x: UnsafeMutablePointer<Float>, _ reference: [Double]) -> Double {
    var worst = 0.0
    for head in 0..<16 {
        let range = (head * 256)..<(head * 256 + 256)
        let scale = max(range.map { abs(reference[$0]) }.max()!, 1e-30)
        for i in range {
            check(x[i].isFinite, "non-finite output at \(i)")
            worst = max(worst, abs(Double(x[i]) - reference[i]) / scale)
        }
    }
    return worst
}

let lengths = [1, chunk - 1, chunk, chunk + 1, 2 * chunk + 7, 5 * chunk, 1919, 3000, 3001, 6000]
let cases: [(Int, Case)] = lengths.map { ($0, Case.random) } +
    [(3000, .peakLast), (3000, .peakFirst), (chunk + 1, .peakLast)]
// Chunked error bound against Float64; the legacy error is reported, since
// its serial softmax drifts with length (3.5e-6 at 6,000 positions).
let tolerance = 2e-6
var worst = (legacy: 0.0, chunked: 0.0)
for (length, kind) in cases {
    fill(length, kind)
    for half in [false, true] {
        run(half, length)
        let reference = oracle(half, length)
        let a = legacyOut.contents().assumingMemoryBound(to: Float.self)
        let b = chunkOut.contents().assumingMemoryBound(to: Float.self)
        let c = repeatOut.contents().assumingMemoryBound(to: Float.self)
        let legacyError = relativeError(a, reference), chunkedError = relativeError(b, reference)
        worst = (max(worst.legacy, legacyError), max(worst.chunked, chunkedError))
        let label = "L=\(length) \(kind) \(half ? "FP16" : "FP32")"
        check(chunkedError <= tolerance, "\(label): chunked error \(chunkedError) against the oracle")
        let legacyAsReference = (0..<4096).map { Double(a[$0]) }
        let apart = relativeError(b, legacyAsReference)
        check(apart <= legacyError + tolerance, "\(label): chunked and legacy differ by \(apart)")
        for i in 0..<4096 {
            check(b[i].bitPattern == c[i].bitPattern, "\(label): repeated run differs at \(i)")
        }
        let ta = legacyTrace.contents().assumingMemoryBound(to: Float.self)
        let tb = chunkTrace.contents().assumingMemoryBound(to: Float.self)
        for head in 0..<16 {
            for t in 0..<length {
                let i = head * 8192 + t
                check(ta[i].bitPattern == tb[i].bitPattern,
                             "\(label): score of head \(head) at \(t) is \(tb[i]), legacy \(ta[i])")
            }
        }
        print(String(format: "%@: legacy %.2e, chunked %.2e against Float64, %.2e apart; scores bit-equal; repeat bit-equal",
                     label, legacyError, chunkedError, apart))
    }
}
print(String(format: "Chunk %d: all %d cases passed; worst error legacy %.2e, chunked %.2e", chunk,
             cases.count * 2, worst.legacy, worst.chunked))

// Multi-row launches: rows at positions start, ..., start + n - 1, each seeing
// the cache up to its own position. Every row must equal, bit for bit, a
// single-row launch at that position over the same cache.
let maxRows = 8
let queryRows = buffer(maxRows * 8192 * 4)
let rowsOut = buffer(maxRows * 4096 * 4), singleOut = buffer(maxRows * 4096 * 4)
let rowsPartials = buffer(maxRows * 16 * ((capacity + chunk - 1) / chunk) * 260 * 4)
let qr = queryRows.contents().assumingMemoryBound(to: Float.self)
let aPipelines = ["", "_f16"].map { pipeline(chunkedLibrary, "lwie_attention_chunks" + $0) }
let mergePipeline = pipeline(chunkedLibrary, "lwie_attention_merge")

// One launch of kernel A and, when needed, B: `rows` rows whose first sees
// `tokens` positions, queries and outputs at the given row offsets.
func launch(_ half: Bool, tokens: Int, rows: Int, queryRow: Int, out: MTLBuffer, outRow: Int) {
    var params: (UInt32, UInt32) = (UInt32(tokens), UInt32(rows))
    let chunks = (tokens + rows - 1 + chunk - 1) / chunk
    let (k, v) = half ? (keys16, values16) : (keys32, values32)
    let command = queue.makeCommandBuffer()!
    let e = command.makeComputeCommandEncoder()!
    e.setComputePipelineState(aPipelines[half ? 1 : 0])
    e.setBuffer(queryRows, offset: queryRow * 8192 * 4, index: 0)
    e.setBuffer(k, offset: 0, index: 1); e.setBuffer(v, offset: 0, index: 2)
    e.setBuffer(out, offset: outRow * 4096 * 4, index: 3); e.setBuffer(rowsPartials, offset: 0, index: 4)
    e.setBytes(&params, length: 8, index: 5)
    e.dispatchThreadgroups(MTLSize(width: rows * chunks * 4, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    if chunks > 1 {
        e.setComputePipelineState(mergePipeline)
        e.setBuffer(queryRows, offset: queryRow * 8192 * 4, index: 0)
        e.setBuffer(rowsPartials, offset: 0, index: 1)
        e.setBuffer(out, offset: outRow * 4096 * 4, index: 2)
        e.setBytes(&params, length: 8, index: 3)
        e.dispatchThreadgroups(MTLSize(width: rows * 16, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    check(command.status == .completed, "Metal failed: \(String(describing: command.error))")
}

// Poison slots from `from` up to `to` (exclusive) or restore them from `saved`.
func poison(_ from: Int, _ to: Int) {
    for index in (from * 1024)..<(to * 1024) {
        k32[index] = .nan; v32[index] = .nan; k16[index] = .nan; v16[index] = .nan
    }
}

var rowCases = 0
for n in [2, 4, 8] {
    for start in [0, 10, chunk - n / 2, chunk, 2 * chunk, 3000 - n] {
        fill(start + n, .random)
        for i in 0..<(maxRows * 8192) { qr[i] = random() * 4 }
        let saved = (0..<(n * 1024)).map { (k32[start * 1024 + $0], v32[start * 1024 + $0],
                                            k16[start * 1024 + $0], v16[start * 1024 + $0]) }
        func restore() {
            for (i, x) in saved.enumerated() {
                let index = start * 1024 + i
                k32[index] = x.0; v32[index] = x.1; k16[index] = x.2; v16[index] = x.3
            }
        }
        for half in [false, true] {
            let label = "rows n=\(n) start=\(start) \(half ? "FP16" : "FP32")"
            let a = rowsOut.contents().assumingMemoryBound(to: Float.self)
            let b = singleOut.contents().assumingMemoryBound(to: Float.self)
            // All rows at once over the whole block, each against its single-row launch.
            restore()
            launch(half, tokens: start + 1, rows: n, queryRow: 0, out: rowsOut, outRow: 0)
            for r in 0..<n {
                launch(half, tokens: start + r + 1, rows: 1, queryRow: r, out: singleOut, outRow: r)
            }
            for i in 0..<(n * 4096) {
                check(a[i].isFinite && a[i].bitPattern == b[i].bitPattern,
                      "\(label): row \(i / 4096) channel \(i % 4096) is \(a[i]), single row \(b[i])")
            }
            // Row r with every slot after its own position poisoned, including
            // the later rows of its block: it must not change.
            for r in 0..<(n - 1) {
                restore()
                poison(start + r + 1, start + n)
                launch(half, tokens: start + 1, rows: n, queryRow: 0, out: rowsOut, outRow: 0)
                for i in (r * 4096)..<((r + 1) * 4096) {
                    check(a[i].isFinite && a[i].bitPattern == b[i].bitPattern,
                          "\(label): row \(r) read past its position at channel \(i % 4096)")
                }
            }
            rowCases += 1
        }
        print("rows n=\(n) start=\(start): every row bit-equal to its single-row launch, FP32 and FP16; later slots unread")
    }
}
print("Chunk \(chunk): all \(rowCases) multi-row cases bit-equal per row")

// The split reader with packed weights, over the FP16 cache. Every row must
// equal its single-row launch of the serial kernels, bit for bit, and a slot
// after a row's own position must not change it.
let packedPipeline = pipeline(chunkedLibrary, "lwie_attention_chunks_split_f16_packed")
let splitMerge = pipeline(chunkedLibrary, "lwie_attention_merge_split")
for name in ["lwie_attention_chunks_split_f16", "lwie_attention_chunks_split_f16_packed"] {
    let p = pipeline(chunkedLibrary, name)
    print("\(name): at most \(p.maxTotalThreadsPerThreadgroup) threads, \(p.staticThreadgroupMemoryLength) bytes of threadgroup memory")
}
var packedCases = 0
for n in [1, 2, 5, 8] {
    for (start, kind) in [(0, Case.random), (10, .random), (chunk - 1, .random), (chunk, .random), (2 * chunk - n / 2, .random),
                          (3000 - n, .random), (3000 - n, .peakFirst), (3000 - n, .peakLast), (capacity - n, .random)] {
        fill(start + n, kind)
        for i in 0..<(maxRows * 8192) { qr[i] = random() * 4 }
        // The first row takes the query of the case, whose head 0 has a peak.
        for i in 0..<8192 { qr[i] = q[i] }
        for r in 0..<n { launch(true, tokens: start + r + 1, rows: 1, queryRow: r, out: singleOut, outRow: r) }
        let a = rowsOut.contents().assumingMemoryBound(to: Float.self)
        let b = singleOut.contents().assumingMemoryBound(to: Float.self)
        for clean in stride(from: n, through: 1, by: -1) {
            if clean < n { poison(start + clean, start + clean + 1) }
            var params: (UInt32, UInt32) = (UInt32(start + 1), UInt32(n))
            let chunks = (start + n + chunk - 1) / chunk
            let command = queue.makeCommandBuffer()!
            let e = command.makeComputeCommandEncoder()!
            e.setComputePipelineState(packedPipeline)
            for (i, x) in [queryRows, keys16, values16, rowsOut, rowsPartials].enumerated() { e.setBuffer(x, offset: 0, index: i) }
            e.setBytes(&params, length: 8, index: 5)
            e.dispatchThreadgroups(MTLSize(width: n * chunks * 4, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            if chunks > 1 {
                e.setComputePipelineState(splitMerge)
                for (i, x) in [queryRows, rowsPartials, rowsOut].enumerated() { e.setBuffer(x, offset: 0, index: i) }
                e.setBytes(&params, length: 8, index: 3)
                e.dispatchThreadgroups(MTLSize(width: n * 16 * 4, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            e.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            check(command.status == .completed, "Metal failed: \(String(describing: command.error))")
            for i in 0..<(clean * 4096) {
                check(a[i].isFinite && a[i].bitPattern == b[i].bitPattern,
                      "packed n=\(n) start=\(start) \(kind) clean=\(clean): row \(i / 4096) channel \(i % 4096) is \(a[i]), single row \(b[i])")
            }
        }
        packedCases += 1
    }
}
print("Chunk \(chunk): all \(packedCases) packed cases bit-equal per row; later slots change no earlier row")
