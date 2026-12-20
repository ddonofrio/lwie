import Foundation
import Metal

// swift tests/attention_fp16_metal.swift src
let src = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let source = try ["attention_step.metal", "attention_shared.metal", "attention_fp16.metal"]
    .map { try String(contentsOf: src.appendingPathComponent($0), encoding: .utf8) }
    .joined(separator: "\n")
let library = try dev.makeLibrary(source: source, options: nil)
let names = ["lwie_pack_kv_f16", "lwie_attention_step", "lwie_attention_shared",
             "lwie_attention_step_f16", "lwie_attention_shared_f16"]
let p = try names.map { try dev.makeComputePipelineState(function: library.makeFunction(name: $0)!) }

func raw(_ size: Int) -> MTLBuffer { dev.makeBuffer(length: size, options: .storageModeShared)! }
let capacity = 264
let query = raw(8192 * 4)
let floatCache = [raw(capacity * 1024 * 4), raw(capacity * 1024 * 4)]
let halfCache = [raw(capacity * 1024 * 2), raw(capacity * 1024 * 2)]
let mixed = (0..<4).map { _ in raw(4096 * 4) }

func value(_ i: Int, _ seed: Int) -> Float {
    Float((i * 193 + seed * 31 + (i / 513) * 241) % 509 - 254) / Float(283 + seed)
}

let q = query.contents().assumingMemoryBound(to: Float.self)
for i in 0..<8192 { q[i] = value(i, 2) }
for prefix in [1, 15, 16, 17, 127, 256, 257] {
    for s in 0..<2 {
        let f = floatCache[s].contents().assumingMemoryBound(to: Float.self)
        let h = halfCache[s].contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<(capacity * 1024) {
            f[i] = i < prefix * 1024 ? value(i, s + 5) : .nan
            h[i] = 0x7e00  // A NaN catches reads outside the causal prefix.
        }
    }
    let cb = queue.makeCommandBuffer()!
    let ce = cb.makeComputeCommandEncoder()!
    ce.setComputePipelineState(p[0])
    for slot in 0..<prefix {
        for s in 0..<2 {
            ce.setBuffer(floatCache[s], offset: slot * 4096, index: s)
            ce.setBuffer(halfCache[s], offset: slot * 2048, index: s + 2)
        }
        ce.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    precondition(cb.status == .completed, "K/V pack failed: \(String(describing: cb.error))")

    for s in 0..<2 {
        let f = floatCache[s].contents().assumingMemoryBound(to: Float.self)
        let h = halfCache[s].contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<(prefix * 1024) {
            let rounded = Float16(f[i])
            precondition(h[i] == rounded.bitPattern, "K/V rounding mismatch")
            f[i] = Float(rounded)
        }
        precondition(h[prefix * 1024] == 0x7e00, "K/V pack wrote the next slot")
    }

    var n = UInt32(prefix)
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeComputeCommandEncoder()!
    for m in 0..<4 {
        let cache = m < 2 ? floatCache : halfCache
        encoder.setComputePipelineState(p[m + 1])
        for (i, b) in [query, cache[0], cache[1], mixed[m]].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i)
        }
        encoder.setBytes(&n, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    encoder.endEncoding(); command.commit(); command.waitUntilCompleted()
    precondition(command.status == .completed, "Attention failed: \(String(describing: command.error))")
    let ref = mixed[0].contents().assumingMemoryBound(to: Float.self)
    for m in 1..<4 {
        let out = mixed[m].contents().assumingMemoryBound(to: Float.self)
        for i in 0..<4096 {
            precondition(ref[i].isFinite && ref[i].bitPattern == out[i].bitPattern,
                         "Rounded reference mismatch at prefix \(prefix), kernel \(m), channel \(i)")
        }
    }
}
print("FP16 conversion, causal bounds, and both attention paths matched the rounded FP32 reference.")
