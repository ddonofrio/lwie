import Foundation
import Metal

// Run from the repository root: swift tests/attention_shared_metal.swift src
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let entries = ["lwie_attention_step", "lwie_attention_shared"]
let sources = try ["attention_step.metal", "attention_shared.metal"].map {
    try String(contentsOf: directory.appendingPathComponent($0), encoding: .utf8)
}
let library = try device.makeLibrary(source: sources.joined(separator: "\n"), options: nil)
let pipelines = try entries.map {
    try device.makeComputePipelineState(function: library.makeFunction(name: $0)!)
}

func buffer(_ floats: Int) -> MTLBuffer {
    device.makeBuffer(length: floats * MemoryLayout<Float>.size, options: .storageModeShared)!
}

let capacity = 1920
let query = buffer(8192)
let key = buffer(capacity * 1024)
let value = buffer(capacity * 1024)
let outputs = [buffer(4096), buffer(4096)]

func fill(_ target: MTLBuffer, _ count: Int, _ seed: UInt32, _ scale: Float) {
    var rng = seed
    let dest = target.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<count {
        rng = rng &* 1664525 &+ 1013904223
        dest[i] = (Float(rng >> 24) - 128) * scale
    }
}
fill(query, 8192, 101, 0.008)

func run(_ implementation: Int, _ length: Int) {
    var count = UInt32(length)
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipelines[implementation])
    for (i, b) in [query, key, value, outputs[implementation]].enumerated() {
        encoder.setBuffer(b, offset: 0, index: i)
    }
    encoder.setBytes(&count, length: 4, index: 4)
    encoder.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    precondition(command.status == .completed, "Metal launch failed: \(String(describing: command.error))")
}

for count in [1, 15, 16, 17, 255, 256, 257, 511, 512, 513, 1900, 1919] {
    fill(key, count * 1024, 201, 0.001)
    fill(value, count * 1024, 301, 0.003)
    // A poisoned suffix exposes accidental use of the padded lanes in the last tile.
    for data in [key, value] {
        let p = data.contents().assumingMemoryBound(to: UInt32.self)
        for i in (count * 1024)..<(capacity * 1024) { p[i] = 0x7fc00000 }
    }
    run(0, count)
    run(1, count)
    for row in 0..<4096 {
        let reference = outputs[0].contents().assumingMemoryBound(to: Float.self)[row]
        let shared = outputs[1].contents().assumingMemoryBound(to: Float.self)[row]
        precondition(reference.isFinite && reference.bitPattern == shared.bitPattern,
                     "Parity failure at prefix \(count), channel \(row)")
    }
}
print("Shared attention matched all 4,096 FP32 outputs at 12 causal prefixes.")
