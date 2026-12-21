import Foundation
import Metal

// Optional GPU fixture. No model file is part of this test.
struct Failure: LocalizedError {
    let details: String
    init(_ details: String) { self.details = details }
    var errorDescription: String? { details }
}

func buffer(_ values: [Float], on device: MTLDevice) throws -> MTLBuffer {
    let storage = values.withUnsafeBufferPointer { ptr -> MTLBuffer? in
        guard let address = ptr.baseAddress else { return nil }
        return device.makeBuffer(bytes: address, length: ptr.count * MemoryLayout<Float>.stride,
                                 options: .storageModeShared)
    }
    guard let storage else { throw Failure("Could not allocate fixture data") }
    return storage
}

func pipeline(_ file: String, _ entry: String, in directory: URL, on device: MTLDevice,
              groupSize: Int) throws -> MTLComputePipelineState {
    let source = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
    let library = try device.makeLibrary(source: source, options: nil)
    guard let function = library.makeFunction(name: entry) else { throw Failure("Missing " + entry) }
    let compiled = try device.makeComputePipelineState(function: function)
    guard compiled.threadExecutionWidth == 32, compiled.maxTotalThreadsPerThreadgroup >= groupSize else {
        throw Failure("Invalid SIMD32 launch for " + entry)
    }
    return compiled
}

func close(_ storage: MTLBuffer, _ count: Int, _ sparse: [Int: Double], label: String) throws {
    let actual = storage.contents().bindMemory(to: Float.self, capacity: count)
    for i in 0..<count {
        let expected = sparse[i] ?? 0
        let observed = Double(actual[i])
        guard observed.isFinite, abs(observed - expected) <= max(2e-6, abs(expected) * 2e-5) else {
            throw Failure("\(label)[\(i)]: got \(observed), expected \(expected)")
        }
    }
}

let headWidth = 256
let slotSize = 4 * headWidth
let slotBytes = slotSize * MemoryLayout<Float>.stride
let epsilon: Float = 1e-6

func run() throws {
    guard CommandLine.arguments.count == 2 else {
        throw Failure("Usage: swift tests/attention_chain_metal.swift src")
    }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw Failure("No usable Metal device or queue")
    }
    let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
    let prepare = try pipeline("attention_inputs.metal", "lwie_attention_inputs", in: dir, on: device, groupSize: 32)
    let attention = try pipeline("attention_step.metal", "lwie_attention_step", in: dir, on: device, groupSize: 128)
    var keyValues = [Float](repeating: 0, count: slotSize * 2)
    var valueValues = keyValues
    for (slot, magnitude) in [(0, Float(2)), (1, Float(10))] {
        let start = slot * slotSize
        let sign: Float = slot == 0 ? 1 : -1
        keyValues[start + 64] = sign
        keyValues[start + headWidth + 64] = -sign
        valueValues[start] = magnitude
        valueValues[start + headWidth] = 10 * magnitude
    }
    // A conspicuous third slot detects a causal prefix off by one.
    keyValues += [Float](repeating: 7, count: slotSize)
    valueValues += [Float](repeating: 2048, count: slotSize)
    let keys = try buffer(keyValues, on: device)
    let values = try buffer(valueValues, on: device)
    let oldSlot = try buffer([Float](repeating: 0, count: slotSize), on: device)

    var norm = [Float](repeating: 1, count: headWidth)
    norm[64] = 0.25
    let weights = try buffer(norm, on: device)
    var qg0 = [Float](repeating: 0, count: 16 * 2 * headWidth)
    for h in [3, 4] { qg0[h * 2 * headWidth + 64] = 1 }
    var qg1 = qg0
    qg1[4 * 2 * headWidth + headWidth] = Float(log(3.0))
    qg1[15 * 2 * headWidth] = 1
    qg1[15 * 2 * headWidth + 32] = 2
    let qg = [try buffer(qg0, on: device), try buffer(qg1, on: device)]
    let blank = [Float](repeating: -900, count: 16 * headWidth)
    let outputs = [try buffer(blank, on: device), try buffer(blank, on: device)]
    guard let command = queue.makeCommandBuffer() else { throw Failure("Could not begin command buffer") }
    for token in 0..<2 {
        guard let encoder = command.makeComputeCommandEncoder() else { throw Failure("No compute encoder") }
        encoder.setComputePipelineState(prepare)
        encoder.setBuffer(qg[token], offset: 0, index: 0)
        encoder.setBuffer(keys, offset: token * slotBytes, index: 1)
        encoder.setBuffer(weights, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        let row: [Float] = (0..<32).flatMap { (pair: Int) -> [Float] in
            let phase = Double(token) * pow(10_000_000.0, -Double(pair) / 32.0)
            return [Float(cos(phase)), Float(sin(phase))]
        }
        try row.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { throw Failure("Empty rotation row") }
            encoder.setBytes(base, length: row.count * MemoryLayout<Float>.stride, index: 4)
        }
        var eps = epsilon
        encoder.setBytes(&eps, length: MemoryLayout<Float>.stride, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: 20, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)
        encoder.setComputePipelineState(attention)
        encoder.setBuffer(qg[token], offset: 0, index: 0)
        encoder.setBuffer(keys, offset: 0, index: 1)
        encoder.setBuffer(values, offset: 0, index: 2)
        encoder.setBuffer(outputs[token], offset: 0, index: 3)
        var prefix = UInt32(token + 1)
        encoder.setBytes(&prefix, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
        if token == 0 {
            guard let blit = command.makeBlitCommandEncoder() else { throw Failure("No snapshot encoder") }
            blit.copy(from: keys, sourceOffset: 0, to: oldSlot, destinationOffset: 0, size: slotBytes)
            blit.endEncoding()
        }
    }
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw command.error ?? Failure("Metal command failed") }

    let a = 1 / (1 + Double(epsilon) * Double(headWidth))
    let p = 1 / (1 + exp(-2 * a))
    var expected0: [Int: Double] = [:]
    var expected1: [Int: Double] = [:]
    // All four Q heads in each group use the same KV head. A zero Q
    // produces uniform attention, not a zero result when V is nonzero.
    for head in 0..<8 {
        expected0[head * headWidth] = head < 4 ? 1 : 10
        expected1[head * headWidth] = head < 4 ? 3 : 30
    }
    expected1[3 * headWidth] = (2 * p + 10 * (1 - p)) * 0.5
    expected1[4 * headWidth] = (20 * (1 - p) + 100 * p) * 0.75
    try close(outputs[0], blank.count, expected0, label: "token 0")
    try close(outputs[1], blank.count, expected1, label: "token 1")
    let normalized = 4 * sqrt(a)
    var expectedKeys = [64: normalized, headWidth + 64: -normalized,
                        slotSize + 64: -normalized, slotSize + headWidth + 64: normalized]
    for i in (slotSize * 2)..<(slotSize * 3) { expectedKeys[i] = 7 }
    try close(keys, keyValues.count, expectedKeys, label: "key cache")
    let newBits = keys.contents().bindMemory(to: UInt32.self, capacity: keyValues.count)
    let snapBits = oldSlot.contents().bindMemory(to: UInt32.self, capacity: slotSize)
    let valueBits = values.contents().bindMemory(to: UInt32.self, capacity: valueValues.count)
    for i in 0..<slotSize where newBits[i] != snapBits[i] {
        throw Failure("Old key slot changed at \(i)")
    }
    for i in 0..<valueValues.count where valueBits[i] != valueValues[i].bitPattern {
        throw Failure("Value cache changed at \(i)")
    }
    for (token, source) in [qg0, qg1].enumerated() {
        let actual = qg[token].contents().bindMemory(to: UInt32.self, capacity: source.count)
        for h in 0..<16 {
            let start = (2 * h + 1) * headWidth
            for i in start..<(start + headWidth) where actual[i] != source[i].bitPattern {
                throw Failure("Token \(token) query gate changed at \(i)")
            }
        }
    }
    let rotated = qg[1].contents().bindMemory(to: Float.self, capacity: qg1.count)
    let scale = 1 / sqrt(5.0 / Double(headWidth) + Double(epsilon))
    let start = 15 * 2 * headWidth
    let want0 = scale * (cos(1.0) - 2 * sin(1.0))
    let want32 = scale * (sin(1.0) + 2 * cos(1.0))
    guard abs(Double(rotated[start]) - want0) < 2e-5,
          abs(Double(rotated[start + 32]) - want32) < 2e-5 else {
        throw Failure("Nonzero-position split-half rotation mismatch")
    }
    print("Metal two-token attention: outputs, slot isolation, gate and rotation matched")
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("Attention test: \(error.localizedDescription)\n".utf8))
    exit(1)
}
