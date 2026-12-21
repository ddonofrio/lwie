import Foundation
import Metal

// Optional GPU fixture. No model file is part of this test.
struct Failure: LocalizedError {
    let details: String
    init(_ details: String) { self.details = details }
    var errorDescription: String? { details }
}

let channels = 8192
let heads = 32
let width = 128
let epsilon: Float = 1e-6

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

func run() throws {
    guard CommandLine.arguments.count == 2 else {
        throw Failure("Usage: swift tests/delta_chain_metal.swift src")
    }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw Failure("No usable Metal device or queue")
    }
    let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
    let conv = try pipeline("conv_step.metal", "lwie_conv_step", in: directory, on: device, groupSize: 128)
    let prep = try pipeline("delta_inputs.metal", "lwie_delta_inputs", in: directory, on: device, groupSize: 32)
    let delta = try pipeline("delta_step.metal", "lwie_delta_step", in: directory, on: device, groupSize: 128)

    let stateCount = heads * width * width
    let history = try buffer([Float](repeating: 0, count: channels * 3), on: device)
    let state = try buffer([Float](repeating: 0, count: stateCount), on: device)
    let gate = try buffer([Float](repeating: 0, count: heads * 2), on: device)
    let filters = try buffer(Array(repeating: [Float(0), 0, 1, 1], count: channels).flatMap { $0 }, on: device)
    let zero = try buffer([Float](repeating: 0, count: heads), on: device)
    let negativeA = try buffer([Float](repeating: -1, count: heads), on: device)
    let highBeta = try buffer([Float](repeating: 20, count: heads), on: device)

    // V heads 0 and 16 share Q/K head 0, but use distinct rows and their own state.
    // V head 1 uses Q/K head 1, with a different nonzero key channel.
    let sites: [(head: Int, row: Int, col: Int, value: Double)] = [
        (0, 2, 0, 1), (16, 5, 0, -2), (1, 7, 1, 3),
    ]
    var raw1 = [Float](repeating: 0, count: channels)
    var raw2 = raw1
    let kBase = 16 * width
    let vBase = 32 * width
    for (qkHead, col) in [(0, 0), (1, 1)] {
        raw1[qkHead * width + col] = 1
        raw1[kBase + qkHead * width + col] = 1
    }
    var historyExpected: [Int: Double] = [:]
    for i in 0..<vBase where raw1[i] != 0 { historyExpected[i] = Double(raw1[i]) }
    for site in sites {
        let index = vBase + site.head * width + site.row
        raw1[index] = Float(site.value)
        raw2[index] = -raw1[index]
        historyExpected[index] = site.value
        historyExpected[channels + index] = -site.value
    }
    let qkv = [try buffer(raw1, on: device), try buffer(raw2, on: device)]
    let blank = [Float](repeating: 0, count: heads * width)
    let outputs = [try buffer(blank, on: device), try buffer(blank, on: device)]
    guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
        throw Failure("Could not encode the fixture")
    }
    func encode(_ kernel: MTLComputePipelineState, _ storage: [MTLBuffer], groups: Int, threads: Int) {
        encoder.setComputePipelineState(kernel)
        for (index, item) in storage.enumerated() { encoder.setBuffer(item, offset: 0, index: index) }
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)
    }
    for token in 0..<2 {
        var slot = UInt32(token)
        encoder.setBytes(&slot, length: MemoryLayout<UInt32>.stride, index: 3)
        encode(conv, [qkv[token], history, filters], groups: 64, threads: 128)
        var eps = epsilon
        encoder.setBytes(&eps, length: MemoryLayout<Float>.stride, index: 6)
        encode(prep, [qkv[token], zero, token == 0 ? highBeta : zero, zero, negativeA, gate],
               groups: 32, threads: 32)
        encode(delta, [qkv[token], gate, state, outputs[token]], groups: 1024, threads: 128)
    }
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw command.error ?? Failure("Metal command failed") }

    func silu(_ x: Double) -> Double { x / (1 + exp(-x)) }
    let q = silu(1) / sqrt(silu(1) * silu(1) + Double(epsilon))
    var first: [Int: Double] = [:], second: [Int: Double] = [:], after: [Int: Double] = [:]
    for site in sites {
        let row = site.head * width + site.row
        let s1 = silu(site.value) * q
        // Token 2 projects V=0, decays by 1/2, and subtracts half the recalled V.
        let s2 = 0.5 * s1 * (1 - 0.5 * q * q)
        first[row] = s1 * q / sqrt(Double(width))
        second[row] = s2 * q / sqrt(Double(width))
        after[row * width + site.col] = s2
    }
    try close(outputs[0], heads * width, first, label: "token 1")
    try close(outputs[1], heads * width, second, label: "token 2")
    try close(state, stateCount, after, label: "recurrent state")
    try close(history, channels * 3, historyExpected, label: "convolution history")
    print("Metal two-token recurrent mixer: both outputs, state and raw history matched")
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("Recurrent mixer test: \(error.localizedDescription)\n".utf8))
    exit(1)
}
