import Foundation
import Metal

// Standalone test of the shader and its binding contract, not the Rust host.
struct Failure: LocalizedError {
    let details: String
    init(_ details: String) { self.details = details }
    var errorDescription: String? { details }
}

let heads = 32
let width = 128
let lanes = 32
let epsilon: Float = 1e-5

func fixture(withSecondLane: Bool) -> (input: [Float], z: [Float], weights: [Float], expected: [Float]) {
    var input = [Float](repeating: 0, count: heads * width)
    var z = input
    var expected = input
    var weights = [Float](repeating: 1, count: width)
    let logThree = Float(log(3.0))
    let low: Float = withSecondLane ? 1.99598458 : 2.02222938
    let entries: [(Int, Int, Float, Float, Float, Float)] = [
        (0, 0, 2, logThree, 2, low),
        (0, 32, -4, -logThree, -3, -low),
        (0, 64, 8, logThree, 5, 10 * low),
        (0, 96, -16, 0, 7, 0),
        (31, 1, 1, -logThree, 11, -3.72940183),
        (31, 33, 3, logThree, -13, -39.66727398),
        (31, 65, -5, logThree, 17, -86.45431509),
        (31, 127, 7, -logThree, 19, -45.09185846),
    ]
    for (head, channel, value, gate, weight, want) in entries {
        let slot = head * width + channel
        input[slot] = value
        z[slot] = gate
        weights[channel] = weight
        expected[slot] = want
    }
    // A masked channel still contributes to RMS. Lane 1 must affect lane 0.
    if withSecondLane { input[1] = 3 }
    return (input, z, weights, expected)
}

func sharedBuffer(_ values: [Float], device: MTLDevice) throws -> MTLBuffer {
    let buffer = values.withUnsafeBufferPointer { ptr -> MTLBuffer? in
        guard let base = ptr.baseAddress else { return nil }
        return device.makeBuffer(bytes: base, length: ptr.count * MemoryLayout<Float>.stride,
                                 options: .storageModeShared)
    }
    guard let buffer else { throw Failure("Could not allocate a synthetic buffer") }
    return buffer
}

func run() throws {
    guard CommandLine.arguments.count == 2 else {
        throw Failure("Usage: swift tests/delta_output_metal.swift src/delta_output.metal")
    }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw Failure("No usable Metal device or command queue")
    }
    let source = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
    let library = try device.makeLibrary(source: source, options: nil)
    guard let function = library.makeFunction(name: "lwie_delta_output") else {
        throw Failure("Compiled shader has no lwie_delta_output entry point")
    }
    let pipeline = try device.makeComputePipelineState(function: function)
    guard pipeline.threadExecutionWidth == lanes, pipeline.maxTotalThreadsPerThreadgroup >= lanes else {
        throw Failure("Pipeline cannot use the expected SIMD32 launch")
    }
    for secondLane in [false, true] {
        let f = fixture(withSecondLane: secondLane)
        let input = try sharedBuffer(f.input, device: device)
        let gate = try sharedBuffer(f.z, device: device)
        let weights = try sharedBuffer(f.weights, device: device)
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
            throw Failure("Could not encode the fixture dispatch")
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(gate, offset: 0, index: 1)
        encoder.setBuffer(weights, offset: 0, index: 2)
        var eps = epsilon
        encoder.setBytes(&eps, length: MemoryLayout<Float>.stride, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: heads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw command.error ?? Failure("Metal command did not complete successfully")
        }
        let actual = input.contents().bindMemory(to: Float.self, capacity: f.expected.count)
        for (index, want) in f.expected.enumerated() {
            let got = actual[index]
            let tolerance: Float = max(1e-6, abs(want) * 2e-5)
            guard got.isFinite, abs(got - want) <= tolerance else {
                throw Failure("Fixture \(secondLane), head \(index / width), channel \(index % width): got \(got), expected \(want)")
            }
        }
    }
    print("Metal recurrent-output parity: two 32 × 128 fixtures passed")
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("Recurrent output test: \(error.localizedDescription)\n".utf8))
    exit(1)
}
