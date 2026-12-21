import Foundation
import Metal

struct Failure: LocalizedError {
    let details: String
    var errorDescription: String? { details }
}
func make<T>(_ values: [T], _ device: MTLDevice) throws -> MTLBuffer {
    let result = values.withUnsafeBufferPointer {
        device.makeBuffer(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<T>.stride,
                          options: .storageModeShared)
    }
    guard let result else { throw Failure(details: "Buffer allocation failed") }
    return result
}
func kernel(_ name: String, _ path: URL, _ device: MTLDevice) throws -> MTLComputePipelineState {
    let source = try String(contentsOf: path, encoding: .utf8)
    let library = try device.makeLibrary(source: source, options: nil)
    guard let f = library.makeFunction(name: name) else { throw Failure(details: "Missing " + name) }
    return try device.makeComputePipelineState(function: f)
}
func pack(_ rows: Int, _ blocks: Int, _ salt: Int, _ x: [Float]) -> ([UInt8], [Float]) {
    var bytes: [UInt8] = []
    var result: [Float] = []
    for row in 0..<rows {
        var sum: Double = 0
        for block in 0..<blocks {
            let d = [Float16(0.125), -0.5, 0, 0.25, 1][(block + row) % 5]
            bytes.append(UInt8(truncatingIfNeeded: d.bitPattern))
            bytes.append(UInt8(truncatingIfNeeded: d.bitPattern >> 8))
            for col in 0..<32 {
                let q = Int8((row * 37 + block * 3 + col * 29 + salt) % 251 - 125)
                bytes.append(UInt8(bitPattern: q))
                sum += Double(q) * Double(d) * Double(x[block * 32 + col])
            }
        }
        result.append(Float(sum))
    }
    return (bytes, result)
}
func run() throws {
    guard CommandLine.arguments.count == 2,
          let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw Failure(details: "Usage: swift tests/q8_block_metal.swift src")
    }
    let dir = URL(fileURLWithPath: CommandLine.arguments[1])
    let mv = try kernel("lwie_q8_matvec", dir.appendingPathComponent("q8_matvec.metal"), device)
    let ffn = try kernel("lwie_ffn_gate_up", dir.appendingPathComponent("ffn_gate_up.metal"), device)
    guard mv.threadExecutionWidth == 32, ffn.threadExecutionWidth == 32 else {
        throw Failure(details: "Expected SIMD32")
    }
    for (rows, blocks) in [(1, 1), (5, 11), (17, 128), (7, 384)] {
        let x = (0..<(blocks * 32)).map { Float(($0 * 97) % 509 - 254) / 4096 }
        let (g, expectedG) = pack(rows, blocks, 17, x)
        let (u, expectedU) = pack(rows, blocks, 91, x)
        let gb = try make(g, device), ub = try make(u, device), xb = try make(x, device)
        let plain = try make([Float](repeating: .nan, count: rows), device)
        let gated = try make([Float](repeating: .nan, count: rows), device)
        guard let command = queue.makeCommandBuffer(), let e = command.makeComputeCommandEncoder() else {
            throw Failure(details: "Command creation failed")
        }
        let params = [UInt32(rows), UInt32(blocks)]
        for (pipeline, buffers) in [(mv, [gb, xb, plain]), (ffn, [gb, ub, xb, gated])] {
            e.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() { e.setBuffer(buffer, offset: 0, index: index) }
            params.withUnsafeBufferPointer {
                e.setBytes($0.baseAddress!, length: 8, index: buffers.count)
            }
            e.dispatchThreadgroups(MTLSize(width: (rows + 3) / 4, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        e.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw command.error ?? Failure(details: "GPU command failed") }
        let a = plain.contents().bindMemory(to: Float.self, capacity: rows)
        let b = gated.contents().bindMemory(to: Float.self, capacity: rows)
        for i in 0..<rows {
            let g = expectedG[i], u = expectedU[i]
            let f = g / (1 + exp(-g)) * u
            guard abs(a[i]-g) <= max(0.0005, abs(g)*0.00005),
                  abs(b[i]-f) <= max(0.001, abs(f)*0.0001) else {
                throw Failure(details: "rows=\(rows) blocks=\(blocks) row=\(i): matvec \(a[i])/\(g), gate \(b[i])/\(f)")
            }
        }
    }
    print("Q8 Metal: signed blocks, odd tails, and fused gate/up matched scalar references")
}
do { try run() } catch {
    FileHandle.standardError.write(Data("Q8 Metal: \(error.localizedDescription)\n".utf8))
    exit(1)
}
