// A constant load on the GPU that times itself. Its time per command says how fast the GPU runs.
//   swiftc -O -o burn burn.swift
//   burn SECONDS LABEL [alu|mem|mix]   one line per command: label, wall time, kind, GPU milliseconds
import Foundation
import Metal

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void alu(device float4 *out [[buffer(0)]], constant uint &rounds [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float4 a = float4(i & 1023, 1, 2, 3) * 1e-3f, b = a.wzyx + 0.5f, c = a.zwxy + 0.25f, d = a.yxwz + 0.125f;
    for (uint k = 0; k < rounds; k++) { a = fma(a, 0.999f, b); b = fma(b, 0.998f, c); c = fma(c, 0.997f, d); d = fma(d, 0.5f, 0.1f); }
    out[i & 4095] = a + b + c + d;
}
kernel void mem(device const float4 *in [[buffer(2)]], device float4 *out [[buffer(0)]], constant uint &span [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    float4 s = 0;
    for (uint k = 0; k < 256; k++) s += in[(i * 256 + k) % span];
    out[i & 4095] = s;
}
"""
let args = CommandLine.arguments
guard args.count >= 3, let seconds = Double(args[1]) else { print("burn SECONDS LABEL [alu|mem|mix]"); exit(2) }
let label = args[2], kind = args.count > 3 ? args[3] : "mix"
let device = MTLCreateSystemDefaultDevice()!
let library = try! device.makeLibrary(source: source, options: nil)
func pipeline(_ name: String) -> MTLComputePipelineState { try! device.makeComputePipelineState(function: library.makeFunction(name: name)!) }
let alu = pipeline("alu"), mem = pipeline("mem"), queue = device.makeCommandQueue()!
let bytes = 1 << 29
let input = device.makeBuffer(length: bytes, options: .storageModeShared)!
memset(input.contents(), 1, bytes)
let output = device.makeBuffer(length: 4096 * 16, options: .storageModeShared)!
var rounds: UInt32 = 8000, span = UInt32(bytes / 16)
let slots = DispatchSemaphore(value: 3), lock = NSLock()
var rows: [(Double, String, Double)] = []
let end = Date().addingTimeInterval(seconds)
var n = 0
while Date() < end {
    slots.wait()
    let isAlu = kind == "alu" || (kind == "mix" && n % 2 == 0)
    n += 1
    let command = queue.makeCommandBuffer()!, encoder = command.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(isAlu ? alu : mem)
    encoder.setBuffer(output, offset: 0, index: 0)
    encoder.setBytes(&rounds, length: 4, index: 1)
    encoder.setBuffer(input, offset: 0, index: 2)
    encoder.setBytes(&span, length: 4, index: 3)
    let threads = isAlu ? 1 << 19 : 1 << 21
    encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encoder.endEncoding()
    command.addCompletedHandler { done in
        lock.lock(); rows.append((Date().timeIntervalSince1970, isAlu ? "alu" : "mem", (done.gpuEndTime - done.gpuStartTime) * 1000)); lock.unlock()
        slots.signal()
    }
    command.commit()
}
for _ in 0..<3 { slots.wait() }
for _ in 0..<3 { slots.signal() }
print(rows.map { "\(label)\t\(String(format: "%.3f", $0.0))\t\($0.1)\t\(String(format: "%.3f", $0.2))" }.joined(separator: "\n"))
