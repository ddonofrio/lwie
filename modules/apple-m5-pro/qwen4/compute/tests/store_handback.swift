// Times what a store of experts pays to give memory to a growing K/V cache.
//
//   swiftc -O store_handback.swift -o store_handback && ./store_handback [ROUNDS]
//
// `fresh` frees a buffer of experts, allocates one of the same size for K/V and writes it.
// `reuse` writes K/V over the same bytes of a buffer that stays.
// `move` copies experts to other slots of the store, for those worth keeping.
// The program holds 2 GB. Times are milliseconds: wall around the whole step, then GPU.
import Foundation
import Metal

let expertBytes = 1_703_936  // One routed expert of UD-IQ4_XS.
let tokenBytes = 11_040  // int8 K/V and block index keys of one token.
let rounds = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1])! : 20

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError("Metal is unavailable")
}

func buffer(_ bytes: Int) -> MTLBuffer {
    guard let made = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
        fatalError("Cannot allocate \(bytes) bytes")
    }
    return made
}

/// Runs one blit command and returns its GPU milliseconds.
func blit(_ encode: (MTLBlitCommandEncoder) -> Void) -> Double {
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeBlitCommandEncoder()!
    encode(encoder)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if let error = command.error { fatalError("\(error)") }
    return (command.gpuEndTime - command.gpuStartTime) * 1e3
}

func wall(_ body: () -> Double) -> (wall: Double, gpu: Double) {
    let start = DispatchTime.now().uptimeNanoseconds
    let gpu = body()
    return (Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6, gpu)
}

func report(_ name: String, _ experts: Int, _ times: [(wall: Double, gpu: Double)]) {
    let walls = times.map(\.wall).sorted(), gpus = times.map(\.gpu).sorted()
    let middle = times.count / 2
    print(String(format: "%@ %d experts (%d tokens): wall %.3f (%.3f to %.3f), gpu %.3f", name, experts,
                 experts * expertBytes / tokenBytes, walls[middle], walls[0], walls[walls.count - 1], gpus[middle]))
}

let store = buffer(587 * expertBytes)
_ = blit { $0.fill(buffer: store, range: 0..<store.length, value: 1) }
for experts in [1, 10, 100, 587] {
    let bytes = experts * expertBytes
    var fresh: [(wall: Double, gpu: Double)] = [], reuse = fresh, move = fresh
    for _ in 0..<rounds {
        var held: MTLBuffer? = buffer(bytes)
        _ = blit { $0.fill(buffer: held!, range: 0..<bytes, value: 1) }
        fresh.append(wall {
            autoreleasepool { held = nil }
            let cache = buffer(bytes)
            return blit { $0.fill(buffer: cache, range: 0..<bytes, value: 2) }
        })
        reuse.append(wall { blit { $0.fill(buffer: store, range: 0..<bytes, value: 2) } })
        if experts * 2 <= 587 {
            move.append(wall {
                blit {
                    for slot in 0..<experts {
                        $0.copy(from: store, sourceOffset: slot * expertBytes, to: store,
                                destinationOffset: (experts + slot) * expertBytes, size: expertBytes)
                    }
                }
            })
        }
    }
    report("fresh", experts, fresh)
    report("reuse", experts, reuse)
    if !move.isEmpty { report("move", experts, move) }
}
