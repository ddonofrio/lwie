// Checks and times the expert pass of src/expert_pass.metal.
//
//   expert_pass probe  SOURCE FOLDER
//   expert_pass check  SOURCE FOLDER
//   expert_pass convert SOURCE FOLDER [--rounds N]
//   expert_pass time   SOURCE FOLDER [--rounds N] [--slots N] [--only NAME,...] [--cases NAME,...]
//
// FOLDER comes from examples/expert_fixture.rs. Times are GPU milliseconds of
// one command that runs 40 blocks, each with experts of its own.
import Foundation
import Metal

struct Failure: LocalizedError {
    let details: String
    var errorDescription: String? { details }
}

struct Tile {
    var slot: UInt32
    var firstRoute: UInt32
    var rows: UInt32
    var shared: UInt32
}

let blocks = 40, routed = 16, inputRows = 8, width = 2048, inner = 512
let expertBytes = 1_703_936
let layouts = ["file", "planes", "columns", "nibbles", "tiles"]

struct Variant {
    let name: String
    let layout: Int
    let macros: [String: Int]
    var bf16: Bool { macros["HIDDEN_BF16"] != 0 }
    var simds: Int { macros["SIMDS"] ?? 4 }
    /// Threadgroups for each tile of gate and up, and of down.
    var gateUpGroups: Int { inner / 32 * (macros["PIECES"] ?? 1) / simds }
    var downGroups: Int { width / 32 / simds }
    /// Both products in one dispatch.
    var chained: Bool { macros["CHAINED"] == 1 }
    /// The largest error, over the root mean square of the scalar result.
    var limit: Double {
        guard bf16 else { return 1e-5 }
        return (macros["MATRIX_FROM"] ?? 9) <= 8 && macros["SCALE_FIRST"] != 0 ? 5e-3 : 1e-3
    }
}

func variants() -> [Variant] {
    var result: [Variant] = []
    for (layout, name) in layouts.enumerated().prefix(3) {
        result += [
            Variant(name: name + "-rows", layout: layout, macros: ["METHOD": 0]),
            Variant(name: name + "-walk", layout: layout, macros: ["METHOD": 1]),
            Variant(name: name + "-matrix", layout: layout, macros: ["MATRIX_FROM": 1, "SCALE_FIRST": 1]),
            Variant(name: name + "-matrix-late", layout: layout, macros: ["MATRIX_FROM": 1, "SCALE_FIRST": 0]),
            Variant(name: name + "-matrix-int8", layout: layout, macros: ["MATRIX_FROM": 1, "SCALE_FIRST": 0, "INT8_CODES": 1]),
            Variant(name: name + "-mixed", layout: layout, macros: ["METHOD": 0, "MATRIX_FROM": 3, "SCALE_FIRST": 1]),
            Variant(name: name + "-mixed-late", layout: layout, macros: ["METHOD": 0, "MATRIX_FROM": 3, "SCALE_FIRST": 0]),
        ]
    }
    // The matrix units read down in 4 bits. Gate and up keep a method above.
    let nibbles: [(String, [String: Int])] = [
        ("rows", [:]), ("matrix", ["MATRIX_FROM": 1]), ("mixed", ["MATRIX_FROM": 3]),
        ("mixed-late", ["MATRIX_FROM": 3, "SCALE_FIRST": 0]),
        ("mixed-8", ["MATRIX_FROM": 3, "NIBBLE_ROWS": 8]),
        ("from2", ["MATRIX_FROM": 3, "NIBBLE_FROM": 2]), ("from3", ["MATRIX_FROM": 3, "NIBBLE_FROM": 3]),
    ]
    result += nibbles.map { Variant(name: "nibbles-" + $0.0, layout: 3, macros: $0.1) }
    // The choices that won alone, together. `split` shares 32 outputs of gate
    // and up among SIMD groups, which leaves shorter waits at a block's end.
    let joined = ["MATRIX_FROM": 3, "LOCAL_TABLE": 1]
    for (layout, name) in layouts.enumerated() where name != "planes" {
        for (suffix, more) in [("-local", [:]), ("-split2", ["PIECES": 2]), ("-split4", ["PIECES": 4]),
                               ("-split2-simd2", ["PIECES": 2, "SIMDS": 2]), ("-split4-simd8", ["PIECES": 4, "SIMDS": 8]),
                               ("-split8", ["PIECES": 8, "SIMDS": 8]),
                               ("-walk-split2", ["METHOD": 1, "PIECES": 2]), ("-walk-split4", ["METHOD": 1, "PIECES": 4])] {
            result.append(Variant(name: name + suffix, layout: layout, macros: joined.merging(more) { $1 }))
        }
    }
    // Down leaves the matrix units for tiles of fewer than two or three rows.
    for (layout, name) in layouts.enumerated().suffix(2) {
        for from in [2, 3] {
            for (suffix, more) in [("split4", [:]), ("walk-split4", ["METHOD": 1])] {
                result.append(Variant(name: "\(name)-\(suffix)-from\(from)", layout: layout,
                                      macros: joined.merging(["PIECES": 4, "NIBBLE_FROM": from]) { $1 }.merging(more) { $1 }))
            }
        }
    }
    // Both products in one dispatch.
    let chained = joined.merging(["CHAINED": 1, "PIECES": 4]) { $1 }
    for (layout, name) in layouts.enumerated() where name != "planes" {
        for shared in [0, 1] {
            result.append(Variant(name: "\(name)-walk-chained" + (shared == 1 ? "-shared" : ""), layout: layout,
                                  macros: chained.merging(["METHOD": 1, "SHARED": shared]) { $1 }))
        }
    }
    // One choice changed at a time, on the file's order.
    result += [
        Variant(name: "file-rows-f32", layout: 0, macros: ["METHOD": 0, "HIDDEN_BF16": 0]),
        Variant(name: "file-rows-hold1", layout: 0, macros: ["METHOD": 0, "HOLD": 1]),
        Variant(name: "file-rows-hold4", layout: 0, macros: ["METHOD": 0, "HOLD": 4]),
        Variant(name: "file-rows-local", layout: 0, macros: ["METHOD": 0, "LOCAL_TABLE": 1]),
        Variant(name: "file-rows-simd1", layout: 0, macros: ["METHOD": 0, "SIMDS": 1]),
        Variant(name: "file-rows-simd8", layout: 0, macros: ["METHOD": 0, "SIMDS": 8]),
        Variant(name: "file-matrix-local", layout: 0, macros: ["MATRIX_FROM": 1, "LOCAL_TABLE": 1]),
        Variant(name: "file-matrix-simd1", layout: 0, macros: ["MATRIX_FROM": 1, "SIMDS": 1]),
        Variant(name: "file-mixed-2", layout: 0, macros: ["METHOD": 0, "MATRIX_FROM": 2]),
        Variant(name: "file-mixed-5", layout: 0, macros: ["METHOD": 0, "MATRIX_FROM": 5]),
        Variant(name: "file-rows-shared", layout: 0, macros: ["METHOD": 0, "SHARED": 1]),
        Variant(name: "file-walk-shared", layout: 0, macros: ["METHOD": 1, "SHARED": 1]),
        Variant(name: "file-mixed-shared", layout: 0, macros: ["METHOD": 0, "MATRIX_FROM": 3, "SHARED": 1]),
    ]
    let shared = joined.merging(["SHARED": 1]) { $1 }
    for (layout, name) in layouts.enumerated() where name != "planes" {
        for (suffix, more) in [("split4", ["PIECES": 4]), ("split8", ["PIECES": 8, "SIMDS": 8]),
                               ("walk-split4", ["METHOD": 1, "PIECES": 4])] {
            result.append(Variant(name: "\(name)-\(suffix)-shared", layout: layout,
                                  macros: shared.merging(["NIBBLE_FROM": 3]) { $1 }.merging(more) { $1 }))
        }
    }
    result.append(Variant(name: "file-direct-shared", layout: 0, macros: shared.merging(["DIRECT": 1]) { $1 }))
    return result
}

/// `gateUp` holds the whole pass of a chained variant.
struct Kernels {
    let gateUp: MTLComputePipelineState
    let down: MTLComputePipelineState
}

let device: MTLDevice = {
    guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal device") }
    return device
}()

func library(_ source: String, _ macros: [String: Int]) throws -> MTLLibrary {
    let options = MTLCompileOptions()
    options.preprocessorMacros = macros.mapValues { NSNumber(value: $0) }
    return try device.makeLibrary(source: source, options: options)
}

func pipeline(_ library: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
    guard let function = library.makeFunction(name: name) else { throw Failure(details: "Missing " + name) }
    let state = try device.makeComputePipelineState(function: function)
    guard state.threadExecutionWidth == 32 else { throw Failure(details: name + " does not run 32 lanes") }
    return state
}

func kernels(_ source: String, _ variant: Variant) throws -> Kernels {
    var macros = variant.macros
    macros["LAYOUT"] = variant.layout
    let library = try library(source, macros)
    if variant.chained {
        let whole = try pipeline(library, "lwie_expert_pass")
        guard whole.maxTotalThreadsPerThreadgroup >= variant.simds * 32 else {
            throw Failure(details: "The pipeline allows only \(whole.maxTotalThreadsPerThreadgroup) threads")
        }
        return Kernels(gateUp: whole, down: whole)
    }
    let result = Kernels(gateUp: try pipeline(library, "lwie_expert_gate_up"), down: try pipeline(library, "lwie_expert_down"))
    guard min(result.gateUp.maxTotalThreadsPerThreadgroup, result.down.maxTotalThreadsPerThreadgroup) >= variant.simds * 32 else {
        throw Failure(details: "Pipelines allow only \(result.gateUp.maxTotalThreadsPerThreadgroup) and \(result.down.maxTotalThreadsPerThreadgroup) threads")
    }
    return result
}

func buffer(_ length: Int) throws -> MTLBuffer {
    guard let result = device.makeBuffer(length: length, options: .storageModeShared) else {
        throw Failure(details: "Could not allocate \(length) bytes")
    }
    return result
}

func buffer<T>(_ values: [T]) throws -> MTLBuffer {
    let result = try buffer(values.count * MemoryLayout<T>.stride)
    values.withUnsafeBytes { result.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    return result
}

func read(_ folder: URL, _ name: String) throws -> Data {
    try Data(contentsOf: folder.appendingPathComponent(name))
}

func upload(_ data: Data) throws -> MTLBuffer {
    let result = try buffer(data.count)
    data.withUnsafeBytes { result.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    return result
}

/// A store of `slots` experts. Slot s holds expert s % 16 of the fixture.
func store(_ experts: Data, _ slots: Int) throws -> MTLBuffer {
    let result = try buffer(slots * expertBytes)
    experts.withUnsafeBytes { bytes in
        for slot in 0..<slots {
            result.contents().advanced(by: slot * expertBytes)
                .copyMemory(from: bytes.baseAddress!.advanced(by: slot % routed * expertBytes), byteCount: expertBytes)
        }
    }
    return result
}

struct Random: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return state
    }
}

/// The rows of each expert of one block: every row routes to 8 experts.
struct Case {
    let name: String
    let rows: Int
    /// Distinct experts of a block, or nil when all rows share the same 8.
    let distinct: Int?
    var shared = false
}

let cases = [
    Case(name: "same-1", rows: 1, distinct: nil), Case(name: "same-2", rows: 2, distinct: nil),
    Case(name: "same-4", rows: 4, distinct: nil), Case(name: "same-8", rows: 8, distinct: nil),
    // The distinct experts that Splash's steps touched (splash-profile.md).
    Case(name: "step-2", rows: 2, distinct: 13), Case(name: "step-4", rows: 4, distinct: 19),
    Case(name: "step-8", rows: 8, distinct: 28),
    Case(name: "step-1-shared", rows: 1, distinct: nil, shared: true),
    Case(name: "step-8-shared", rows: 8, distinct: 28, shared: true),
]

func block(_ item: Case, _ random: inout Random) -> [[UInt32]] {
    let rows = (0..<UInt32(item.rows)).map { $0 }
    guard let distinct = item.distinct else { return Array(repeating: rows, count: 8) }
    let weights = (0..<64).map { pow(Double($0 + 2), -1.5) }
    let total = weights.reduce(0, +)
    while true {
        var experts = Array(repeating: [UInt32](), count: weights.count)
        for row in rows {
            var chosen = 0
            while chosen < 8 {
                var point = Double.random(in: 0..<total, using: &random)
                let expert = weights.firstIndex { point -= $0; return point < 0 } ?? 0
                if experts[expert].last != row {
                    experts[expert].append(row)
                    chosen += 1
                }
            }
        }
        let used = experts.filter { !$0.isEmpty }
        if used.count == distinct { return used.shuffled(using: &random) }
    }
}

/// The tiles of 40 blocks. No expert repeats within a command.
struct Step {
    let tiles: MTLBuffer
    let sorted: MTLBuffer  // each block's tiles, those with the most rows first
    let routes: MTLBuffer
    let expected: [(expert: Int, row: Int)]
    let first: [Int]  // the first tile of each block, then the count
    var routeCount: Int { expected.count }
}

func step(_ item: Case, _ slots: Int, _ seed: UInt64) throws -> Step {
    var random = Random(state: seed &* 0x9e37_79b9_7f4a_7c15 | 1)
    var order = Array(0..<slots).shuffled(using: &random)
    var tiles: [Tile] = [], routes: [UInt32] = [], expected: [(Int, Int)] = [], first = [0]
    func add(_ slot: Int, _ rows: [UInt32], _ shared: Bool) {
        tiles.append(Tile(slot: UInt32(slot), firstRoute: UInt32(routes.count), rows: UInt32(rows.count), shared: shared ? 1 : 0))
        routes += rows
        expected += rows.map { (shared ? routed : slot % routed, Int($0)) }
    }
    for _ in 0..<blocks {
        for rows in block(item, &random) {
            guard let slot = order.popLast() else { throw Failure(details: "The store has too few slots") }
            add(slot, rows, false)
        }
        if item.shared { add(0, (0..<UInt32(item.rows)).map { $0 }, true) }
        first.append(tiles.count)
    }
    let sorted = zip(first, first.dropFirst()).flatMap { start, end in
        tiles[start..<end].sorted { ($0.shared, $0.rows) > ($1.shared, $1.rows) }
    }
    return Step(tiles: try buffer(tiles), sorted: try buffer(sorted), routes: try buffer(routes), expected: expected, first: first)
}

struct Inputs {
    let stores: [MTLBuffer?]
    let shared: MTLBuffer
    let input: MTLBuffer
    let pairs: MTLBuffer
    let hidden: MTLBuffer
    let states: MTLBuffer  // of chained passes
    let output: MTLBuffer
}

/// How the dispatches of a command are grouped.
enum Grouping {
    case all       // one dispatch for the products of a block's experts
    case each      // one dispatch for each expert, side by side
    case sorted    // as `all`, with the longest tiles of a block first
    case free      // as `all`, without waiting between blocks: what the waits cost
}

let queue: MTLCommandQueue = device.makeCommandQueue()!

func run(_ encode: (MTLComputeCommandEncoder) -> Void) throws -> Double {
    guard let command = queue.makeCommandBuffer(),
          let encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent) else {
        throw Failure(details: "Command creation failed")
    }
    encode(encoder)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw command.error ?? Failure(details: "GPU command failed") }
    return (command.gpuEndTime - command.gpuStartTime) * 1000
}

func pass(_ kernels: Kernels, _ variant: Variant, _ step: Step, _ inputs: Inputs, _ grouping: Grouping) throws -> Double {
    let store = inputs.stores[variant.layout]!
    let threads = MTLSize(width: variant.simds * 32, height: 1, depth: 1)
    if variant.chained {
        let words = 1 + variant.downGroups
        memset(inputs.states.contents(), 0, step.first[blocks] * words * 4)
        return try run { encoder in
            encoder.setComputePipelineState(kernels.gateUp)
            for (index, item) in [store, inputs.shared, step.tiles, step.routes, inputs.input, inputs.hidden, inputs.pairs,
                                  inputs.output, inputs.states].enumerated() {
                encoder.setBuffer(item, offset: 0, index: index)
            }
            for block in 0..<blocks {
                let first = step.first[block]
                var count = UInt32(step.first[block + 1] - first)
                encoder.setBuffer(grouping == .sorted ? step.sorted : step.tiles, offset: first * MemoryLayout<Tile>.stride, index: 2)
                encoder.setBuffer(inputs.states, offset: first * words * 4, index: 8)
                encoder.setBytes(&count, length: 4, index: 9)
                encoder.dispatchThreadgroups(MTLSize(width: Int(count) * (variant.gateUpGroups + variant.downGroups), height: 1, depth: 1),
                                             threadsPerThreadgroup: threads)
                if grouping != .free { encoder.memoryBarrier(scope: .buffers) }
            }
        }
    }
    return try run { encoder in
        func dispatch(_ gateUp: Bool, _ block: Int) {
            encoder.setComputePipelineState(gateUp ? kernels.gateUp : kernels.down)
            encoder.setBuffer(store, offset: 0, index: 0)
            encoder.setBuffer(inputs.shared, offset: 0, index: 1)
            if gateUp {
                encoder.setBuffer(step.routes, offset: 0, index: 3)
                encoder.setBuffer(inputs.input, offset: 0, index: 4)
                encoder.setBuffer(inputs.hidden, offset: 0, index: 5)
                encoder.setBuffer(inputs.pairs, offset: 0, index: 6)
            } else {
                encoder.setBuffer(inputs.hidden, offset: 0, index: 3)
                encoder.setBuffer(inputs.output, offset: 0, index: 4)
            }
            let each = gateUp ? variant.gateUpGroups : variant.downGroups
            let tiles = step.first[block]..<step.first[block + 1]
            let parts = grouping == .each ? tiles.map { $0..<$0 + 1 } : [tiles]
            for part in parts {
                encoder.setBuffer(grouping == .sorted ? step.sorted : step.tiles, offset: part.lowerBound * MemoryLayout<Tile>.stride, index: 2)
                encoder.dispatchThreadgroups(MTLSize(width: part.count * each, height: 1, depth: 1), threadsPerThreadgroup: threads)
            }
        }
        if grouping == .free {
            for block in 0..<blocks { dispatch(true, block) }
            encoder.memoryBarrier(scope: .buffers)
            for block in 0..<blocks { dispatch(false, block) }
        } else {
            for block in 0..<blocks {
                dispatch(true, block)
                encoder.memoryBarrier(scope: .buffers)
                dispatch(false, block)
                encoder.memoryBarrier(scope: .buffers)
            }
        }
    }
}

func readPass(_ kernel: MTLComputePipelineState, _ step: Step, _ inputs: Inputs) throws -> Double {
    try run { encoder in
        encoder.setComputePipelineState(kernel)
        encoder.setBuffer(inputs.stores.compactMap { $0 }[0], offset: 0, index: 0)
        encoder.setBuffer(inputs.output, offset: 0, index: 2)
        for block in 0..<blocks {
            let tiles = step.first[block]..<step.first[block + 1]
            encoder.setBuffer(step.tiles, offset: tiles.lowerBound * MemoryLayout<Tile>.stride, index: 1)
            encoder.dispatchThreadgroups(MTLSize(width: tiles.count * 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
        }
    }
}

/// The largest error of a route, over the root mean square of its scalar result.
func error(_ step: Step, _ inputs: Inputs, _ expected: Data) -> Double {
    let output = inputs.output.contents().bindMemory(to: Float.self, capacity: step.routeCount * width)
    return expected.withUnsafeBytes { bytes in
        let wanted = bytes.bindMemory(to: Float.self)
        var worst = 0.0
        for (route, source) in step.expected.enumerated() {
            let base = (source.expert * inputRows + source.row) * width
            var difference = 0.0, size = 0.0
            for column in 0..<width {
                let want = Double(wanted[base + column])
                let delta = Double(output[route * width + column]) - want
                difference += delta * delta
                size += want * want
            }
            let relative = (difference / size).squareRoot()
            if !(relative <= worst) { worst = relative.isNaN ? .infinity : relative }
        }
        return worst
    }
}

func median(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    return sorted.count % 2 == 1 ? sorted[sorted.count / 2] : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
}

func text(_ value: Double) -> String { String(format: "%.3f", value) }

// ---- modes ----

/// Which operand types the matrix product accepts. A 4-bit operand would let
/// it read Q4_K codes without a decoder.
func probe(_ source: String) {
    print("\(device.name), \(ProcessInfo.processInfo.operatingSystemVersionString)")
    for left in ["half", "bfloat"] {
        for right in ["half", "int8_t", "uint8_t", "int4b_format", "uint4b_format"] {
            let test = """
            #include <metal_stdlib>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal; using namespace mpp::tensor_ops;
            kernel void probe(device float *out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
                matmul2d<matmul2d_descriptor(16, 32, 16, false, true, false), execution_simdgroup> op;
                auto l = op.get_left_input_cooperative_tensor<\(left), \(right), float>();
                auto r = op.get_right_input_cooperative_tensor<\(left), \(right), float>();
                auto d = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(l)>, remove_addrspace_t<decltype(r)>, float>();
                op.run(l, r, d);
                out[lane] = d[0];
            }
            """
            do {
                let function = try library(test, [:]).makeFunction(name: "probe")!
                _ = try device.makeComputePipelineState(function: function)
                print("matrix \(left) x \(right): accepted")
            } catch {
                let line = error.localizedDescription.split(separator: "\n").first { $0.contains("error") } ?? "refused"
                print("matrix \(left) x \(right): \(line)")
            }
        }
    }
}

func check(_ source: String, _ inputs: Inputs, _ exact: Data, _ rounded: Data, _ slots: Int, _ all: [Variant]) throws {
    var failures = 0
    for variant in all {
        do {
            let kernels = try kernels(source, variant)
            var worst = 0.0, exactError = 0.0
            for item in cases where !item.shared || variant.macros["SHARED"] == 1 {
                let step = try step(item, slots, 7)
                for grouping in [Grouping.all, .each, .sorted, .free] {
                    memset(inputs.output.contents(), 0xFF, inputs.output.length)
                    _ = try pass(kernels, variant, step, inputs, grouping)
                    worst = max(worst, error(step, inputs, variant.bf16 ? rounded : exact))
                    exactError = max(exactError, error(step, inputs, exact))
                }
            }
            let passed = worst <= variant.limit
            failures += passed ? 0 : 1
            print("\(passed ? "pass" : "FAIL") \(variant.name): error \(String(format: "%.2e", worst)) of limit \(variant.limit), against unrounded hidden rows \(String(format: "%.2e", exactError))")
        } catch {
            failures += 1
            print("FAIL \(variant.name): \(error.localizedDescription)")
        }
    }
    guard failures == 0 else { throw Failure(details: "\(failures) of \(all.count) kernels failed") }
    print("All \(all.count) kernels match the scalar decoders")
}

struct Arm {
    let name: String
    let visit: (Step) throws -> Double
}

func time(_ source: String, _ inputs: Inputs, _ slots: Int, _ rounds: Int, _ all: [Variant], _ wanted: [String]?) throws {
    let reader = try pipeline(library(source, [:]), "lwie_expert_read")
    let compiled = try all.map { ($0, try kernels(source, $0)) }
    print("\(device.name), \(slots) slots a store, \(rounds) rounds, \(blocks) blocks a command, GPU ms")
    for item in cases where wanted?.contains(item.name) ?? true {
        var arms: [Arm] = [Arm(name: "read only") { try readPass(reader, $0, inputs) }]
        for (variant, kernels) in compiled where item.shared == (variant.macros["SHARED"] == 1) {
            arms.append(Arm(name: variant.name) { try pass(kernels, variant, $0, inputs, .all) })
            let split = ["split4", "split4-shared", "chained", "chained-shared"].contains { variant.name.hasSuffix($0) }
            if split || ["file-rows", "file-mixed", "nibbles-mixed"].contains(variant.name) {
                arms.append(Arm(name: variant.name + " sorted") { try pass(kernels, variant, $0, inputs, .sorted) })
            }
            if split || ["file-rows", "file-matrix", "file-mixed", "nibbles-mixed"].contains(variant.name) || item.shared {
                arms.append(Arm(name: variant.name + " each") { try pass(kernels, variant, $0, inputs, .each) })
                arms.append(Arm(name: variant.name + " free") { try pass(kernels, variant, $0, inputs, .free) })
            }
        }
        // The control runs twice in a round, so its own difference is the noise.
        guard arms.count > 1 else { continue }
        arms.append(Arm(name: arms[1].name + " again", visit: arms[1].visit))
        var samples = Array(repeating: [Double](), count: arms.count)
        for round in 0..<rounds {
            // Every arm of a round reads the same experts, and each round others.
            let step = try step(item, slots, UInt64(round + 1))
            let order = round % 2 == 0 ? Array(arms.indices) : arms.indices.reversed()
            for index in order {
                _ = try arms[index].visit(step)
                samples[index].append(median(try (0..<3).map { _ in try arms[index].visit(step) }))
            }
        }
        let experts = (item.distinct ?? 8) * blocks
        print("\n\(item.name): \(item.rows) rows, \(experts / blocks) routed experts a block\(item.shared ? " and the shared one" : ""), \(text(Double(experts * expertBytes) / 1e9)) GB routed")
        print("| Kernel | Median | Least | Most | Against \(arms[1].name), median | Least | Most |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (index, arm) in arms.enumerated() {
            let paired = zip(samples[index], samples[1]).map { $0 - $1 }
            print("| \(arm.name) | \(text(median(samples[index]))) | \(text(samples[index].min()!)) | \(text(samples[index].max()!)) | \(text(median(paired))) | \(text(paired.min()!)) | \(text(paired.max()!)) |")
        }
        fflush(stdout)
    }
}

/// Rewrites experts from the file's order, checks the bytes and times a command
/// for the misses of a pass: `nibbles` in the slots, `tiles` from other bytes.
func convert(_ source: String, _ folder: URL, _ rounds: Int) throws {
    let library = try library(source, [:])
    let down = try pipeline(library, "lwie_expert_convert_down"), gateUp = try pipeline(library, "lwie_expert_convert_gate_up")
    let experts = try read(folder, "experts.file"), slots = 1024
    let read = try store(experts, slots)
    print("| Layout | Experts | GPU ms, median | Least | Most |\n| --- | ---: | ---: | ---: | ---: |")
    for (name, inPlace) in [("nibbles", true), ("tiles", false)] {
        let expected = try Data(contentsOf: folder.appendingPathComponent("experts." + name))
        let target = try store(experts, slots)
        var random = Random(state: 0x9e37_79b9_7f4a_7c15)
        func visit(_ from: [UInt32], _ to: [UInt32]) throws -> Double {
            let sources = try buffer(from), list = try buffer(to)
            return try run { encoder in
                encoder.setBuffer(target, offset: 0, index: 0)
                encoder.setBuffer(list, offset: 0, index: 1)
                encoder.setBuffer(inPlace ? target : read, offset: 0, index: 2)
                encoder.setBuffer(sources, offset: 0, index: 3)
                for (kernel, groups) in inPlace ? [(down, 64)] : [(down, 64), (gateUp, 32)] {
                    encoder.setComputePipelineState(kernel)
                    encoder.dispatchThreadgroups(MTLSize(width: from.count * groups, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
        }
        // Every third slot changes and the rest must stay as they were.
        let thirds = (0..<16).map { UInt32($0 * 3) }
        _ = try visit(thirds, thirds)
        for slot in 0..<48 {
            let wanted = slot % 3 == 0 ? expected : experts, from = slot % routed * expertBytes
            let same = wanted.withUnsafeBytes {
                memcmp(target.contents().advanced(by: slot * expertBytes), $0.baseAddress!.advanced(by: from), expertBytes) == 0
            }
            guard same else { throw Failure(details: "\(name): slot \(slot) holds other bytes") }
        }
        for count in [1, 8, 14, 20, 26, 512] {
            let samples = try (0..<rounds * 3).map { _ in
                let to = Array((0..<UInt32(slots)).shuffled(using: &random).prefix(count))
                return try visit(inPlace ? to : Array((0..<UInt32(slots)).shuffled(using: &random).prefix(count)), to)
            }
            print("| \(name) | \(count) | \(text(median(samples))) | \(text(samples.min()!)) | \(text(samples.max()!)) |")
        }
    }
    print("The converted experts hold the bytes of the scalar order")
}

func main() throws {
    var arguments = Array(CommandLine.arguments.dropFirst())
    func option(_ name: String) -> String? {
        guard let at = arguments.firstIndex(of: name), at + 1 < arguments.count else { return nil }
        let value = arguments[at + 1]
        arguments.removeSubrange(at...at + 1)
        return value
    }
    let rounds = Int(option("--rounds") ?? "12") ?? 12
    let slots = Int(option("--slots") ?? "1536") ?? 1536
    let only = option("--only")?.split(separator: ",").map(String.init)
    let wantedCases = option("--cases")?.split(separator: ",").map(String.init)
    guard arguments.count == 3 else {
        throw Failure(details: "Usage: expert_pass probe|check|convert|time SOURCE FOLDER [--rounds N] [--slots N] [--only NAME,...] [--cases NAME,...]")
    }
    let source = try String(contentsOf: URL(fileURLWithPath: arguments[1]), encoding: .utf8)
    if arguments[0] == "probe" { return probe(source) }
    let folder = URL(fileURLWithPath: arguments[2])
    if arguments[0] == "convert" { return try convert(source, folder, rounds) }
    let all = variants().filter { only?.contains($0.name) ?? true }
    guard !all.isEmpty else { throw Failure(details: "No kernel has that name") }
    let values: [Float16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    let inputs = Inputs(
        stores: try layouts.enumerated().map { index, name in
            all.contains { $0.layout == index } ? try store(read(folder, "experts." + name), slots) : nil
        },
        shared: try upload(read(folder, "shared.file")),
        input: try upload(read(folder, "input.bf16")),
        pairs: try buffer((0..<256).flatMap { [values[$0 & 15], values[$0 >> 4]] }),
        // The largest step has 72 routes a block. Hidden rows can be FP32, and
        // the 4-bit product reads up to 15 rows past the last.
        hidden: try buffer((blocks * 72 + 15) * inner * 4),
        states: try buffer(blocks * 72 * 65 * 4),
        output: try buffer(blocks * 72 * width * 4))
    switch arguments[0] {
    case "check": try check(source, inputs, read(folder, "output.f32"), read(folder, "output-bf16.f32"), slots, all)
    case "time": try time(source, inputs, slots, rounds, all, wantedCases)
    default: throw Failure(details: "Unknown mode " + arguments[0])
    }
}

do { try main() } catch {
    FileHandle.standardError.write(Data("Expert pass: \(error.localizedDescription)\n".utf8))
    exit(1)
}
