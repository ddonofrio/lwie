// Checks and times the expert pass of src/expert_pass.metal.
//
//   expert_pass probe  SOURCE FOLDER
//   expert_pass check  SOURCE FOLDER
//   expert_pass convert SOURCE FOLDER [--rounds N]
//   expert_pass time   SOURCE FOLDER [--rounds N] [--slots N] [--only NAME,...] [--cases NAME,...]
//   expert_pass compare SOURCE FOLDER METALLIB [--rounds N] [--only NAME,...] [--cases NAME,...]
//   With --only forms: the chosen kernel and what may bring it closer to the bandwidth.
//   expert_pass beside SOURCE FOLDER MODEL [--rounds N] [--cases NAME,...]
//
// MODEL is any large file, best the model's: `beside` reads it from the SSD
// while the GPU works. METALLIB is the splash.metallib that Splash's own build makes. FOLDER comes from examples/expert_fixture.rs. Times are GPU milliseconds of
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
    var downGroups: Int { width / 32 / simds / (macros["TURNS"] ?? 1) }
    /// The output rows are BF16.
    var narrow: Bool { macros["OUTPUT_BF16"] == 1 }
    var sharedTiles: Bool { macros["SHARED_TILES"] == 1 }
    /// Both products in one dispatch.
    var chained: Bool { (macros["CHAINED"] ?? 0) > 0 }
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
    // The same without a copy of the hidden rows, in threadgroups of two or four SIMD groups.
    for (layout, name) in layouts.enumerated() where name == "columns" || name == "tiles" {
        for (pieces, from) in [(2, 1), (4, 1), (4, 3)] where name == "tiles" || from == 1 {
            result.append(Variant(name: "\(name)-walk-chained-loaded-split\(pieces)\(from == 1 ? "" : "-from3")-shared", layout: layout,
                                  macros: joined.merging(["CHAINED": 2, "PIECES": pieces, "SIMDS": pieces, "METHOD": 1,
                                                          "SHARED": 1, "NIBBLE_FROM": from]) { $1 }))
        }
    }
    // And with the scales of down decoded once for each column.
    for (layout, name) in layouts.enumerated() where name == "columns" || name == "tiles" {
        result.append(Variant(name: "\(name)-walk-chained-staged-split2-shared", layout: layout,
                              macros: joined.merging(["CHAINED": 2, "PIECES": 2, "SIMDS": 2, "METHOD": 1, "SHARED": 1, "STAGED": 1]) { $1 }))
        result.append(Variant(name: "\(name)-walk-chained-once-split2-shared", layout: layout,
                              macros: joined.merging(["CHAINED": 2, "PIECES": 2, "SIMDS": 2, "METHOD": 1, "SHARED": 1, "STAGED": 1,
                                                      "ROW_ONCE": 1]) { $1 }))
    }
    // The last of those is the chosen form. One choice changed at a time, and then together.
    let once = joined.merging(["CHAINED": 2, "PIECES": 2, "SIMDS": 2, "METHOD": 1, "SHARED": 1, "STAGED": 1, "ROW_ONCE": 1]) { $1 }
    let same = ["NARROW": 1, "LEAN": 1, "SHARED_TILES": 1, "AHEAD": 1]
    let forms: [(String, [String: Int])] = [
        ("narrow", ["NARROW": 1]), ("lean", ["LEAN": 1]), ("shared-tiles", ["SHARED_TILES": 1]), ("ahead", ["AHEAD": 1]),
        ("step32", ["STEP": 32]), ("turns2", ["TURNS": 2]), ("output16", ["OUTPUT_BF16": 1]), ("same", same),
        ("two", ["NARROW": 1, "STEP": 32]), ("three", ["NARROW": 1, "STEP": 32, "OUTPUT_BF16": 1]),
        ("four", ["NARROW": 1, "STEP": 32, "OUTPUT_BF16": 1, "SHARED_TILES": 1]),
        ("no-lean", ["NARROW": 1, "STEP": 32, "OUTPUT_BF16": 1, "SHARED_TILES": 1, "AHEAD": 1]),
        ("no-ahead", ["NARROW": 1, "STEP": 32, "OUTPUT_BF16": 1, "SHARED_TILES": 1, "LEAN": 1]),
        ("no-output16", ["NARROW": 1, "STEP": 32, "SHARED_TILES": 1, "LEAN": 1, "AHEAD": 1]),
        ("every", same.merging(["STEP": 32, "OUTPUT_BF16": 1]) { $1 }),
    ]
    for (name, more) in forms {
        result.append(Variant(name: "tiles-once-\(name)-shared", layout: 4, macros: once.merging(more) { $1 }))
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
    // The shared variants above compute down with METHOD 0 below three rows.
    result.append(Variant(name: "nibbles-split4-from1-shared", layout: 3, macros: shared.merging(["PIECES": 4]) { $1 }))
    for pieces in [2, 4] {
        for from in [1, 2, 3] where (pieces, from) != (4, 3) {
            result.append(Variant(name: "tiles-walk-split\(pieces)-from\(from)-shared", layout: 4,
                                  macros: shared.merging(["METHOD": 1, "PIECES": pieces, "NIBBLE_FROM": from]) { $1 }))
        }
    }
    // The matrix units read 16 columns of the shared gate or up at a time.
    result.append(Variant(name: "tiles-walk-split2-direct-shared", layout: 4,
                          macros: shared.merging(["METHOD": 1, "PIECES": 2, "DIRECT": 1]) { $1 }))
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

/// The steps of `compare`, all with the shared expert. The counts at 3, 5 and 6
/// rows lie between those that Splash's steps touched.
let compared = [(1, 8), (2, 13), (3, 16), (4, 19), (5, 22), (6, 24), (8, 28)].map { rows, distinct in
    Case(name: "rows-\(rows)", rows: rows, distinct: rows == 1 ? nil : distinct, shared: true)
}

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
    let leading: MTLBuffer  // each block's tiles, the shared one first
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
    let leading = zip(first, first.dropFirst()).flatMap { start, end in
        tiles[start..<end].filter { $0.shared == 1 } + tiles[start..<end].filter { $0.shared == 0 }
    }
    return Step(tiles: try buffer(tiles), sorted: try buffer(sorted), leading: try buffer(leading), routes: try buffer(routes), expected: expected, first: first)
}

struct Inputs {
    let stores: [MTLBuffer?]
    let shared: MTLBuffer
    let sharedTiles: MTLBuffer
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
    case leading   // as `all`, with the shared expert first
    case free      // as `all`, without waiting between blocks: what the waits cost
}

extension Step {
    func order(_ grouping: Grouping) -> MTLBuffer {
        switch grouping {
        case .sorted: return sorted
        case .leading: return leading
        default: return tiles
        }
    }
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

/// One product of the experts of `count` tiles.
func dispatch(_ encoder: MTLComputeCommandEncoder, gateUp: Bool, _ kernels: Kernels, _ variant: Variant, _ store: MTLBuffer,
              _ inputs: Inputs, _ routes: MTLBuffer, _ tiles: MTLBuffer, _ first: Int, _ count: Int) {
    encoder.setComputePipelineState(gateUp ? kernels.gateUp : kernels.down)
    encoder.setBuffer(store, offset: 0, index: 0)
    encoder.setBuffer(variant.sharedTiles ? inputs.sharedTiles : inputs.shared, offset: 0, index: 1)
    encoder.setBuffer(tiles, offset: first * MemoryLayout<Tile>.stride, index: 2)
    if gateUp {
        encoder.setBuffer(routes, offset: 0, index: 3)
        encoder.setBuffer(inputs.input, offset: 0, index: 4)
        encoder.setBuffer(inputs.hidden, offset: 0, index: 5)
        encoder.setBuffer(inputs.pairs, offset: 0, index: 6)
    } else {
        encoder.setBuffer(inputs.hidden, offset: 0, index: 3)
        encoder.setBuffer(inputs.output, offset: 0, index: 4)
    }
    encoder.dispatchThreadgroups(MTLSize(width: count * (gateUp ? variant.gateUpGroups : variant.downGroups), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: variant.simds * 32, height: 1, depth: 1))
}

/// `between` runs after each block, which has ended by then.
func pass(_ kernels: Kernels, _ variant: Variant, _ step: Step, _ inputs: Inputs, _ grouping: Grouping,
          between: (MTLComputeCommandEncoder) -> Void = { _ in }) throws -> Double {
    let store = inputs.stores[variant.layout]!
    let threads = MTLSize(width: variant.simds * 32, height: 1, depth: 1)
    if variant.chained {
        let words = 1 + variant.downGroups
        memset(inputs.states.contents(), 0, step.first[blocks] * words * 4)
        return try run { encoder in
            encoder.setComputePipelineState(kernels.gateUp)
            for (index, item) in [store, variant.sharedTiles ? inputs.sharedTiles : inputs.shared, step.tiles, step.routes, inputs.input, inputs.hidden, inputs.pairs,
                                  inputs.output, inputs.states].enumerated() {
                encoder.setBuffer(item, offset: 0, index: index)
            }
            for block in 0..<blocks {
                let first = step.first[block]
                var count = UInt32(step.first[block + 1] - first)
                encoder.setBuffer(step.order(grouping), offset: first * MemoryLayout<Tile>.stride, index: 2)
                encoder.setBuffer(inputs.states, offset: first * words * 4, index: 8)
                encoder.setBytes(&count, length: 4, index: 9)
                encoder.dispatchThreadgroups(MTLSize(width: Int(count) * (variant.gateUpGroups + variant.downGroups), height: 1, depth: 1),
                                             threadsPerThreadgroup: threads)
                if grouping != .free { encoder.memoryBarrier(scope: .buffers) }
            }
        }
    }
    return try run { encoder in
        func product(_ gateUp: Bool, _ block: Int) {
            let tiles = step.first[block]..<step.first[block + 1]
            let parts = grouping == .each ? tiles.map { $0..<$0 + 1 } : [tiles]
            for part in parts {
                dispatch(encoder, gateUp: gateUp, kernels, variant, store, inputs, step.routes, step.order(grouping), part.lowerBound, part.count)
            }
        }
        if grouping == .free {
            for block in 0..<blocks { product(true, block) }
            encoder.memoryBarrier(scope: .buffers)
            for block in 0..<blocks { product(false, block) }
        } else {
            for block in 0..<blocks {
                product(true, block)
                encoder.memoryBarrier(scope: .buffers)
                product(false, block)
                encoder.memoryBarrier(scope: .buffers)
                between(encoder)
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

/// Widens BF16 outputs where they lie, from the last on, for `error`.
func widen(_ variant: Variant, _ step: Step, _ inputs: Inputs) {
    guard variant.narrow else { return }
    let count = step.routeCount * width, bytes = inputs.output.contents()
    for index in stride(from: count - 1, through: 0, by: -1) {
        bytes.storeBytes(of: UInt32(bytes.load(fromByteOffset: index * 2, as: UInt16.self)) << 16, toByteOffset: index * 4, as: UInt32.self)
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
                    widen(variant, step, inputs)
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
        if arms.count > 1 { try measure(item, arms, slots, rounds) }
    }
}

/// Times the arms of one case. The second is the control, and it runs twice in
/// a round, so its own difference is the noise.
func measure(_ item: Case, _ given: [Arm], _ slots: Int, _ rounds: Int, also: String? = nil) throws {
    let arms = given + [Arm(name: given[1].name + " again", visit: given[1].visit)]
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
    // Each round's arm less the reference of the same round.
    let references = [1] + arms.indices.filter { arms[$0].name == also }
    print("| Kernel | Median | Least | Most |" + references.map { " Against \(arms[$0].name), median | Least | Most |" }.joined())
    print("| --- | ---: | ---: | ---: |" + references.map { _ in " ---: | ---: | ---: |" }.joined())
    for (index, arm) in arms.enumerated() {
        let columns = [samples[index]] + references.map { zip(samples[index], samples[$0]).map { $0 - $1 } }
        print("| \(arm.name) |" + columns.map { " \(text(median($0))) | \(text($0.min()!)) | \(text($0.max()!)) |" }.joined())
    }
    fflush(stdout)
}

/// Splash's own expert passes, from the library that its build makes, over the
/// experts of a store that its own kernel repacked. The numbers below follow
/// its host code at 4250b866: ops/MoE.cpp and metal/abi/MoE.h.
struct Splash {
    /// One matrix, repacked. The codes of all rows come first, then all headers.
    struct Planes {
        let codes: MTLBuffer
        let headers: MTLBuffer
    }

    static let experts = 16
    static let iq4xs: UInt32 = 1, q4k: UInt32 = 0, q80: UInt32 = 6
    static let gateUpColumns = inner / 32, downColumns = width / 64
    /// A tile count, 92 bytes, then an arrival count and a word per down column for each tile.
    static let countBytes = 92, stateBytes = (countBytes + 73 * (1 + downColumns) * 4 + 255) / 256 * 256

    let slots: Int
    let routed: [Planes]
    let shared: [Planes]
    let scales: MTLBuffer
    let slotTable: MTLBuffer
    let states: MTLBuffer
    let hidden: MTLBuffer
    let output: MTLBuffer  // BF16, as Splash's combine reads it
    let chained: MTLComputePipelineState
    let gateUp: MTLComputePipelineState
    let down: MTLComputePipelineState

    init(_ path: String, _ folder: URL, _ slots: Int) throws {
        self.slots = slots
        let library = try device.makeLibrary(URL: URL(fileURLWithPath: path))
        func kernel(_ name: String, _ constants: [UInt32]) throws -> MTLComputePipelineState {
            let values = MTLFunctionConstantValues()
            for (index, constant) in constants.enumerated() {
                var constant = constant
                values.setConstantValue(&constant, type: .uint, index: index)
            }
            let state = try device.makeComputePipelineState(function: try library.makeFunction(name: name, constantValues: values))
            guard state.threadExecutionWidth == 32, state.maxTotalThreadsPerThreadgroup >= 64 else {
                throw Failure(details: name + " does not run 64 threads of 32 lanes")
            }
            return state
        }
        // The formats of gate and up, then those of down, then the column tiles of a down threadgroup.
        let gateUpFormats = [Splash.iq4xs, Splash.q80, Splash.q80, Splash.q80], downFormats = [Splash.q4k, Splash.q80]
        chained = try kernel("moe_expert_gguf_matrix_chained", gateUpFormats + downFormats)
        gateUp = try kernel("moe_expert_gguf_matrix_gate_up", gateUpFormats)
        down = try kernel("moe_expert_gguf_matrix_down", downFormats + [0, 0, 0, 0, 1])

        let repack = try pipeline(library, "gguf_repack")
        func planes(_ bytes: Data, rows: Int, inputs: Int, format: UInt32, rowBytes: Int, codes: Int, copies: Int) throws -> Planes {
            let source = try upload(bytes), target = try buffer(bytes.count)
            var parameters = [UInt32(rows), UInt32(inputs), format, UInt32(rowBytes), 0, UInt32(rows * codes)]
            _ = try run { encoder in
                encoder.setComputePipelineState(repack)
                encoder.setBuffer(source, offset: 0, index: 0)
                encoder.setBuffer(target, offset: 0, index: 1)
                encoder.setBytes(&parameters, length: 24, index: 2)
                encoder.dispatchThreadgroups(MTLSize(width: (rows * inputs / 32 + 255) / 256, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            // Slot s holds expert s % 16, as in the other stores.
            func spread(_ offset: Int, _ length: Int) throws -> MTLBuffer {
                let result = try buffer(length * copies)
                for copy in 0..<copies {
                    result.contents().advanced(by: copy * length).copyMemory(from: target.contents().advanced(by: offset), byteCount: length)
                }
                return result
            }
            return Planes(codes: try spread(0, rows * codes), headers: try spread(rows * codes, rows * (rowBytes - codes)))
        }
        guard slots % Splash.experts == 0 else { throw Failure(details: "The slots must be a multiple of \(Splash.experts)") }
        let file = try read(folder, "experts.file"), sharedFile = try read(folder, "shared.file")
        let gateBytes = inner * 1088, downBytes = width * 288
        func gather(_ offset: Int, _ length: Int) -> Data {
            (0..<Splash.experts).reduce(into: Data()) { $0 += file.subdata(in: $1 * expertBytes + offset..<$1 * expertBytes + offset + length) }
        }
        let experts = Splash.experts, copies = slots / experts
        routed = [
            try planes(gather(0, gateBytes), rows: experts * inner, inputs: width, format: Splash.iq4xs, rowBytes: 1088, codes: 1024, copies: copies),
            try planes(gather(gateBytes, gateBytes), rows: experts * inner, inputs: width, format: Splash.iq4xs, rowBytes: 1088, codes: 1024, copies: copies),
            try planes(gather(2 * gateBytes, downBytes), rows: experts * width, inputs: inner, format: Splash.q4k, rowBytes: 288, codes: 256, copies: copies),
        ]
        let sharedGate = inner * 2176
        shared = [
            try planes(sharedFile.subdata(in: 0..<sharedGate), rows: inner, inputs: width, format: Splash.q80, rowBytes: 2176, codes: 2048, copies: 1),
            try planes(sharedFile.subdata(in: sharedGate..<2 * sharedGate), rows: inner, inputs: width, format: Splash.q80, rowBytes: 2176, codes: 2048, copies: 1),
            try planes(sharedFile.subdata(in: 2 * sharedGate..<sharedFile.count), rows: width, inputs: inner, format: Splash.q80, rowBytes: 544, codes: 512, copies: 1),
        ]
        scales = try buffer([Float](repeating: 1, count: 3 * slots))
        slotTable = try buffer((0..<UInt32(slots)).map { $0 })
        states = try buffer(blocks * Splash.stateBytes)
        // Splash's matrix product may read 31 rows past the last.
        hidden = try buffer((blocks * 72 + 31) * inner * 2)
        output = try buffer(blocks * 72 * width * 2)
    }

    /// The tiles of a step as Splash's grouping writes them. An expert's id is
    /// its slot, and the shared one follows the last slot.
    func tiles(_ step: Step) throws -> MTLBuffer {
        let count = step.first[blocks], tiles = step.tiles.contents().bindMemory(to: Tile.self, capacity: count)
        return try buffer((0..<count).flatMap { index -> [UInt32] in
            let tile = tiles[index]
            return [tile.shared == 1 ? UInt32(slots) : tile.slot, tile.rows, tile.firstRoute]
        })
    }

    func pass(_ step: Step, _ tiles: MTLBuffer, _ rows: Int, _ inputs: Inputs, chained together: Bool, free: Bool = false) throws -> Double {
        memset(states.contents(), 0, states.length)
        for block in 0..<blocks {
            states.contents().storeBytes(of: UInt32(step.first[block + 1] - step.first[block]), toByteOffset: block * Splash.stateBytes, as: UInt32.self)
        }
        let experts = UInt32(slots)
        // No plane holds fifth bits here, so its place repeats the headers.
        let addresses = routed.flatMap { [$0.codes.gpuAddress, $0.headers.gpuAddress, $0.headers.gpuAddress] }
        let gateUpWords: [UInt32] = [UInt32(width), UInt32(inner), experts, Splash.iq4xs, Splash.q80, Splash.iq4xs, Splash.q80,
                                     experts, experts, 0, UInt32(rows), 1]
        let downWords: [UInt32] = [UInt32(inner), UInt32(width), experts, Splash.q4k, Splash.q80, experts, experts, 0]
        let polls: [UInt32] = [4096]
        return try run { encoder in
            encoder.useResources(routed.flatMap { [$0.codes, $0.headers] }, usage: .read)
            func bind(_ buffers: [MTLBuffer], _ parameters: [UInt32], _ block: Int) {
                for (index, item) in buffers.enumerated() { encoder.setBuffer(item, offset: 0, index: index) }
                encoder.setBuffer(tiles, offset: step.first[block] * 12, index: 1)
                encoder.setBuffer(states, offset: block * Splash.stateBytes, index: 2)
                encoder.setBytes(parameters, length: parameters.count * 4, index: buffers.count)
                encoder.setBytes(addresses, length: addresses.count * 8, index: buffers.count + 1)
            }
            func planes(_ matrix: Int) -> [MTLBuffer] { [shared[matrix].codes, shared[matrix].headers, shared[matrix].headers] }
            let threads = MTLSize(width: 64, height: 1, depth: 1)
            let gateUpBuffers = [inputs.input, tiles, states] + planes(0) + planes(1) + [hidden, slotTable, scales, step.routes]
            for block in 0..<blocks {
                let count = step.first[block + 1] - step.first[block]
                if together {
                    encoder.setComputePipelineState(chained)
                    bind(gateUpBuffers + planes(2) + [output], gateUpWords + downWords + polls, block)
                    encoder.dispatchThreadgroups(MTLSize(width: count * (Splash.gateUpColumns + Splash.downColumns), height: 1, depth: 1),
                                                 threadsPerThreadgroup: threads)
                } else {
                    encoder.setComputePipelineState(gateUp)
                    bind(gateUpBuffers, gateUpWords, block)
                    encoder.dispatchThreadgroups(MTLSize(width: Splash.gateUpColumns, height: count, depth: 1), threadsPerThreadgroup: threads)
                    encoder.memoryBarrier(scope: .buffers)
                    encoder.setComputePipelineState(down)
                    bind([hidden, tiles, states] + planes(2) + [output, slotTable, scales], downWords, block)
                    encoder.dispatchThreadgroups(MTLSize(width: Splash.downColumns, height: count, depth: 1), threadsPerThreadgroup: threads)
                }
                if !free { encoder.memoryBarrier(scope: .buffers) }
            }
        }
    }

    /// Widens the output into the buffer that `error` compares.
    func widen(_ step: Step, _ inputs: Inputs) {
        let count = step.routeCount * width
        let from = output.contents().bindMemory(to: UInt16.self, capacity: count)
        let to = inputs.output.contents().bindMemory(to: UInt32.self, capacity: count)
        for index in 0..<count { to[index] = UInt32(from[index]) << 16 }
    }
}

/// Times the passes of LWIE and Splash in the same rounds over the same experts.
/// `splashRounded` rounds the values that Splash stores in BF16.
func compare(_ source: String, _ inputs: Inputs, _ rounded: Data, _ splashRounded: Data, _ splash: Splash, _ rounds: Int, _ all: [Variant], _ wanted: [String]?) throws {
    let reader = try pipeline(library(source, [:]), "lwie_expert_read")
    let compiled = try all.map { ($0, try kernels(source, $0)) }
    let little = try pipeline(library("""
    kernel void lwie_little(device uint *value [[buffer(0)]], uint lane [[thread_position_in_grid]]) { value[lane] += 1; }
    """, [:]), "lwie_little")
    let counter = try buffer(128)
    let picked = compared.filter { wanted?.contains($0.name) ?? true }
    for item in picked {
        let step = try step(item, splash.slots, 7), tiles = try splash.tiles(step)
        for together in [true, false] {
            memset(splash.output.contents(), 0xFF, splash.output.length)
            _ = try splash.pass(step, tiles, item.rows, inputs, chained: together)
            splash.widen(step, inputs)
            let worst = error(step, inputs, splashRounded)
            print("\(item.name): splash\(together ? "-chained" : "-apart") error \(String(format: "%.2e", worst))")
            guard worst <= 5e-3 else { throw Failure(details: "Splash's kernel does not match the scalar decoders") }
        }
        for (variant, kernels) in compiled {
            for grouping in [Grouping.all, .leading, .sorted] {
                memset(inputs.output.contents(), 0xFF, inputs.output.length)
                _ = try pass(kernels, variant, step, inputs, grouping)
                widen(variant, step, inputs)
                let worst = error(step, inputs, rounded)
                guard worst <= variant.limit else { throw Failure(details: "\(variant.name) at \(item.name): error \(worst)") }
            }
        }
    }
    print("Every kernel matches the scalar decoders\n\(device.name), \(splash.slots) slots a store, \(rounds) rounds, \(blocks) blocks a command, GPU ms")
    for item in picked {
        // A step's tiles are written once for Splash, outside the timed command.
        var last: (routes: ObjectIdentifier, tiles: MTLBuffer)?
        func splashArm(_ name: String, _ together: Bool, free: Bool = false) -> Arm {
            Arm(name: name) { step in
                if last?.routes != ObjectIdentifier(step.routes) { last = (ObjectIdentifier(step.routes), try splash.tiles(step)) }
                return try splash.pass(step, last!.tiles, item.rows, inputs, chained: together, free: free)
            }
        }
        var arms = [Arm(name: "read only") { try readPass(reader, $0, inputs) }, splashArm("splash-chained", true)]
        for (variant, kernels) in compiled {
            let form = variant.name.hasPrefix("tiles-once-"), chosen = variant.name == "tiles-walk-chained-once-split2-shared"
            if !form && !chosen { arms.append(Arm(name: variant.name) { try pass(kernels, variant, $0, inputs, .all) }) }
            arms.append(Arm(name: variant.name + " leading") { try pass(kernels, variant, $0, inputs, .leading) })
            // The shared expert first and then those with the most rows, so that short tiles end a block.
            if chosen || variant.name == "tiles-once-every-shared" {
                arms.append(Arm(name: variant.name + " sorted") { try pass(kernels, variant, $0, inputs, .sorted) })
                arms.append(Arm(name: variant.name + " free") { try pass(kernels, variant, $0, inputs, .free) })
            }
        }
        arms.append(splashArm("splash-apart", false))
        let also = compiled.contains { $0.0.name.hasPrefix("tiles-once-") } ? "tiles-walk-chained-once-split2-shared leading" : "splash-apart"
        // What a wait costs: no waits between blocks, and more of them. An
        // extra dispatch does almost nothing, and each waits for the last.
        arms.append(splashArm("splash-chained free", true, free: true))
        if let (variant, kernels) = compiled.first(where: { $0.0.name == "tiles-walk-split4-from1-shared" }) {
            arms.append(Arm(name: variant.name + " free") { try pass(kernels, variant, $0, inputs, .free) })
            for extra in [1, 4, 16] {
                arms.append(Arm(name: "\(variant.name) and \(extra) little dispatches a block") {
                    try pass(kernels, variant, $0, inputs, .all) { encoder in
                        encoder.setComputePipelineState(little)
                        encoder.setBuffer(counter, offset: 0, index: 0)
                        for _ in 0..<extra {
                            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                            encoder.memoryBarrier(scope: .buffers)
                        }
                    }
                })
            }
        }
        try measure(item, arms, splash.slots, rounds, also: also)
    }
}

/// Reads from the SSD beside the GPU, as misses of an engine do: experts of
/// 1,703,936 bytes at random places, past the system's file cache.
final class SSD {
    private let file: Int32, places: Int, lock = NSLock(), readers = DispatchGroup()
    private let target: MTLBuffer
    private var stopped = true, bytes = 0, failed = false
    private var started = DispatchTime.now()
    static let threads = 4

    init(_ path: String) throws {
        file = open(path, O_RDONLY)
        guard file >= 0, fcntl(file, F_NOCACHE, 1) == 0 else { throw Failure(details: "Could not open " + path) }
        places = (Int(lseek(file, 0, SEEK_END)) - expertBytes) / 16384
        guard places > 0 else { throw Failure(details: path + " is too small") }
        target = try buffer(SSD.threads * expertBytes)
    }

    /// Reads up to `rate` bytes a second until `stop`.
    func start(_ rate: Double) {
        stopped = false
        bytes = 0
        started = DispatchTime.now()
        for index in 0..<SSD.threads {
            readers.enter()
            Thread.detachNewThread { [self] in
                defer { readers.leave() }
                let to = target.contents().advanced(by: index * expertBytes)
                while true {
                    lock.lock()
                    let end = stopped, early = Double(bytes) > rate * seconds()
                    if !end && !early { bytes += expertBytes }
                    lock.unlock()
                    if end { return }
                    if early { usleep(200); continue }
                    let read = pread(file, to, expertBytes, off_t(Int.random(in: 0..<places) * 16384))
                    if read != expertBytes { lock.lock(); failed = true; lock.unlock() }
                }
            }
        }
    }

    private func seconds() -> Double { Double(DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds) / 1e9 }

    /// Bytes read and the seconds that it took.
    func stop() throws -> (bytes: Double, seconds: Double) {
        lock.lock()
        stopped = true
        lock.unlock()
        readers.wait()
        guard !failed else { throw Failure(details: "An SSD read failed") }
        return (Double(bytes), seconds())
    }
}

/// A step in which some experts have just come from the SSD, in the file's order.
struct Missing {
    let step: Step
    let slots: [Int]        // of the missing experts, by number
    let first: [Int]        // the first missing expert of each block, then the count
    let parted: MTLBuffer   // each block's tiles, the missing ones last
    let staged: MTLBuffer   // the tiles of the missing experts, over the staging bytes
    let list: MTLBuffer     // the slots
    let numbers: MTLBuffer  // 0, 1, 2 ...
    var count: Int { slots.count }

    init(_ step: Step, _ misses: Int, _ seed: UInt64) throws {
        self.step = step
        var random = Random(state: seed &* 0x9e37_79b9_7f4a_7c15 | 1)
        let tiles = step.tiles.contents().bindMemory(to: Tile.self, capacity: step.first[blocks])
        var all: [Tile] = [], staged: [Tile] = [], slots: [Int] = [], first = [0]
        let chosen = Set((0..<step.first[blocks]).filter { tiles[$0].shared == 0 }.shuffled(using: &random).prefix(misses))
        for block in 0..<blocks {
            let range = step.first[block]..<step.first[block + 1]
            all += range.filter { !chosen.contains($0) }.map { tiles[$0] }
            for index in range where chosen.contains(index) {
                var tile = tiles[index]
                all.append(tile)
                tile.slot = UInt32(slots.count)
                staged.append(tile)
                slots.append(Int(tiles[index].slot))
            }
            first.append(slots.count)
        }
        self.slots = slots
        self.first = first
        parted = try buffer(all)
        self.staged = try buffer(staged)
        list = try buffer(slots.map { UInt32($0) })
        numbers = try buffer((0..<UInt32(slots.count)).map { $0 })
    }
}

/// What a step does with an expert that it misses.
enum Miss: String, CaseIterable {
    case none = "tiles, none missing"
    case tilesBefore = "tiles, converted before the block"
    case tilesBeside = "tiles, converted beside the resident experts"
    case tilesLater = "tiles, run in the file's order and converted beside down"
    case tilesApart = "tiles, run in the file's order and converted after the step, step alone"
    case tilesApartWhole = "tiles, run in the file's order and converted after the step, both commands"
    case nibblesBefore = "nibbles, converted before the block"
    case nibblesBeside = "nibbles, converted beside the resident experts"
    case file = "file's order, no conversion"

    var layout: Int {
        switch self {
        case .file: return 0
        case .nibblesBefore, .nibblesBeside: return 3
        default: return 4
        }
    }
}

/// Times a step with misses, with and without reads from the SSD beside it.
func beside(_ source: String, _ inputs: Inputs, _ folder: URL, _ model: String, _ slots: Int, _ rounds: Int, _ all: [Variant], _ wanted: [String]?) throws {
    let convert = try library(source, [:])
    let convertDown = try pipeline(convert, "lwie_expert_convert_down"), convertGateUp = try pipeline(convert, "lwie_expert_convert_gate_up")
    let file = try read(folder, "experts.file"), rounded = try read(folder, "output-bf16.f32")
    let arranged = try [0: file, 3: read(folder, "experts.nibbles"), 4: read(folder, "experts.tiles")]
    let staging = try buffer(32 * expertBytes), ssd = try SSD(model)
    let compiled = try Dictionary(uniqueKeysWithValues: all.map { ($0.name, ($0, try kernels(source, $0))) })

    /// The kernel of a layout for a step of `rows`.
    func chosen(_ layout: Int, _ rows: Int) -> (Variant, Kernels) {
        switch layout {
        case 0: return compiled["file-split4-shared"]!
        case 3: return compiled["nibbles-split4-from1-shared"]!
        default: return compiled[rows == 1 ? "tiles-walk-split4-shared" : "tiles-walk-split4-from1-shared"]!
        }
    }

    /// Puts the missing experts where the arm finds them after an SSD read.
    func arrive(_ missing: Missing, _ miss: Miss) {
        file.withUnsafeBytes { bytes in
            for (number, slot) in missing.slots.enumerated() {
                let from = bytes.baseAddress!.advanced(by: slot % routed * expertBytes)
                switch miss {
                case .none: break
                case .file, .nibblesBefore, .nibblesBeside:
                    inputs.stores[miss.layout]!.contents().advanced(by: slot * expertBytes).copyMemory(from: from, byteCount: expertBytes)
                default:
                    staging.contents().advanced(by: number * expertBytes).copyMemory(from: from, byteCount: expertBytes)
                }
            }
        }
    }

    func visit(_ missing: Missing, _ rows: Int, _ miss: Miss) throws -> Double {
        arrive(missing, miss)
        let (variant, kernels) = chosen(miss.layout, rows), (fileVariant, fileKernels) = chosen(0, rows)
        let store = inputs.stores[miss.layout]!, step = missing.step
        let apart = miss == .tilesApart || miss == .tilesApartWhole
        func rewrite(_ encoder: MTLComputeCommandEncoder, _ first: Int, _ count: Int) {
            let inPlace = miss.layout == 3
            encoder.setBuffer(store, offset: 0, index: 0)
            encoder.setBuffer(missing.list, offset: first * 4, index: 1)
            encoder.setBuffer(inPlace ? store : staging, offset: 0, index: 2)
            encoder.setBuffer(inPlace ? missing.list : missing.numbers, offset: first * 4, index: 3)
            for (kernel, groups) in inPlace ? [(convertDown, 64)] : [(convertDown, 64), (convertGateUp, 32)] {
                encoder.setComputePipelineState(kernel)
                encoder.dispatchThreadgroups(MTLSize(width: count * groups, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
        let time = try run { encoder in
            func part(_ gateUp: Bool, _ first: Int, _ count: Int) {
                guard count > 0 else { return }
                dispatch(encoder, gateUp: gateUp, kernels, variant, store, inputs, step.routes, missing.parted, first, count)
            }
            func staged(_ gateUp: Bool, _ first: Int, _ count: Int) {
                dispatch(encoder, gateUp: gateUp, fileKernels, fileVariant, staging, inputs, step.routes, missing.staged, first, count)
            }
            func wait() { encoder.memoryBarrier(scope: .buffers) }
            for block in 0..<blocks {
                let first = step.first[block], count = step.first[block + 1] - first
                let absent = missing.first[block], absentCount = missing.first[block + 1] - absent
                let resident = count - absentCount
                if absentCount == 0 || miss == .none || miss == .file {
                    part(true, first, count); wait()
                    part(false, first, count); wait()
                    continue
                }
                switch miss {
                case .tilesBefore, .nibblesBefore:
                    rewrite(encoder, absent, absentCount); wait()
                    part(true, first, count); wait()
                    part(false, first, count); wait()
                case .tilesBeside, .nibblesBeside:
                    rewrite(encoder, absent, absentCount); part(true, first, resident); wait()
                    part(true, first + resident, absentCount); part(false, first, resident); wait()
                    part(false, first + resident, absentCount); wait()
                default:
                    part(true, first, resident); staged(true, absent, absentCount); wait()
                    part(false, first, resident); staged(false, absent, absentCount)
                    if !apart { rewrite(encoder, absent, absentCount) }
                    wait()
                }
            }
        }
        guard apart else { return time }
        let later = try run { rewrite($0, 0, missing.count) }
        return miss == .tilesApart ? time : time + later
    }

    let steps = [(1, 14), (4, 14), (4, 26), (8, 26)].map { rows, misses in
        (name: "rows-\(rows)-misses-\(misses)", item: compared.first { $0.rows == rows }!, misses: misses)
    }.filter { wanted?.contains($0.name) ?? true }
    for (name, item, misses) in steps {
        let missing = try Missing(step(item, slots, 7), misses, 7)
        for miss in Miss.allCases {
            // Without its conversion, a missing expert would give zeros.
            if miss.layout == 4 && miss != .none {
                for slot in missing.slots { memset(inputs.stores[4]!.contents().advanced(by: slot * expertBytes), 0, expertBytes) }
            }
            memset(inputs.output.contents(), 0xFF, inputs.output.length)
            _ = try visit(missing, item.rows, miss)
            let worst = error(missing.step, inputs, rounded)
            guard worst <= 5e-3 else { throw Failure(details: "\(name), \(miss.rawValue): error \(worst)") }
            for slot in missing.slots {
                let same = arranged[miss.layout]!.withUnsafeBytes {
                    memcmp(inputs.stores[miss.layout]!.contents().advanced(by: slot * expertBytes),
                           $0.baseAddress!.advanced(by: slot % routed * expertBytes), expertBytes) == 0
                }
                guard same else { throw Failure(details: "\(name), \(miss.rawValue): slot \(slot) holds other bytes") }
            }
        }
    }
    print("Every arm matches the scalar decoders and leaves its slots in order\n\(device.name), \(slots) slots a store, \(rounds) rounds, \(blocks) blocks a command, GPU ms")

    // A cycle of code misses up to 26 experts in about 22 ms.
    let loads: [(name: String, rate: Double)] = [("no reads", 0), ("reads at up to 2 GB/s", 2e9), ("reads as fast as the SSD gives them", .infinity)]
    for (name, item, misses) in steps {
        var samples = Array(repeating: Array(repeating: [Double](), count: Miss.allCases.count), count: loads.count)
        var amount = Array(repeating: (bytes: 0.0, seconds: 0.0), count: loads.count)
        for round in 0..<rounds {
            let missing = try Missing(step(item, slots, UInt64(round + 1)), misses, UInt64(round + 1))
            let forward = round % 2 == 0
            for load in forward ? Array(loads.indices) : loads.indices.reversed() {
                if loads[load].rate > 0 {
                    ssd.start(loads[load].rate)
                    usleep(20_000)
                }
                for index in forward ? Array(Miss.allCases.indices) : Miss.allCases.indices.reversed() {
                    let miss = Miss.allCases[index]
                    _ = try visit(missing, item.rows, miss)
                    samples[load][index].append(median(try (0..<3).map { _ in try visit(missing, item.rows, miss) }))
                }
                if loads[load].rate > 0 {
                    let done = try ssd.stop()
                    amount[load].bytes += done.bytes
                    amount[load].seconds += done.seconds
                }
            }
        }
        for (load, values) in zip(loads.indices, samples) {
            let speed = loads[load].rate > 0 ? ", \(text(amount[load].bytes / amount[load].seconds / 1e9)) GB/s read" : ""
            print("\n\(name), \(loads[load].name)\(speed)")
            print("| Missing experts | Median | Least | Most | Against none missing, median | Least | Most |")
            print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for (index, miss) in Miss.allCases.enumerated() {
                let paired = zip(values[index], values[0]).map { $0 - $1 }
                print("| \(miss.rawValue) | \(text(median(values[index]))) | \(text(values[index].min()!)) | \(text(values[index].max()!)) | \(text(median(paired))) | \(text(paired.min()!)) | \(text(paired.max()!)) |")
            }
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
    let comparing = arguments.first == "compare", missing = arguments.first == "beside"
    guard arguments.count == (comparing || missing ? 4 : 3) else {
        throw Failure(details: "Usage: expert_pass probe|check|convert|time SOURCE FOLDER, compare SOURCE FOLDER METALLIB or beside SOURCE FOLDER MODEL, then [--rounds N] [--slots N] [--only NAME,...] [--cases NAME,...]")
    }
    let source = try String(contentsOf: URL(fileURLWithPath: arguments[1]), encoding: .utf8)
    if arguments[0] == "probe" { return probe(source) }
    let folder = URL(fileURLWithPath: arguments[2])
    if arguments[0] == "convert" { return try convert(source, folder, rounds) }
    let all = variants().filter { variant in
        if missing {
            return ["file-split4-shared", "nibbles-split4-from1-shared", "tiles-walk-split4-shared", "tiles-walk-split4-from1-shared"].contains(variant.name)
        }
        if only == ["forms"] { return variant.name.hasPrefix("tiles-once-") || variant.name == "tiles-walk-chained-once-split2-shared" }
        if let only { return only.contains(variant.name) }
        return !comparing || variant.name.hasPrefix("tiles-walk-split") && variant.name.hasSuffix("-shared")
    }
    guard !all.isEmpty else { throw Failure(details: "No kernel has that name") }
    let values: [Float16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    let inputs = Inputs(
        stores: try layouts.enumerated().map { index, name in
            all.contains { $0.layout == index } ? try store(read(folder, "experts." + name), slots) : nil
        },
        shared: try upload(read(folder, "shared.file")),
        sharedTiles: try upload(read(folder, "shared.tiles")),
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
    case "compare":
        guard all.allSatisfy({ $0.macros["SHARED"] == 1 }) else { throw Failure(details: "compare takes the shared kernels only") }
        try compare(source, inputs, read(folder, "output-bf16.f32"), read(folder, "output-splash.f32"), Splash(arguments[3], folder, slots), rounds, all, wantedCases)
    case "beside": try beside(source, inputs, folder, arguments[3], slots, rounds, all, wantedCases)
    default: throw Failure(details: "Unknown mode " + arguments[0])
    }
}

do { try main() } catch {
    FileHandle.standardError.write(Data("Expert pass: \(error.localizedDescription)\n".utf8))
    exit(1)
}
