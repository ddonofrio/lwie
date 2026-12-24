// How a kernel finds an expert: its slot number in the table of the store, 40
// rows of 256, and the chunk of 32 slots that holds it. Put this source before
// that of a kernel.
#include <metal_stdlib>

constant constexpr uint LWIE_CHUNK_SLOTS = 32, LWIE_SLOT_BYTES = 1703936, LWIE_ABSENT = 0xFFFFFFFFu;

struct LwieChunk {
    device const uchar *slots;
};

// ONE_BUFFER 1 takes `chunks` as the slots themselves, one after another. For
// measurements only.
inline device const uchar *lwie_slot(device const LwieChunk *chunks, uint slot) {
#if ONE_BUFFER
    return (device const uchar *)chunks + ulong(slot) * LWIE_SLOT_BYTES;
#endif
    return chunks[slot / LWIE_CHUNK_SLOTS].slots + slot % LWIE_CHUNK_SLOTS * LWIE_SLOT_BYTES;
}
