use std::io::{self, Read};

#[target_feature(enable = "dotprod")]
pub(super) unsafe fn pack(
    source: &mut impl Read,
    dest: &mut [u8],
    norms: &mut [u8],
    rows: usize,
    blocks: usize,
) -> io::Result<()> {
    super::pack_rows(
        source,
        dest,
        norms,
        rows,
        blocks,
        |raw, upper, lower| unsafe { emit_dot(raw, upper, lower) },
    )
}

use std::arch::{aarch64::*, asm};

#[target_feature(enable = "dotprod")]
pub(super) unsafe fn emit_dot(
    raw: &[u8; 32],
    upper: &mut [u8; 16],
    lower: &mut [u8; 16],
) -> (i32, i32) {
    // The deinterleaving load reads one Q8 block's 32 code bytes.
    let codes = unsafe { vld2q_u8(raw.as_ptr()) };
    let (a, b) = (codes.0, codes.1);
    let hi = veorq_u8(vsriq_n_u8::<4>(b, a), vdupq_n_u8(0x88));
    let lo = vsliq_n_u8::<4>(a, b);
    unsafe {
        vst1q_u8(upper.as_mut_ptr(), hi);
        vst1q_u8(lower.as_mut_ptr(), lo);
    }
    let low_nibble = vdupq_n_u8(0x0f);
    let residual = |code| {
        vreinterpretq_s8_u8(vsubq_u8(
            vshlq_n_u8::<1>(vandq_u8(code, low_nibble)),
            low_nibble,
        ))
    };
    let (ra, rb) = (residual(a), residual(b));
    let (qa, qb) = (vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
    let mut err = vdupq_n_s32(0);
    let mut orig = vdupq_n_s32(0);
    // Each sum is a nonnegative integer bounded by 7,200 or 524,288.
    unsafe {
        asm!(
            "sdot {err:v}.4s, {ra:v}.16b, {ra:v}.16b",
            "sdot {orig:v}.4s, {qa:v}.16b, {qa:v}.16b",
            "sdot {err:v}.4s, {rb:v}.16b, {rb:v}.16b",
            "sdot {orig:v}.4s, {qb:v}.16b, {qb:v}.16b",
            err = inout(vreg) err,
            orig = inout(vreg) orig,
            ra = in(vreg) ra, rb = in(vreg) rb,
            qa = in(vreg) qa, qb = in(vreg) qb,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (vaddvq_s32(err), vaddvq_s32(orig))
}
