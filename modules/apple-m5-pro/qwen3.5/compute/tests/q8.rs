use lwie::q8::{Q8Row, Q8_BYTES, Q8_VALUES};

fn block(scale: u16, values: &[i8]) -> [u8; Q8_BYTES] {
    let mut result = [0; Q8_BYTES];
    result[..2].copy_from_slice(&scale.to_le_bytes());
    for (out, &value) in result[2..].iter_mut().zip(values) {
        *out = value as u8;
    }
    result
}

#[test]
fn signed_codes_and_distinct_scales_apply_along_the_contiguous_input_axis() {
    let mut packed = block(0x3800, &[-128, 127, 2]).to_vec(); // 0.5
    packed.extend(block(0x4000, &[-3, 5])); // 2.0
    let row = Q8Row::new(&packed, 64).unwrap();
    let mut decoded = [42.; 64];
    row.decode_into(&mut decoded).unwrap();
    assert_eq!(&decoded[..4], &[-64., 63.5, 1., 0.]);
    assert_eq!(&decoded[32..35], &[-6., 10., 0.]);

    let mut input = [0.; 64];
    input[..3].copy_from_slice(&[0.5, 2., -4.]);
    input[32..34].copy_from_slice(&[3., -2.]);
    assert_eq!(row.dot(&input).unwrap(), 53.);
}

#[test]
fn handles_binary16_subnormal_negative_and_zero_scales() {
    for (scale, expected) in [(0x0001, 2f32.powi(-23)), (0xbc00, -2.), (0, 0.)] {
        let packed = block(scale, &[2]);
        let mut output = [0.; Q8_VALUES];
        Q8Row::new(&packed, Q8_VALUES)
            .unwrap()
            .decode_into(&mut output)
            .unwrap();
        assert_eq!(output[0], expected);
        assert!(output[1..].iter().all(|&x| x == 0.));
    }
}

#[test]
fn rejects_empty_partial_and_mismatched_rows_or_scales() {
    let packed = block(0x3c00, &[1]);
    for width in [0, 31, 33, 64, usize::MAX] {
        assert!(Q8Row::new(&packed, width).is_err());
    }
    assert!(Q8Row::new(&packed[..Q8_BYTES - 1], Q8_VALUES).is_err());
    for scale in [0x7c00, 0x7e00] {
        assert!(Q8Row::new(&block(scale, &[1]), Q8_VALUES).is_err());
    }
    let row = Q8Row::new(&packed, Q8_VALUES).unwrap();
    let mut output = [12.; Q8_VALUES - 1];
    assert!(row.decode_into(&mut output).is_err());
    assert_eq!(output, [12.; Q8_VALUES - 1]);
    assert!(row.dot(&output).is_err());
}
