use lwie::{embedding::embedding_row, metal::Slice};

#[test]
fn selects_one_packed_row_without_moving_the_tensor() {
    let weights = Slice {
        buffer: 3,
        byte_offset: 256,
    };
    assert_eq!(embedding_row(weights, 0).unwrap(), weights);
    let last = embedding_row(weights, 248_319).unwrap();
    assert_eq!(
        last,
        Slice {
            buffer: 3,
            byte_offset: 256 + 248_319 * 4352
        }
    );
    assert!(embedding_row(weights, 248_320).is_err());
    assert!(embedding_row(
        Slice {
            byte_offset: usize::MAX - 10,
            ..weights
        },
        0
    )
    .is_err());
}
