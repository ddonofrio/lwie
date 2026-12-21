#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_equal_prompts_fit_exact_batches() {
        for (size, width, cap) in [(50000, 2, 51200), (10000, 8, 12288)] {
            let ids: Vec<_> = (0..width).flat_map(|lane| vec![lane as u32; size]).collect();
            let parts = split(&ids, width, cap, 1024).unwrap();
            assert_eq!(parts.len(), width);
            for (lane, part) in parts.iter().enumerate() {
                assert_eq!(part.len(), size);
                assert!(part.iter().all(|&id| id == lane as u32));
            }
            assert!(split(&ids[1..], width, cap, 1024).is_err());
            assert!(split(&ids, width, cap, 1023).is_err());
            assert!(split(&ids, width, 131072, 1024).is_err());
            assert!(split(&ids, 0, cap, 1024).is_err());
            assert!(split(&vec![4; ids.len()], width, cap, 1024).is_err());
        }
    }

    #[test]
    fn tagged_token_roundtrip() {
        for lane in 0..8 {
            let id = 248222;
            let tag = tagged(lane, id).unwrap();
            assert_eq!(lane, (tag >> 24) as usize);
            assert_eq!(id, tag & 0x00ff_ffff);
        }
        assert!(tagged(8, 0).is_err());
        assert!(tagged(0, 1 << 24).is_err());
    }
}
