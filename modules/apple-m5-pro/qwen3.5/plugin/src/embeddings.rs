//! The inputs of an embedding request, read before any device work.
use lwie_module_api::{Fault, Result};
use serde_json::Value;

/// The vector size: one value per hidden unit of the text trunk.
pub const DIMENSIONS: usize = 4096;
/// The final position's state stands for the whole input.
pub const POOLING: &str = "last";

#[derive(Debug, PartialEq)]
pub enum Input<'a> {
    Text(&'a str),
    Ids(&'a [u32]),
}

/// Texts from `input`, or slices of `ids` with the sizes in `lengths`.
pub fn inputs<'a>(req: &'a Value, ids: &'a [u32]) -> Result<Vec<Input<'a>>> {
    if !req["pooling"].is_null() && req["pooling"] != POOLING {
        return Err(Fault::invalid(format!("This module pools with {POOLING}")));
    }
    let inputs: Vec<_> = if let Some(texts) = req["input"].as_array() {
        texts
            .iter()
            .map(|t| t.as_str().map(Input::Text))
            .collect::<Option<_>>()
            .ok_or_else(|| Fault::invalid("Supply input as texts"))?
    } else {
        let mismatch = || Fault::invalid("Token lengths do not match the IDs");
        let lengths = req["lengths"].as_array();
        let mut rest = ids;
        let mut inputs = Vec::new();
        for n in lengths.ok_or_else(|| Fault::invalid("Supply input or lengths"))? {
            let n = n.as_u64().and_then(|n| n.try_into().ok());
            let (head, tail) = n
                .and_then(|n| rest.split_at_checked(n))
                .ok_or_else(mismatch)?;
            inputs.push(Input::Ids(head));
            rest = tail;
        }
        if !rest.is_empty() {
            return Err(mismatch());
        }
        inputs
    };
    if inputs.is_empty() {
        return Err(Fault::invalid("Supply nonempty input"));
    }
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inputs_keep_their_order_and_boundaries() {
        let texts = json!({"input":["a","b c"],"pooling":"last"});
        assert_eq!(
            inputs(&texts, &[]).unwrap(),
            [Input::Text("a"), Input::Text("b c")]
        );
        let lengths = json!({"lengths":[2,1]});
        assert_eq!(
            inputs(&lengths, &[5, 6, 7]).unwrap(),
            [Input::Ids(&[5, 6]), Input::Ids(&[7])]
        );
    }

    #[test]
    fn unsupported_requests_fail_before_device_work() {
        for (req, ids) in [
            (json!({"lengths":[2]}), &[1u32, 2, 3][..]),
            (json!({"lengths":[4]}), &[1, 2, 3]),
            (json!({"lengths":[-1]}), &[1]),
            (json!({"lengths":[]}), &[]),
            (json!({"input":[]}), &[]),
            (json!({"input":[3]}), &[]),
            (json!({}), &[1]),
            (json!({"input":["a"],"pooling":"mean"}), &[]),
        ] {
            assert!(inputs(&req, ids).is_err(), "{req}");
        }
    }
}
