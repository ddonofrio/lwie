use lwie::gguf::{
    Directory, Tensor,
    TensorType::{F32, Q8_0},
};

pub fn directory() -> Directory {
    let mut tensors = Vec::new();
    let mut offset = 0_u64;
    let mut add = |name, dimensions: &[u64], kind| {
        let values = dimensions.iter().copied().product::<u64>();
        let bytes = if kind == F32 {
            values * 4
        } else {
            (values / 32) * 34
        };
        tensors.push(Tensor {
            name,
            dimensions: dimensions.to_vec(),
            kind,
            offset,
            bytes,
        });
        offset += bytes;
    };
    add("token_embd.weight".into(), &[4096, 248320], Q8_0);
    add("output.weight".into(), &[4096, 248320], Q8_0);
    add("output_norm.weight".into(), &[4096], F32);
    for i in 0..32 {
        let mut layer = |name, dims: &[u64], kind| add(format!("blk.{i}.{name}"), dims, kind);
        layer("attn_norm.weight", &[4096], F32);
        layer("post_attention_norm.weight", &[4096], F32);
        layer("ffn_up.weight", &[4096, 12288], Q8_0);
        layer("ffn_gate.weight", &[4096, 12288], Q8_0);
        layer("ffn_down.weight", &[12288, 4096], Q8_0);
        if i % 4 == 3 {
            layer("attn_q.weight", &[4096, 8192], Q8_0);
            layer("attn_k.weight", &[4096, 1024], Q8_0);
            layer("attn_v.weight", &[4096, 1024], Q8_0);
            layer("attn_output.weight", &[4096, 4096], Q8_0);
            layer("attn_q_norm.weight", &[256], F32);
            layer("attn_k_norm.weight", &[256], F32);
        } else {
            layer("attn_qkv.weight", &[4096, 8192], Q8_0);
            layer("attn_gate.weight", &[4096, 4096], Q8_0);
            layer("ssm_conv1d.weight", &[4, 8192], F32);
            layer("ssm_dt.bias", &[32], F32);
            layer("ssm_a", &[32], F32);
            layer("ssm_alpha.weight", &[4096, 32], Q8_0);
            layer("ssm_beta.weight", &[4096, 32], Q8_0);
            layer("ssm_norm.weight", &[128], F32);
            layer("ssm_out.weight", &[4096, 4096], Q8_0);
        }
    }
    Directory {
        data_offset: 0,
        tensors,
    }
}
