"""Rebuild the DFlash2 fixture with Splash's own reference and MLX.

    python generate.py SPLASH_SOURCE

SPLASH_SOURCE is incoai/splash at 4250b8664936b2cfb21d556bea517c9dfe1961a8. The
expected values come from its dev/tools/muse_glimmer_reference.py, which runs
drafts whose block rows all see each other, and from mlx.core.quantize (0.31).
"""
import json
from pathlib import Path
import sys
import types

import mlx.core as mx
import numpy as np

HERE = Path(__file__).parent
HIDDEN, HEADS, GROUPS, WIDTH, MIDDLE = 64, 4, 2, 16, 64
VOCABULARY, RANK, LAYERS, TARGETS, MASK = 40, 64, 2, 2, 39
STARTS = (2, 9, 20)


def main(source):
    sys.path.insert(0, str(source))
    from dev.tools import muse_glimmer_reference as reference
    random = np.random.default_rng(50)
    config = {
        'hidden_size': HIDDEN, 'num_hidden_layers': LAYERS, 'intermediate_size': MIDDLE,
        'num_attention_heads': HEADS, 'num_key_value_heads': GROUPS, 'head_dim': WIDTH,
        'rms_norm_eps': 1e-6, 'sliding_window': 2048, 'is_causal': False,
        'layer_types': ['sliding_attention'] * LAYERS, 'rope_parameters': {'rope_theta': 10000000},
        'dflash_config': {'target_layer_ids': [1, 3], 'mask_token_id': MASK, 'conv_kernel_size': 2,
                          'conv_group_size': 16, 'selector_rank': RANK, 'selector_top_k': 16}}
    (HERE / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    shapes = {'fc.weight': (HIDDEN, HIDDEN * TARGETS), 'hidden_norm.weight': (HIDDEN,), 'norm.weight': (HIDDEN,),
              'candidate_selector.hidden_projection.weight': (RANK, HIDDEN),
              'candidate_selector.predecessor_codebook': (VOCABULARY, RANK),
              'candidate_selector.successor_codebook': (VOCABULARY, RANK)}
    for layer in range(LAYERS):
        prefix = f'layers.{layer}.'
        shapes |= {f'{prefix}{name}': shape for name, shape in {
            'input_layernorm.weight': (HIDDEN,), 'post_attention_layernorm.weight': (HIDDEN,),
            'self_attn.q_proj.weight': (HEADS * WIDTH, HIDDEN), 'self_attn.k_proj.weight': (GROUPS * WIDTH, HIDDEN),
            'self_attn.v_proj.weight': (GROUPS * WIDTH, HIDDEN), 'self_attn.o_proj.weight': (HIDDEN, HEADS * WIDTH),
            'self_attn.q_norm.weight': (WIDTH,), 'self_attn.k_norm.weight': (WIDTH,),
            'attention_conv.kernel_projection.weight': (4 * HIDDEN // 16, HIDDEN),
            'mlp_conv.kernel_projection.weight': (4 * HIDDEN // 16, HIDDEN),
            'attention_conv.base_kernel': (2, 2, HIDDEN), 'mlp_conv.base_kernel': (2, 2, HIDDEN),
            'mlp.gate_proj.weight': (MIDDLE, HIDDEN), 'mlp.up_proj.weight': (MIDDLE, HIDDEN),
            'mlp.down_proj.weight': (HIDDEN, MIDDLE)}.items()}
    header, data = {}, b''
    for name, shape in shapes.items():
        values = random.normal(size=shape) * (.3 if len(shape) == 2 else .2) + (len(shape) == 1)
        stored = (reference.round_bfloat16(values.astype(np.float32)).view('<u4') >> 16).astype('<u2').tobytes()
        header[name] = {'dtype': 'BF16', 'shape': shape, 'data_offsets': [len(data), len(data) + len(stored)]}
        data += stored
    text = json.dumps(header).encode()
    # The repository ignores *.safetensors, so the test renames this file.
    (HERE / 'draft.bin').write_bytes(len(text).to_bytes(8, 'little') + text + data)

    tokens = random.integers(0, VOCABULARY - 1, 30)
    captures = random.normal(size=(19, HIDDEN * TARGETS)).astype(np.float32)
    table, head = (random.normal(size=(VOCABULARY, HIDDEN)).astype(np.float32) for _ in range(2))
    model = types.SimpleNamespace(
        tensor=lambda name, rows=slice(None): {'token_embd.weight': table, 'output.weight': head}[name][rows],
        layout=types.SimpleNamespace(vocabulary=VOCABULARY))
    folder = HERE / 'build'
    folder.mkdir()
    (folder / 'config.json').write_text(json.dumps(config))
    (folder / 'draft.safetensors').write_bytes((HERE / 'draft.bin').read_bytes())
    draft = reference.DraftCheckpoint(folder)
    anchors = [start - 1 for start in STARTS]
    rows = reference.draft_proposal_rows(model, draft, tokens, captures, anchors, 8)
    blocks = reference.draft_lattices(model, draft, rows, tokens, anchors)
    weight = np.concatenate([
        random.normal(size=(4, 64)), np.abs(random.normal(size=(1, 64))), -np.abs(random.normal(size=(1, 64))),
        np.zeros((1, 64)), random.normal(size=(1, 64)) * 1e-9]).astype(np.float32)
    weight = reference.round_bfloat16(weight)
    codes, scales, biases = mx.quantize(mx.array(weight).astype(mx.bfloat16), 64, 4)
    # FP32 factors, or MLX would round each product to BF16 again.
    rounded = mx.dequantize(codes, scales.astype(mx.float32), biases.astype(mx.float32), 64, 4)
    np.savez_compressed(
        HERE / 'expected.npz', tokens=tokens, captures=captures, table=table, head=head, starts=STARTS, rows=rows,
        candidates=np.array([block['candidates'] for block in blocks]).reshape(len(STARTS), 7, 16),
        unary=np.array([block['unary'] for block in blocks]).reshape(len(STARTS), 7, 16),
        edges=np.array([block['edges'] for block in blocks]).reshape(len(STARTS), 7, 16, 16),
        weight=weight, rounded=np.array(rounded))
    for path in folder.iterdir():
        path.unlink()
    folder.rmdir()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
