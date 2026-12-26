"""Write guesses.tsv: what benchmarks/dflash.py guesses with the weights of draft_run.rs.

    pip install gguf==0.19.0
    python generate.py

The random numbers, the shapes and their order repeat ../../draft_run.rs and
mod.rs. Change them together.
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[6] / 'benchmarks'))
import dflash  # noqa: E402

WIDTH, VOCABULARY, TARGETS, INNER = 2048, 248_320, 5, 6144
ROWS, TOKEN = 2090, 77


def bits(part, count):
    """Splitmix64 over a counter."""
    value = (np.uint64(part << 40) + np.arange(1, count + 1, dtype=np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


def values(part, count):
    return (bits(part, count) >> np.uint64(40)).astype('f4') / np.float32(1 << 23) - np.float32(1)


def shapes():
    side = 'candidate_selector.'
    yield from {'fc.weight': (WIDTH, TARGETS * WIDTH), 'hidden_norm.weight': (WIDTH,), 'norm.weight': (WIDTH,),
                side + 'hidden_projection.weight': (256, WIDTH), side + 'predecessor_codebook': (VOCABULARY, 256),
                side + 'successor_codebook': (VOCABULARY, 256)}.items()
    for name, shape in {
            'input_layernorm.weight': (WIDTH,), 'post_attention_layernorm.weight': (WIDTH,),
            'self_attn.q_proj.weight': (WIDTH, WIDTH), 'self_attn.k_proj.weight': (256, WIDTH),
            'self_attn.v_proj.weight': (256, WIDTH), 'self_attn.o_proj.weight': (WIDTH, WIDTH),
            'self_attn.q_norm.weight': (128,), 'self_attn.k_norm.weight': (128,),
            'attention_conv.kernel_projection.weight': (512, WIDTH), 'attention_conv.base_kernel': (2, 2, WIDTH),
            'mlp_conv.kernel_projection.weight': (512, WIDTH), 'mlp_conv.base_kernel': (2, 2, WIDTH),
            'mlp.gate_proj.weight': (INNER, WIDTH), 'mlp.up_proj.weight': (INNER, WIDTH),
            'mlp.down_proj.weight': (WIDTH, INNER)}.items():
        yield 'layers.0.' + name, shape


def write_draft(folder):
    config = {'hidden_size': WIDTH, 'num_hidden_layers': 1, 'num_attention_heads': 16, 'num_key_value_heads': 2,
              'head_dim': 128, 'rms_norm_eps': 1e-6, 'sliding_window': 2048, 'is_causal': True,
              'layer_types': ['sliding_attention'], 'rope_parameters': {'rope_theta': 10_000_000},
              'dflash_config': {'target_layer_ids': [19, 23, 27, 31, 35], 'mask_token_id': 248_070,
                                'conv_group_size': 16, 'selector_top_k': 16}}
    (folder / 'config.json').write_text(json.dumps(config))
    header, body, end = {}, [], 0
    for part, (name, shape) in enumerate(shapes(), 1):
        if 'codebook' in name:
            middle, scale = 0, 0.7
        elif len(shape) == 2:
            middle, scale = 0, np.sqrt(np.float32(3) / np.float32(shape[1]))
        else:
            middle, scale = (1, 0.3) if len(shape) == 1 else (0.5, 0.3)
        weights = np.float32(middle) + np.float32(scale) * values(part, int(np.prod(shape)))
        body.append((dflash.round_bf16(weights).view('<u4') >> 16).astype('<u2').tobytes())
        header[name] = {'dtype': 'BF16', 'shape': shape, 'data_offsets': [end, end + len(body[-1])]}
        end += len(body[-1])
    text = json.dumps(header).encode()
    (folder / 'model.safetensors').write_bytes(b''.join([len(text).to_bytes(8, 'little'), text, *body]))


def matrix(part, block, places, scale, kind):
    """A function that reads rows of a matrix of random blocks."""
    stored = (bits(part, VOCABULARY * WIDTH // 256 * block) >> np.uint64(32)).astype(np.uint8).reshape(-1, block)
    for place in places:
        stored[:, place:place + 2] = np.frombuffer(np.uint16(scale).tobytes(), np.uint8)
    stored = stored.reshape(VOCABULARY, -1)
    return lambda rows: dequantize(stored[rows], kind)


def main():
    embed = matrix(101, 176, (0, 2), 0x1019, GGMLQuantizationType.Q5_K)
    head = matrix(102, 210, (208,), 0x068E, GGMLQuantizationType.Q6_K)
    captures = values(103, ROWS * TARGETS * WIDTH).reshape(ROWS, -1)
    with tempfile.TemporaryDirectory() as folder:
        write_draft(Path(folder))
        draft = dflash.Draft(Path(folder))
        tokens, starts = [0] * ROWS + [TOKEN], [ROWS + 1]
        rows = dflash.guess_rows(draft, embed, tokens, captures, starts)
        ids, scores = dflash.best_tokens(rows[0], head, VOCABULARY, 16, [dflash.VOCABULARIES[0]] * 7)
        # Each guess follows the first candidate of the level before.
        after_ids, after = dflash.follow(draft, rows, ids[None], scores[None], tokens + ids[:, 0].tolist(), starts)
    with (HERE / 'guesses.tsv').open('w') as file:
        for level in range(7):
            found = dict(zip(after_ids[0, level].tolist(), after[0, level].tolist()))
            file.write('\t'.join(f'{token}:{score:.6f}:{found[token]:.6f}'
                                 for token, score in zip(ids[level].tolist(), scores[level].tolist())) + '\n')


if __name__ == '__main__':
    main()
