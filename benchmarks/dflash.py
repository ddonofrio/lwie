"""Run Splash's DFlash2 draft of Qwen4-35B-A3B on recorded text.

The draft reads rows of the target that `fidelity.py capture --captures` wrote.
For every start it guesses the next seven tokens, each after the text's own
tokens, and writes them as draft-top20.tsv for drafts.py. See qwen4-drafts.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROWS = 8  # The known token and seven guesses
STARTS = 256  # Blocks computed together
HEAD_ROWS = 8192
SPECIAL = 248_000
# Splash guesses from the first of these that holds the last 64 tokens: the IDs
# below the limit and the special ones.
VOCABULARIES = (95_744, 148_288, None)
RECENT = 64


# Weights

def widen(bits):
    return (bits.astype('<u4') << 16).view('<f4')


def round_bf16(values):
    """To the nearest BF16, ties to even, as FP32."""
    bits = np.asarray(values, dtype='<f4').view('<u4')
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16 << 16).astype('<u4').view('<f4')


def round_weight(weight):
    """A matrix as Splash loads it: 4 bits in groups of 64 columns, like MLX.

    Splash 4250b866, runtime/model/GgufPreparation.cpp, quantizeGroup.
    """
    groups = weight.reshape(-1, 64)
    low, high = groups.min(axis=1), np.maximum(groups.max(axis=1), 0)
    below = np.abs(low) > np.abs(high)
    step = np.maximum((high - low) / np.float32(15), np.float32(1e-7))
    step = np.where(below, step, -step)
    edge = np.where(below, low, high)
    codes = away(edge / step)
    exact = codes != 0
    step = np.divide(edge, codes, out=step, where=exact)
    offset = np.where(exact, edge, np.float32(0))
    codes = np.clip(away((groups - offset[:, None]) / step[:, None]), 0, 15)
    return (codes * round_bf16(step)[:, None] + round_bf16(offset)[:, None]).reshape(weight.shape)


def away(values):
    """Round to the nearest integer, halves away from zero."""
    whole = np.trunc(values)
    return whole + np.sign(values) * (np.abs(values - whole) >= 0.5)


class Draft:
    """The configuration and the BF16 tensors of a DFlash2 folder."""

    def __init__(self, folder, rounded=True):
        self.config = config = json.loads((folder / 'config.json').read_text())
        self.flash = flash = config['dflash_config']
        self.rounded = rounded
        # What this file computes. Another value needs other formulas.
        for key, found, known in (
                ('final_logit_softcapping', flash.get('final_logit_softcapping'), None),
                ('projector_type', flash.get('projector_type'), None),
                ('attention_value_scale', flash.get('attention_value_scale'), None),
                ('output_multiplier', flash.get('output_multiplier', 1.0), 1.0),
                ('target_hidden_reduction', flash.get('target_hidden_reduction', 'next_layer_mix'), 'next_layer_mix'),
                ('attention_bias', config.get('attention_bias', False), False),
                ('layer_types', set(config['layer_types']), {'sliding_attention'})):
            if found != known:
                raise ValueError(f'{folder}: {key} is {found} and this tool computes {known}')
        if (folder / 'mask_embedding.safetensors').exists():
            raise ValueError(f'{folder}: this tool reads the mask row from the target, not from the draft')
        self.stored = {}
        for path in sorted(folder.glob('*.safetensors')):
            with path.open('rb') as file:
                size = int.from_bytes(file.read(8), 'little')
                header = json.loads(file.read(size))
            data = np.memmap(path, np.uint8, 'r', offset=8 + size)
            for name, entry in header.items():
                if name == '__metadata__':
                    continue
                if entry['dtype'] != 'BF16':
                    raise ValueError(f"{path}: {name} is {entry['dtype']}, expected BF16")
                start, end = entry['data_offsets']
                self.stored[name] = data[start:end].view('<u2').reshape(entry['shape'])

    def tensor(self, name, rows=slice(None)):
        return widen(self.stored[name][rows])

    def matrix(self, name):
        weight = self.tensor(name + '.weight')
        return round_weight(weight) if self.rounded else weight


# Layers

def rms_norm(x, weight, epsilon):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(epsilon)) * weight


def rotate(x, positions, theta):
    """Rotary positions over [.., position, head, value], the two halves of a head as pairs."""
    half = x.shape[-1] // 2
    powers = theta ** (np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float64)
    angles = np.asarray(positions, dtype=np.float32)[..., None, None] * (np.float32(1) / powers.astype(np.float32))
    cos, sin = (wave(angles.astype(np.float64)).astype(np.float32) for wave in (np.cos, np.sin))
    first, second = x[..., :half], x[..., half:]
    return np.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def convolve(x, change, base, group):
    """Two taps over the rows of a block: each row and the one before it."""
    kernel = base + np.repeat(change, group, axis=-1)
    out = kernel[:, :, 0] * x
    out[:, 1:] += kernel[:, 1:, 1] * x[:, :-1]
    return out


class Attention:
    """One layer's attention from block rows to the target's rows and to the block."""

    def __init__(self, draft, prefix, context):
        config = draft.config
        self.heads, self.groups, self.width = (
            config['num_attention_heads'], config['num_key_value_heads'], config['head_dim'])
        self.theta, self.epsilon = config['rope_parameters']['rope_theta'], config['rms_norm_eps']
        self.window, self.causal = config['sliding_window'], config['is_causal']
        self.q, self.k, self.v, self.o = (draft.matrix(f'{prefix}{name}_proj') for name in 'qkvo')
        self.q_norm, self.k_norm = (draft.tensor(f'{prefix}{name}_norm.weight') for name in 'qk')
        self.keys, self.values = self.project(context[None], np.arange(len(context))[None])

    def project(self, x, positions):
        """Keys and values as [block, head, row, value]."""
        shape = *x.shape[:2], self.groups, self.width
        keys = rotate(rms_norm((x @ self.k.T).reshape(shape), self.k_norm, self.epsilon), positions, self.theta)
        return keys.swapaxes(1, 2), (x @ self.v.T).reshape(shape).swapaxes(1, 2)

    def __call__(self, x, positions):
        shape = *x.shape[:2], self.heads, self.width
        queries = rotate(rms_norm((x @ self.q.T).reshape(shape), self.q_norm, self.epsilon), positions, self.theta)
        keys, values = self.project(x, positions)
        rows = x.shape[1]
        out = np.empty_like(queries)
        for block, first in enumerate(positions[:, 0]):
            # A row reads the window that ends at its own position.
            oldest = max(0, first + 1 - self.window)
            seen = np.arange(oldest, first + rows)
            row = positions[block][:, None]
            hidden = seen <= row - self.window
            if self.causal:
                hidden |= seen > row
            every_key = np.concatenate([self.keys[0, :, oldest:first], keys[block]], axis=1)
            every_value = np.concatenate([self.values[0, :, oldest:first], values[block]], axis=1)
            query = queries[block].reshape(rows, self.groups, -1, self.width).transpose(1, 2, 0, 3)
            scores = query @ every_key[:, None].swapaxes(-1, -2) * np.float32(self.width ** -0.5)
            scores[..., hidden] = -np.inf
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            out[block] = (weights @ every_value[:, None]).transpose(2, 0, 1, 3).reshape(out[block].shape)
        return out.reshape(*x.shape[:2], -1) @ self.o.T


def silu(x):
    return x / (1 + np.exp(-x))


def guess_rows(draft, embed, tokens, captures, starts):
    """The final rows of the seven guesses after each start, [start, level, value].

    A start is the number of known tokens. The last of them is the pass's first
    row, so the target has given rows for the tokens before it only.
    """
    config, flash = draft.config, draft.flash
    epsilon, group, hidden = config['rms_norm_eps'], flash['conv_group_size'], config['hidden_size']
    starts = np.asarray(starts)
    context = captures[:starts.max() - 1] @ draft.matrix('fc').T
    context = rms_norm(context, draft.tensor('hidden_norm.weight'), epsilon)
    ids = np.full((len(starts), ROWS), flash['mask_token_id'])
    ids[:, 0] = np.asarray(tokens)[starts - 1]
    unique, places = np.unique(ids, return_inverse=True)
    stream = embed(unique)[places.reshape(ids.shape)]
    positions = starts[:, None] - 1 + np.arange(ROWS)
    for layer in range(config['num_hidden_layers']):
        prefix = f'layers.{layer}.'
        attention = Attention(draft, prefix + 'self_attn.', context)
        gate, up, down = (draft.matrix(f'{prefix}mlp.{name}_proj') for name in ('gate', 'up', 'down'))
        for norm, name, sublayer in (
                ('input_layernorm', 'attention_conv', lambda x, at: attention(x, at)),
                ('post_attention_layernorm', 'mlp_conv', lambda x, at: (silu(x @ gate.T) * (x @ up.T)) @ down.T)):
            weight = draft.tensor(f'{prefix}{norm}.weight')
            change = draft.matrix(f'{prefix}{name}.kernel_projection')
            base = draft.tensor(f'{prefix}{name}.base_kernel')
            for first in range(0, len(starts), STARTS):
                part = slice(first, first + STARTS)
                x = rms_norm(stream[part], weight, epsilon)
                kernels = (x @ change.T).reshape(*x.shape[:2], 2, 2, hidden // group)
                x = sublayer(convolve(x, kernels[:, :, 0], base[0], group), positions[part])
                stream[part] += convolve(x, kernels[:, :, 1], base[1], group)
    return rms_norm(stream, draft.tensor('norm.weight'), epsilon)[:, 1:]


# Guesses

def vocabulary_limit(tokens, start):
    """The first vocabulary that holds the tokens Splash looks at, as its limit."""
    recent = tokens[max(0, start - RECENT):start]
    return next(limit for limit in VOCABULARIES
                if limit is None or all(token < limit or token >= SPECIAL for token in recent))


def best_tokens(rows, head, size, count, limits):
    """The best `count` tokens of each row by the head's score, best first."""
    ids = np.empty((len(rows), 0), np.int64)
    scores = np.empty((len(rows), 0), np.float32)
    limits = np.array([size if limit is None else limit for limit in limits])
    for first in range(0, size, HEAD_ROWS):
        tokens = np.arange(first, min(first + HEAD_ROWS, size))
        found = rows @ head(tokens).T
        found[(tokens >= limits[:, None]) & (tokens < SPECIAL)] = -np.inf
        ids = np.hstack([ids, np.broadcast_to(tokens, found.shape)])
        scores = np.hstack([scores, found])
        # The lower ID goes first among equals, and IDs are in order here.
        order = np.argsort(-scores, axis=1, kind='stable')[:, :count]
        ids, scores = (np.take_along_axis(values, order, 1) for values in (ids, scores))
    return ids, scores


def follow(draft, rows, ids, scores, tokens, starts):
    """Add the selector's score of each candidate after the text's token before it."""
    before = np.asarray(tokens)[np.asarray(starts)[:, None] - 1 + np.arange(ROWS - 1)]
    prefix = 'candidate_selector.'
    left = draft.tensor(prefix + 'predecessor_codebook', before) * (
        rows @ draft.matrix(prefix + 'hidden_projection').T)
    right = draft.tensor(prefix + 'successor_codebook', ids)
    scores = scores + np.einsum('slr,slcr->slc', left, right)
    order = np.argsort(-scores, axis=-1, kind='stable')
    return np.take_along_axis(ids, order, -1), np.take_along_axis(scores, order, -1)


def chain(draft, rows, ids, scores, tokens, starts):
    """The guesses of each start when each level follows the best guess before it."""
    prefix = 'candidate_selector.'
    keys = rows @ draft.matrix(prefix + 'hidden_projection').T
    before, places, found = np.asarray(tokens)[np.asarray(starts) - 1], np.arange(len(starts)), []
    for level in range(rows.shape[1]):
        left = draft.tensor(prefix + 'predecessor_codebook', before) * keys[:, level]
        right = draft.tensor(prefix + 'successor_codebook', ids[:, level])
        best = np.argmax(scores[:, level] + np.einsum('sr,scr->sc', left, right), axis=1)
        before = ids[places, level, best]
        found.append(before)
    return np.stack(found, axis=1)


def candidates(draft, embed, head, size, tokens, captures, starts):
    """The rows of each start's guesses, and the head's best tokens for them with their scores."""
    rows = guess_rows(draft, embed, tokens, captures, starts)
    limits = [vocabulary_limit(tokens, start) for start in starts for _ in range(ROWS - 1)]
    ids, scores = best_tokens(rows.reshape(-1, rows.shape[-1]), head, size, draft.flash['selector_top_k'], limits)
    shape = *rows.shape[:2], -1
    return rows, ids.reshape(shape), scores.reshape(shape)


def run(draft, embed, head, size, tokens, captures, starts):
    """Candidate IDs and scores of each start and level, best first."""
    return follow(draft, *candidates(draft, embed, head, size, tokens, captures, starts), tokens, starts)


def open_target(path):
    """Functions that read rows of the target's embedding and head from its GGUF file."""
    from gguf import GGUFReader
    from gguf.quants import dequantize
    tensors = {tensor.name: tensor for tensor in GGUFReader(path).tensors}

    def reader(name):
        tensor = tensors[name]
        return lambda rows: dequantize(tensor.data[rows], tensor.tensor_type)

    return reader('token_embd.weight'), reader('output.weight'), len(tensors['output.weight'].data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='first GGUF file of the target')
    parser.add_argument('draft', type=Path, help='folder with the DFlash2 config.json and safetensors')
    parser.add_argument('texts', type=Path, help='folder that fidelity.py texts wrote')
    parser.add_argument('captures', type=Path, help='folder that fidelity.py capture --captures wrote')
    parser.add_argument('out', type=Path)
    parser.add_argument('--stored', action='store_true', help='use the BF16 weights without the 4-bit rounding')
    args = parser.parse_args(argv)
    draft = Draft(args.draft, rounded=not args.stored)
    embed, head, size = open_target(args.model)
    width = draft.config['hidden_size'] * len(draft.flash['target_layer_ids'])
    texts = json.loads((args.texts / 'texts.json').read_text())
    args.out.mkdir(parents=True)
    with (args.out / 'sequences.txt').open('w') as names, (args.out / 'draft-top20.tsv').open('w') as lines:
        for index, text in enumerate(texts):
            tokens = np.fromfile(args.texts / f"{text['name']}.u32", dtype='<u4').astype(np.int64).tolist()
            captures = np.fromfile(args.captures / text['name'] / 'captures.f32', dtype='<f4').reshape(-1, width)
            # Every guess has a token of the text to be compared with.
            last = min(len(captures) + 1, len(tokens) - ROWS + 1)
            starts = range(text['prompt'] + 1, last + 1)
            ids, scores = run(draft, embed, head, size, tokens, captures, starts)
            names.write(' '.join(map(str, tokens)) + '\n')
            for start, *rows in zip(starts, ids, scores):
                for level, (best, values) in enumerate(zip(*rows), 1):
                    pairs = '\t'.join(f'{token}:{value:.9g}' for token, value in zip(best.tolist(), values.tolist()))
                    lines.write(f'{index}\t{start}\t{level}\t{pairs}\n')
            print(f"{text['name']}: {len(starts)} starts", flush=True)


if __name__ == '__main__':
    main()
