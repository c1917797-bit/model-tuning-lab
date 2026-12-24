"""CPU-only Qwen2.5 0.5B Instruct GGUF. Constrained, single-token choice."""
import hashlib
import re
from .procedural_graph import require

MODEL = '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'


class QwenCPU:
    def __init__(self, path):
        import gguf
        with path.open('rb') as stream:
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == MODEL, 'unexpected weights')
        self.reader = gguf.GGUFReader(str(path))
        self.weights = {t.name: t for t in self.reader.tensors}
        self.vocab = {s: i for i, s in enumerate(self.reader.fields['tokenizer.ggml.tokens'].contents())}
        self.merges = {tuple(s.split(' ')): i for i, s in
                       enumerate(self.reader.fields['tokenizer.ggml.merges'].contents())}

    def encode(self, text):
        require(text.isascii() and '<|' not in text, 'only internal ASCII prompts')
        ids = []
        for word in re.findall(r"[a-zA-Z]+| [a-zA-Z]+|[0-9]| ?[^a-zA-Z0-9\s]+|\n| ", text):
            parts = list(word.replace(' ', 'Ġ').replace('\n', 'Ċ'))
            while len(parts) > 1:
                rank, i = min((self.merges.get(pair, 10**9), i)
                              for i, pair in enumerate(zip(parts, parts[1:])))
                if rank == 10**9:
                    break
                parts[i:i+2] = [parts[i] + parts[i+1]]
            ids.extend(self.vocab[p] for p in parts)
        return ids

    def choose(self, prompt, labels):
        import numpy as np
        from gguf.quants import dequantize

        def weight(name, rows=None):
            t = self.weights[name]
            return dequantize(t.data if rows is None else t.data[rows], t.tensor_type)

        def norm(x, name):
            return x * (1 / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-6)) * weight(name)

        start, end = self.vocab['<|im_start|>'], self.vocab['<|im_end|>']
        ids = []
        for role, message in [('system', 'Choose the best answer. Reply with one letter only.'),
                              ('user', prompt)]:
            ids += [start] + self.encode(role+'\n'+message) + [end] + self.encode('\n')
        ids += [start] + self.encode('assistant\n')
        n = len(ids)
        require(n <= 640 and 1 < len(labels) <= 26, 'inference budget')
        x = weight('token_embd.weight', ids)
        angles = np.arange(n)[:, None] * 1e6 ** (-np.arange(32)/32)
        cos, sin = (fn(angles).astype('f')[:, None, :] for fn in (np.cos, np.sin))
        mask = np.triu(np.full((n, n), -np.inf, dtype='f'), k=1)

        def rope(x):
            a, b = np.split(x, 2, axis=-1)
            return np.concatenate([a*cos-b*sin, b*cos+a*sin], axis=-1)

        for layer in range(24):
            prefix = f'blk.{layer}.'
            h = norm(x, prefix+'attn_norm.weight')

            def project(letter):
                key = prefix+'attn_'+letter
                return (h @ weight(key+'.weight').T + weight(key+'.bias')).reshape(n, -1, 64)

            q = rope(project('q')).transpose(1, 0, 2)
            k = rope(project('k')).repeat(7, axis=1).transpose(1, 2, 0)
            v = project('v').repeat(7, axis=1).transpose(1, 0, 2)
            scores = (q @ k) / 8 + mask
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            ctx = (probs / probs.sum(-1, keepdims=True)) @ v
            x = x + ctx.transpose(1, 0, 2).reshape(n, 896) @ weight(prefix+'attn_output.weight').T
            h = norm(x, prefix+'ffn_norm.weight')
            gate = h @ weight(prefix+'ffn_gate.weight').T
            up = h @ weight(prefix+'ffn_up.weight').T
            x = x + ((gate / (1 + np.exp(-gate.clip(-80, 80)))) * up) @ weight(prefix+'ffn_down.weight').T
        logits = weight('output.weight', [self.vocab[c] for c in labels]) @ norm(x[-1], 'output_norm.weight')
        require(np.isfinite(logits).all(), 'non-finite scores')
        return labels[int(logits.argmax())], dict(zip(labels, map(float, logits)))
