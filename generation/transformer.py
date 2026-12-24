import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, heads, dropout):
        super().__init__()
        assert embed_dim % heads == 0, "embed_dim must be divisible by heads"
        self.heads = heads
        self.dropout = dropout
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.resid_drop = nn.Dropout(dropout)

    def split_heads(self, x):
        b, t, d = x.shape
        return x.view(b, t, self.heads, d // self.heads).transpose(1, 2)        # (b, heads, t, head_dim)

    def forward(self, x, cache=None):
        b, t, d = x.shape
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        # during sampling we pass one code at a time and keep the keys and values of the previous ones
        if cache is not None:
            if 'k' in cache:
                k = torch.cat([cache['k'], k], dim=2)
                v = torch.cat([cache['v'], v], dim=2)
            cache['k'], cache['v'] = k, v

        # softmax(q k^T / sqrt(d)) v, with the causal mask
        y = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, t, d)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, embed_dim, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, heads, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    # input:  start token, z_0, z_1, ..., z_254
    # target: z_0, z_1, z_2, ..., z_255
    def __init__(self, num_embeddings, cfg, size=16, n_classes=47):
        super().__init__()
        embed_dim = cfg['embed_dim']
        self.size = size                        # the image is a grid of 16x16 codes
        self.seq_len = size * size
        self.conditional = cfg['conditional']
        self.start_token = cfg['start_token']
        self.pos = cfg['pos']
        self.no_class = n_classes if self.conditional else 0

        # embeddings
        self.tok_emb = nn.Embedding(num_embeddings, embed_dim)
        if self.start_token == 'learned':
            # one start token for each class + one for "no class"
            self.cond_emb = nn.Embedding(n_classes + 1 if self.conditional else 1, embed_dim)
        if self.pos == '1d':
            self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, embed_dim))
        else:
            self.row_emb = nn.Parameter(torch.zeros(size, embed_dim))
            self.col_emb = nn.Parameter(torch.zeros(size, embed_dim))
        self.drop = nn.Dropout(cfg['dropout'])

        # transformer blocks
        self.blocks = nn.ModuleList([Block(embed_dim, cfg['heads'], cfg['dropout']) for _ in range(cfg['n_layers'])])

        # decoder head
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_embeddings, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_start(self, labels):
        if self.start_token == 'code0':         # Taming Transformers uses the code 0 as start token
            return self.tok_emb(torch.zeros_like(labels)).unsqueeze(1)
        if not self.conditional:
            labels = torch.zeros_like(labels)
        return self.cond_emb(labels).unsqueeze(1)

    def get_positions(self, start, length):
        if self.pos == '1d':
            return self.pos_emb[:, start:start + length]
        p = torch.arange(start, start + length, device=self.row_emb.device)
        return (self.row_emb[p // self.size] + self.col_emb[p % self.size]).unsqueeze(0)

    def forward(self, codes, labels):
        x = torch.cat([self.get_start(labels), self.tok_emb(codes[:, :-1])], dim=1)
        x = self.drop(x + self.get_positions(0, self.seq_len))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))          # (batch_size, seq_len, num_embeddings)

    @torch.no_grad()
    def sample(self, labels, temperature=1.0, top_k=None, guidance=1.0, generator=None):
        # classifier-free guidance: logits without class + guidance * (logits with class - logits without class)
        use_guidance = self.conditional and guidance != 1.0
        if use_guidance:
            labels = torch.cat([labels, torch.full_like(labels, self.no_class)])

        caches = [{} for _ in self.blocks]
        x = self.get_start(labels)
        codes = []
        for i in range(self.seq_len):
            x = x + self.get_positions(i, 1)
            for block, cache in zip(self.blocks, caches):
                x = block(x, cache)
            logits = self.head(self.ln_f(x[:, -1])).float()

            if use_guidance:
                with_class, without_class = logits.chunk(2)
                logits = without_class + guidance * (with_class - without_class)

            logits = logits / temperature
            if top_k is not None and top_k < logits.shape[-1]:
                smallest = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < smallest, -math.inf)

            code = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
            codes.append(code)
            x = self.tok_emb(torch.cat([code, code]) if use_guidance else code)
        return torch.cat(codes, dim=1)