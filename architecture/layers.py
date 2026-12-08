# building blocks shared by all the architectures. same as in the lm_playground notebooks, except that nothing is cast to
# float32 on purpose (the notebooks call .float() in RoPE and RMSNorm), so the float64 checks in tests/ work. in float32 it's identical
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask


def rope_angles(dim, end, theta=10000.0, dtype=torch.float32):
    # the angles of rotary embeddings for positions 0..end-1, (end, dim/2). computed in float32 like the notebooks.
    # (rounded to float32, the angle of position p - q isn't exactly the angle of p minus the one of q, so a kv cache that starts
    # at another position changes the results at ~1e-7. the float64 checks in tests/ use float64 angles)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].to(dtype) / dim))
    t = torch.arange(end, dtype=dtype)
    return torch.outer(t, freqs)


def apply_rotary_emb(xq, xk, angles):
    # xq (B, H, Tq, C/H), xk (B, H, Tk, C/H), angles (Tk, C/H/2). the queries are the last Tq positions of the keys
    freqs_cis = torch.polar(torch.ones_like(angles), angles) # complex
    xq_ = torch.view_as_complex(xq.reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.reshape(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis[-xq_.shape[-2]:]).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FeedForward(nn.Module):
    """ SwiGLU MLP. can also run with weights given from outside (the fast weights of TTT) """
    def __init__(self, config):
        super().__init__()
        self.lin_1 = nn.Linear(config.embed_size, config.embed_size*config.hidden_mult, bias=False)
        self.lin_2 = nn.Linear(config.embed_size, config.embed_size*config.hidden_mult, bias=False)
        self.lin_3 = nn.Linear(config.embed_size*config.hidden_mult, config.embed_size, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x, fast_weights=None):
        if fast_weights is None:
            return self.lin_3(self.silu(self.lin_1(x)) * self.lin_2(x))
        # the same MLP, but with the weights that are being updated by TTT instead of our own
        # every sequence in the batch has its own copy of these weights, so they are (B, out, in)
        w_1, w_2, w_3 = fast_weights
        x = self.silu(x @ w_1.transpose(1, 2)) * (x @ w_2.transpose(1, 2))
        return x @ w_3.transpose(1, 2)


class Attention(nn.Module):
    """ multiple heads of causal self-attention in parallel, every token sees itself and the window_size-1 tokens before it """
    def __init__(self, config, use_flex=False):
        super().__init__()
        self.seq_len = config.seq_len
        self.window_size = config.window_size
        self.head_num = config.head_num
        self.head_size = config.embed_size // config.head_num
        self.query = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.key = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.value = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.o = nn.Linear(config.embed_size, config.embed_size, bias=False)
        # positions needed: a kv cache of window_size tokens plus up to window_size new ones, or the whole sequence at once
        n_pos = max(2 * config.window_size, config.seq_len)
        self.register_buffer('angles', rope_angles(self.head_size, n_pos), persistent=False)
        ones = torch.ones(n_pos, n_pos)
        self.register_buffer('window', torch.tril(ones) - torch.tril(ones, -config.window_size), persistent=False)
        # flex attention for the whole training sequence at once (the transformer, compiled). the TTT models can't use it,
        # because it has no gradients of gradients
        self.use_flex = use_flex
        if use_flex:
            w = config.window_size
            def sliding_window(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & (q_idx - kv_idx < w)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.block_mask = create_block_mask(sliding_window, B=None, H=None, Q_LEN=config.seq_len, KV_LEN=config.seq_len, device=device)

    def forward(self, x, kv_cache=None):
        # kv_cache: None for the whole sequence at once, else (k_past, v_past) (both None at the start). returns (out, new kv)
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)
        k = self.key(x).view(B, T, self.head_num, self.head_size).transpose(1, 2)   # (B, H, T, C/H)
        v = self.value(x).view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)
        if kv_cache is not None:
            k_past, v_past = kv_cache
            if k_past is not None:
                k = torch.cat((k_past, k), dim=2)
                v = torch.cat((v_past, v), dim=2)
            # only the last window_size tokens can be seen by the next tokens
            new_kv = (k[:, :, -self.window_size:], v[:, :, -self.window_size:])
        else:
            new_kv = (k, v) # the keys and values of the whole sequence
        T_k = k.shape[-2]
        q, k = apply_rotary_emb(q, k, self.angles[:T_k])

        if self.use_flex and kv_cache is None and T == self.seq_len:
            out = flex_attention(q, k, v, block_mask=self.block_mask)
        else:
            wei = q @ k.transpose(-2, -1) # (B, H, Tq, C/H) @ (B, H, C/H, Tk) -> (B, H, Tq, Tk)
            wei = wei * self.head_size ** -0.5
            wei = wei.masked_fill(self.window[T_k-T:T_k, :T_k] == 0, float('-inf'))
            wei = F.softmax(wei, dim=-1)
            out = wei @ v # (B, H, Tq, Tk) @ (B, H, Tk, C/H) -> (B, H, Tq, C/H)
        out = out.transpose(1, 2).contiguous().view(B, T, C) # (B, H, Tq, C/H) -> (B, Tq, C)
        return self.o(out), new_kv


class Block(nn.Module):
    def __init__(self, config, use_flex=False):
        super().__init__()
        self.sa_heads = Attention(config, use_flex)
        self.ff_layer = FeedForward(config)
        self.sa_norm = RMSNorm(config.embed_size)
        self.ff_norm = RMSNorm(config.embed_size)

    def forward(self, x, kv_cache=None, fast_weights=None):
        a, kv_cache = self.sa_heads(self.sa_norm(x), kv_cache)
        h = x + a
        # in the blocks that TTT updates, fast_weights are the weights of ff_layer that TTT is training
        o = h + self.ff_layer(self.ff_norm(h), fast_weights)
        return o, kv_cache


class LM(nn.Module):
    """ embeddings -> blocks -> lm head. the parameter names are the same as in the notebooks, so checkpoints can be shared """
    def __init__(self, config, use_flex=False):
        super().__init__()
        self.config = config
        self.layer_num = config.layer_num
        self.seq_len = config.seq_len
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.embed_size)
        self.lm_head = nn.Linear(config.embed_size, config.vocab_size, bias=False)
        self.blocks = nn.ModuleList([Block(config, use_flex) for _ in range(config.layer_num)])
