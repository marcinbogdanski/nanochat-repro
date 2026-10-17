import torch
import torch.nn.functional as F

# This runs on import, before the ddp_init(), so we don't know the rank yet.
# We will check zero-th GPU and not try to pick per-gpu kernel variants.
# We can't lazy init in fa3_attn_func() because it is part of hot fused path.
# In theory we could auto-detect after ddp_init() and before torch.compile(),
# but it's not worth it for this project, for case that is very unlikely.
from kernels import get_kernel
if torch.cuda.is_available() and torch.cuda.get_device_capability(device=0)[0] == 9:
    # Specifically for Hopper, about 2-3% faster
    _fa3 = get_kernel('varunneal/flash-attention-3').flash_attn_interface
elif torch.cuda.is_available():
    # Flash Attention 2; d12 runs: on 2x3090 ~0.47% faster than attn3, on 2x5060ti attn3 is not supported and FA4 ~1.5% slower than FA2
    _fa3 = get_kernel('kernels-community/flash-attn2').flash_attn_interface
else:
    _fa3 = None  # CPU and Apple MPS use SDPA.

def fa3_attn_func(q, k, v, causal, window_size):
    # q, k, v are [B,T,nh,hs] dims
    return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

def fa3_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size):
    # q, k, v are [B,T_new,nh,hs] dims, k_cache, v_cache are pre-allocated [B,T_max,nh,hs] dims
    return _fa3.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens, causal=causal, window_size=window_size)


@torch.library.custom_op("nanorepro::fa_decode", mutates_args=("k_cache", "v_cache"))
def _fa_decode(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
               k: torch.Tensor, v: torch.Tensor, cache_seqlens: torch.Tensor,
               causal: bool, window_left: int, window_right: int) -> torch.Tensor:
    # FA2's KV-cache entry point has no fake implementation in some builds.
    # Keep it opaque to the compiler, describing its mutations and output below.
    # The CUDA kernel and attention calculation are exactly the ordinary FA path.
    return fa3_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens,
                               causal, (window_left, window_right))


@_fa_decode.register_fake
def _(q, k_cache, v_cache, k, v, cache_seqlens, causal, window_left, window_right):
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


def fa3_decode_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size):
    """Compiler-visible inference wrapper; training continues to use FA directly."""
    return _fa_decode(q, k_cache, v_cache, k, v, cache_seqlens,
                      causal, window_size[0], window_size[1])

def _eager_sdpa(q, k, v, **kwargs):
    # PyTorch 2.9.1 MPS reduced-precision SDPA produced inconsistent decode
    # logits. Upcast only attention during inference; preserve CUDA/training.
    if q.device.type == "mps" and q.dtype in (torch.bfloat16, torch.float16) and not torch.is_grad_enabled():
        return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), **kwargs).to(q.dtype)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def _sdpa_attn_func(q, k, v, causal, window_size):
    """SDPA wrapper to implement window_size"""
    assert causal
    assert window_size[1] == 0  # future attention not supported
    # q, k, v are [B,nh,T,hs] dims
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]
    
    # Full size window and square mask
    #   Tq == Tk           <- square attention matrix
    #   (W < 0 or W > Tk)  <- full window
    # We are reduced to standard square attention matrix, no need for a mask
    # [1, 0, 0]
    # [1, 1, 0]
    # [1, 1, 1]
    if Tq == Tk and (window < 0 or window >= Tk):
        return _eager_sdpa(q, k, v, is_causal=True)
    
    # Generation special case, can disable 'causal'
    #   Tq == 1   <- one token generation
    #   W >= 0    <- window enabled (not -1)
    #   W < Tk    <- there is something to cut
    #  v--v--------------- cut these two zeros
    # [0, 0, 1, 1, 1]
    if Tq == 1:
        if window >= 0 and window < Tk:  # window enabled (not -1) and in effect
            # [0, 0, 1, 1, 1] -> [1, 1, 1]
            start = Tk - (window+1)
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return _eager_sdpa(q, k, v, is_causal=False)
    
    # Example for T1 = 5, Tk = 8, W = 2
    row_idx = (Tk-Tq) + torch.arange(Tq, device=q.device)
    row_idx = row_idx.unsqueeze(1)                            # column [[3], [4], [5], [6], [7]]
    col_idx = torch.arange(Tk, device=q.device).unsqueeze(0)  # row [0, 1, 2, 3, 4, 5, 6, 7]

    # [[1, 1, 1, 1, 0, 0, 0, 0],
    #  [1, 1, 1, 1, 1, 0, 0, 0],
    #  [1, 1, 1, 1, 1, 1, 0, 0],
    #  [1, 1, 1, 1, 1, 1, 1, 0],
    #  [1, 1, 1, 1, 1, 1, 1, 1]]
    mask = col_idx <= row_idx

    # window enabled (not -1) and has effect
    if window >= 0 and window < Tk:
        # [[0, 1, 1, 1, 1, 1, 1, 1],
        #  [0, 0, 1, 1, 1, 1, 1, 1],
        #  [0, 0, 0, 1, 1, 1, 1, 1],
        #  [0, 0, 0, 0, 1, 1, 1, 1],
        #  [0, 0, 0, 0, 0, 1, 1, 1]]
        in_window_mask = (row_idx - col_idx) <= window

        # Note we could technically 'cut' first column, but meh
        # [[0, 1, 1, 1, 0, 0, 0, 0],
        #  [0, 0, 1, 1, 1, 0, 0, 0],
        #  [0, 0, 0, 1, 1, 1, 0, 0],
        #  [0, 0, 0, 0, 1, 1, 1, 0],
        #  [0, 0, 0, 0, 0, 1, 1, 1]]
        mask = mask & in_window_mask

    return _eager_sdpa(q, k, v, attn_mask=mask)


def sdpa_attn_func(q, k, v, causal, window_size):
    """SDPA wrapper to match FA3 API"""
    #  q, k, v are [B,T,nh,hs] dims, but PyTorch SDPA expects B,nh,T,hs
    q = q.transpose(1, 2)  # B,nh,T,hs
    k = k.transpose(1, 2)  # B,nh,T,hs
    v = v.transpose(1, 2)  # B,nh,T,hs

    # Actual attention call
    y = _sdpa_attn_func(q, k, v, causal=causal, window_size=window_size)

    # Transpose back
    return y.transpose(1, 2)  # B,T,nh,hs

def sdpa_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size):
    assert q.shape == k.shape == v.shape
    assert k_cache.shape == v_cache.shape
    # Determine shapes
    B, T_new, nh, hs = q.shape
    T_max = k_cache.shape[1]
    T_start = cache_seqlens[0].item()
    T_end = T_start + T_new
    assert T_end <= T_max  # make sure we fit in the cache
    # Write cache in-place, same as FA3
    k_cache[:,T_start:T_end,:,:] = k
    v_cache[:,T_start:T_end,:,:] = v
    # Trim so mask aligns correctly to last active token in cache
    k_cache_trim = k_cache[:, :T_end, :, :]
    v_cache_trim = v_cache[:, :T_end, :, :]
    # Call SDPA with the cache
    y = sdpa_attn_func(q, k_cache_trim, v_cache_trim, causal=causal, window_size=window_size)
    return y


def sdpa_decode_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, positions, window_size):
    """One-token decode with fixed shapes and no GPU-to-CPU position read.

    Unlike the eager path, attend over the whole allocation. Mask unwritten
    slots and tokens outside this layer's window. All rows share a position.
    """
    assert q.size(1) == 1
    pos = cache_seqlens[:1].long()
    k_cache.index_copy_(1, pos, k)
    v_cache.index_copy_(1, pos, v)
    mask = positions <= pos
    if window_size[0] >= 0:
        mask = mask & (positions >= pos - window_size[0])
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2),
        attn_mask=mask.view(1, 1, 1, -1))
    return y.transpose(1, 2)
