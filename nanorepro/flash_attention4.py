"""Compatibility wrapper for FA4 attention kernel for B200/B300 when using PyTorch 2.9

PyTorch 2.9 compailer fails when tracing into the FA4 kernel.
Newer PyTorch versions fix this, but I want to keep 2.9 for bit-compatibility with Nanochat.
This wrapper hides the FA4 kernel in an opaque torch custom OP, so compiler doesn't trace into FA4.
"""
import torch
from flash_attn.cute.interface import _flash_attn_fwd, _flash_attn_bwd   # flash-attn-4 package

# Custom OP wrapper for FA4 forward pass
@torch.library.custom_op("nanochat_fa4::forward", mutates_args=())
def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
             causal: bool, left: int, right: int) -> tuple[torch.Tensor, torch.Tensor]:
    # output, log-sum-exp for the backward pass
    # q: [B, T_q, H_q, D_qk]   - shapes needed by FA4 kernel
    # k: [B, T_kv, H_kv, D_qk]
    # v: [B, T_kv, H_kv, D_v]
    # out: [B, T_q, H_q, D_v]  - attention output
    # lse: [B, H_q, T_q]       - one value per batch item, head, query position
    out, lse, *_ = _flash_attn_fwd(q, k, v, causal=causal,
                                   window_size_left=left, window_size_right=right, return_lse=True)
    return out, lse

# Fake forward pass, so compiler can grab shapes, dtypes etc
@_forward.register_fake
def _forward_fake(q, k, v, causal, left, right):
    # fake output tensors with correct shapes
    # out: [B, T_q, H_q, D_v]  - attention output
    # lse: [B, H_q, T_q]       - one value per batch item, head, query position    
    out = torch.empty(q.shape[:-1] + (v.shape[-1],), device=q.device, dtype=q.dtype)
    lse = torch.empty((q.shape[0], q.shape[2], q.shape[1]), device=q.device, dtype=torch.float32)  # FA4 kernel accumulates and returns fp32
    return out, lse

# Backward pass for our custom OP
@torch.library.custom_op("nanochat_fa4::backward", mutates_args=())
def _backward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              out: torch.Tensor, dout: torch.Tensor, lse: torch.Tensor,
              causal: bool, left: int, right: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # gradients for q,k,v
    return _flash_attn_bwd(q, k, v, out, dout, lse, causal=causal,
                           window_size_left=left, window_size_right=right)

# Fake bwd pass, so compiler can grab shapes
@_backward.register_fake
def _backward_fake(q, k, v, out, dout, lse, causal, left, right):
    # out - attn output from fwd pass; dout - gradient of loss w.r.t. out
    # fake gradients with correct shapes
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

# Context setup for autograd, called automatically by autograd after fwd
def _setup_context(ctx, inputs, output):
    # store stuff needed for backward pass
    q, k, v, causal, left, right = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)    # tensors
    ctx.options = causal, left, right           # plain python vars go to options
    ctx.mark_non_differentiable(lse)            # supporting data for backward, not a differentiable output

# Autograd backward function, incorporates saved context and calls our custom backward op
def _autograd_backward(ctx, dout, dlse):
    q, k, v, out, lse = ctx.saved_tensors
    dq, dk, dv = _backward(q, k, v, out, dout, lse, *ctx.options)
    return dq, dk, dv, None, None, None

# Actually register our op
_forward.register_autograd(_autograd_backward, setup_context=_setup_context)

# Define user-facing flash attention function
def flash_attn_func(q, k, v, causal, window_size):
    return _forward(q, k, v, causal, window_size[0], window_size[1])[0]
