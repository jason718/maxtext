# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bidirectional attention within image spans, on top of causal Splash attention.

The mask is OLMo-core's (``MultimodalLM``, ``image_span_ids_from_token_types``):

  allowed(q, k) = (k <= q and segment[q] == segment[k]) or (span[q] > 0 and span[q] == span[k])

where a span is one contiguous run of image tokens inside one packed document (segment). Text stays causal;
an image token also sees the later tokens of its own span.

A dense mask is out of the question at 64K, and Splash takes only static masks plus segment-id equality. The
attention is therefore split into two Splash passes over the same Q/K/V whose key sets are disjoint:

  A. the usual causal pass, segment ids = document ids (keys k <= q);
  B. the strictly-later keys of the query's own span: a static band mask ``q < k < q + max_span_len`` (a
     ``LocalMask`` with offset 1, so Splash skips every block outside the band) and segment ids = span ids,
     with text queries and text keys given ids that never match (their rows are empty).

The two are merged by log-sum-exp. The backward runs each pass's Splash backward with the *merged* output and
log-sum-exp as residuals, which is exactly the gradient of the softmax over the union of the two key sets
(dS_ij = P_ij (dO_i . v_j - dO_i . O_i) with P and O from the union), and sums the q/k/v gradients.

Pass B costs about ``max_span_len / block_kv + 1`` KV blocks per query block (pass A: half the sequence), and a
device whose local queries hold no image token skips it (``lax.cond``).

Spans longer than ``max_span_len`` would be cut silently by the band, so the input pipeline checks the
longest span of every batch (``max_image_span_len``).
"""

from __future__ import annotations

import functools
from typing import Sequence

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as mask_lib
import jax.numpy as jnp
import numpy as np

from maxtext.kernels.attention import splash_attention_kernel as span_splash

# Text tokens get these ids in pass B: a query id never equals a key id, so text rows (and text keys) drop out.
_TEXT_QUERY_SPAN_ID = -1
_TEXT_KEY_SPAN_ID = -2


def image_span_ids_from_tokens(
    tokens: jax.Array, segment_ids: jax.Array | None, image_token_ids: Sequence[int]
) -> jax.Array:
  """Numbers each contiguous run of image tokens ``1, 2, ...`` per row; every other token gets ``0``.

  A run is also cut where the segment (packed document) changes, so no span crosses a document boundary
  (OLMo-core ``image_span_ids_from_token_types`` with ``example_ids``). Padding (segment ``0``) is never an
  image token.

  :param tokens: ``[batch, length]`` input token ids.
  :param segment_ids: ``[batch, length]`` packed-document ids, or ``None`` for one document per row.
  :param image_token_ids: The ids that count as image tokens (``<im_start>``, ``<im_end>``, ``<im_patch>``,
    ``<im_col>``, ``<low_res_im_start>``).

  :returns: ``[batch, length]`` int32 span ids.
  """
  ids = jnp.asarray(np.asarray(sorted(set(int(i) for i in image_token_ids)), dtype=np.int32))
  is_img = jnp.isin(tokens.astype(jnp.int32), ids)
  if segment_ids is not None:
    is_img = is_img & (segment_ids != 0)
  prev_img = jnp.pad(is_img[:, :-1], ((0, 0), (1, 0)), constant_values=False)
  same_run = is_img & prev_img
  if segment_ids is not None:
    prev_seg = jnp.pad(segment_ids[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    same_run = same_run & (segment_ids == prev_seg)
  starts = is_img & ~same_run
  span = jnp.cumsum(starts.astype(jnp.int32), axis=1, dtype=jnp.int32)
  return jnp.where(is_img, span, 0).astype(jnp.int32)


def image_span_tail(span_ids: jax.Array) -> jax.Array:
  """Tokens from each image token to the last token of its span (``0`` for the last one and for text).

  Scalable softmax scales a query by the log of the number of keys it sees. A bidirectional image token sees
  its whole span, so its count is the count of the span's last token: its own plus this tail (OLMo-core
  ``_apply_scalable_softmax`` with ``image_span_ids``). Spans are contiguous and inside one document, so the
  in-document position of the last token is the token's position plus the tail.

  :param span_ids: ``[batch, length]`` span ids from :func:`image_span_ids_from_tokens`.

  :returns: ``[batch, length]`` int32.
  """
  length = span_ids.shape[1]
  idx = jnp.arange(length, dtype=jnp.int32)[None, :]
  is_img = span_ids > 0
  next_span = jnp.pad(span_ids[:, 1:], ((0, 0), (0, 1)), constant_values=0)
  is_end = is_img & (next_span != span_ids)
  end_idx = jax.lax.cummin(jnp.where(is_end, idx, length), axis=1, reverse=True)
  return jnp.where(is_img, end_idx - idx, 0).astype(jnp.int32)


def dense_image_span_mask(span_ids: jax.Array) -> jax.Array:
  """``[batch, q, kv]`` boolean mask of the image-span term alone: same span and an image token."""
  return (span_ids[:, :, None] == span_ids[:, None, :]) & (span_ids[:, :, None] > 0)


def max_image_span_len(tokens: np.ndarray, segment_ids: np.ndarray | None, image_token_ids: Sequence[int]) -> int:
  """Host-side (numpy) length of the longest image span in a batch, with the spans of
  :func:`image_span_ids_from_tokens`."""
  tokens = np.asarray(tokens)
  is_img = np.isin(tokens, np.asarray(sorted(set(int(i) for i in image_token_ids)), dtype=tokens.dtype))
  if segment_ids is not None:
    segment_ids = np.asarray(segment_ids)
    is_img &= segment_ids != 0
  if not is_img.any():
    return 0
  prev_img = np.pad(is_img[:, :-1], ((0, 0), (1, 0)), constant_values=False)
  same_run = is_img & prev_img
  if segment_ids is not None:
    prev_seg = np.pad(segment_ids[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    same_run &= segment_ids == prev_seg
  starts = is_img & ~same_run
  span = np.where(is_img, np.cumsum(starts, axis=1), 0)
  best = 0
  for row in span:
    counts = np.bincount(row[row > 0])
    if counts.size:
      best = max(best, int(counts.max()))
  return best


def span_band_mask(shape: tuple[int, int], max_span_len: int) -> mask_lib.LocalMask:
  """The static mask of pass B: ``q < k <= q + max_span_len - 1``, the strictly-later keys a span can hold."""
  if max_span_len < 2:
    raise ValueError(f"max_span_len must be >= 2, got {max_span_len}.")
  # LocalMask allows shifted_q - left <= k <= shifted_q + right with shifted_q = q + offset.
  return mask_lib.LocalMask(shape=shape, window_size=(0, max_span_len - 2), offset=1)


def block_sizes_from(block_sizes) -> span_splash.BlockSizes:
  """MaxText's Splash ``BlockSizes`` with the tile sizes and layouts of a ``jax.experimental`` Splash config."""
  return span_splash.BlockSizes(
      block_q=block_sizes.block_q,
      block_kv=block_sizes.block_kv,
      block_kv_compute=block_sizes.block_kv_compute,
      block_q_dkv=block_sizes.block_q_dkv,
      block_kv_dkv=block_sizes.block_kv_dkv,
      block_kv_dkv_compute=block_sizes.block_kv_dkv_compute,
      block_q_dq=block_sizes.block_q_dq,
      block_kv_dq=block_sizes.block_kv_dq,
      use_fused_bwd_kernel=block_sizes.use_fused_bwd_kernel,
      q_layout=span_splash.QKVLayout[block_sizes.q_layout.name],
      k_layout=span_splash.QKVLayout[block_sizes.k_layout.name],
      v_layout=span_splash.QKVLayout[block_sizes.v_layout.name],
  )


def make_span_kernels(
    causal_mask: mask_lib.MultiHeadMask,
    band_mask: mask_lib.MultiHeadMask,
    *,
    block_sizes: span_splash.BlockSizes,
    head_shards: int,
    q_seq_shards: int,
    attn_logits_soft_cap: float | None,
    residual_checkpoint_name: str | None = "context",
    interpret: bool = False,
) -> tuple[span_splash.SplashAttentionKernel, span_splash.SplashAttentionKernel]:
  """The pass-A (causal) and pass-B (band) kernels, both from MaxText's Splash copy, which exposes the
  forward with log-sum-exp and the backward from given residuals (``manual_fwd`` / ``manual_bwd``)."""
  make = functools.partial(
      span_splash.make_splash_mha,
      block_sizes=block_sizes,
      head_shards=head_shards,
      q_seq_shards=q_seq_shards,
      attn_logits_soft_cap=attn_logits_soft_cap,
      residual_checkpoint_name=residual_checkpoint_name,
      interpret=interpret,
  )
  return make(causal_mask), make(band_mask)


def _with_kwargs(kernel: span_splash.SplashAttentionKernel, **kwargs) -> span_splash.SplashAttentionKernel:
  return span_splash.SplashAttentionKernel(
      kernel.fwd_mask_info, kernel.dq_mask_info, kernel.dkv_mask_info, **{**kernel.kwargs, **kwargs}
  )


def _merged_fwd_impl(kernel_a, kernel_b, q, k, v, seg_a, seg_b):
  out_a, lse_a = kernel_a.manual_fwd(q, k, v, segment_ids=seg_a)
  out_b, lse_b = kernel_b.manual_fwd(q, k, v, segment_ids=seg_b)
  lse_a = lse_a.astype(jnp.float32)
  lse_b = lse_b.astype(jnp.float32)
  # Pass A always has the diagonal, so lse_a is finite; an empty pass-B row has lse_b ~ the mask value
  # (-0.7 * f32 max), whose weight underflows to exactly 0.
  lse = jnp.logaddexp(lse_a, lse_b)
  w_a = jnp.exp(lse_a - lse)[..., None]
  w_b = jnp.exp(lse_b - lse)[..., None]
  out = (w_a * out_a.astype(jnp.float32) + w_b * out_b.astype(jnp.float32)).astype(q.dtype)
  return out, lse


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _merged_attention(residual_name, kernel_a, kernel_b, q, k, v, seg_a, seg_b):
  """One example (``q: [heads, q_len, head_dim]``): softmax attention over pass A's and pass B's keys."""
  del residual_name
  out, _ = _merged_fwd_impl(kernel_a, kernel_b, q, k, v, seg_a, seg_b)
  return out


def _merged_attention_fwd(residual_name, kernel_a, kernel_b, q, k, v, seg_a, seg_b):
  out, lse = _merged_fwd_impl(kernel_a, kernel_b, q, k, v, seg_a, seg_b)
  if residual_name is not None:
    out = checkpoint_name(out, residual_name)
    lse = checkpoint_name(lse, residual_name)
  return out, (kernel_a, kernel_b, q, k, v, seg_a, seg_b, out, lse)


def _merged_attention_bwd(residual_name, res, do):
  del residual_name
  kernel_a, kernel_b, q, k, v, seg_a, seg_b, out, lse = res
  # Each pass's backward with the merged output and log-sum-exp: P_ij = exp(s_ij - lse_i) and
  # D_i = dO_i . O_i are those of the union softmax, so the two partial gradients add up to the full one.
  dq_a, dk_a, dv_a = kernel_a.manual_bwd(q, k, v, out, lse, do, segment_ids=seg_a)
  dq_b, dk_b, dv_b = kernel_b.manual_bwd(q, k, v, out, lse, do, segment_ids=seg_b)
  return (
      None,
      None,
      (dq_a.astype(jnp.float32) + dq_b.astype(jnp.float32)).astype(q.dtype),
      (dk_a.astype(jnp.float32) + dk_b.astype(jnp.float32)).astype(k.dtype),
      (dv_a.astype(jnp.float32) + dv_b.astype(jnp.float32)).astype(v.dtype),
      None,
      None,
  )


_merged_attention.defvjp(_merged_attention_fwd, _merged_attention_bwd)


def span_splash_attention(
    kernel_a: span_splash.SplashAttentionKernel,
    kernel_b: span_splash.SplashAttentionKernel,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    segment_ids_q: jax.Array | None,
    segment_ids_kv: jax.Array | None,
    span_ids_q: jax.Array,
    span_ids_kv: jax.Array,
) -> jax.Array:
  """Causal attention plus bidirectional attention within image spans, on device-local operands.

  :param kernel_a: Causal kernel from :func:`make_span_kernels` (as built: no saved residuals).
  :param kernel_b: Band kernel from :func:`make_span_kernels`.
  :param query: ``[batch, heads, q_len, head_dim]`` (a query sequence shard under context parallelism).
  :param key: ``[batch, kv_heads, kv_len, head_dim]`` (the whole sequence).
  :param value: ``[batch, kv_heads, kv_len, head_dim]``.
  :param segment_ids_q: ``[batch, q_len]`` document ids of the queries, or ``None``.
  :param segment_ids_kv: ``[batch, kv_len]`` document ids of the keys, or ``None``.
  :param span_ids_q: ``[batch, q_len]`` image span ids of the queries (``0`` for text).
  :param span_ids_kv: ``[batch, kv_len]`` image span ids of the keys.

  :returns: ``[batch, heads, q_len, head_dim]``.
  """
  residual_name = kernel_a.kwargs.get("residual_checkpoint_name")
  manual_a = _with_kwargs(kernel_a, save_residuals=True, residual_checkpoint_name=None)
  manual_b = _with_kwargs(kernel_b, save_residuals=True, residual_checkpoint_name=None)
  plain_a = _with_kwargs(kernel_a, save_residuals=False)

  def seg_ids(q_ids, kv_ids):
    return None if q_ids is None else span_splash.SegmentIds(q=q_ids, kv=kv_ids)

  span_q = jnp.where(span_ids_q > 0, span_ids_q, _TEXT_QUERY_SPAN_ID).astype(jnp.int32)
  span_kv = jnp.where(span_ids_kv > 0, span_ids_kv, _TEXT_KEY_SPAN_ID).astype(jnp.int32)

  def with_images(q, k, v, sq, skv, bq, bkv):
    def one(q, k, v, sq, skv, bq, bkv):
      return _merged_attention(residual_name, manual_a, manual_b, q, k, v, seg_ids(sq, skv), seg_ids(bq, bkv))

    return jax.vmap(one)(q, k, v, sq, skv, bq, bkv)

  def causal_only(q, k, v, sq, skv, bq, bkv):
    del bq, bkv
    return jax.vmap(lambda q, k, v, sq, skv: plain_a(q, k, v, seg_ids(sq, skv)))(q, k, v, sq, skv)

  # No local image query: pass B adds nothing to the output or to any gradient, so it is skipped.
  return jax.lax.cond(
      jnp.any(span_ids_q > 0),
      with_images,
      causal_only,
      query,
      key,
      value,
      segment_ids_q,
      segment_ids_kv,
      span_q,
      span_kv,
  )
