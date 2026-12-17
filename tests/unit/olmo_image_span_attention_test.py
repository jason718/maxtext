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

"""Tests `olmo_bidirectional_image_attention` (OLMo 3.5 bidirectional attention within image spans).

The real `AttentionOp.tpu_flash_attention` runs on a CPU mesh with the Pallas Splash kernels in interpret mode
(both the causal pass and the span-band pass, merged by log-sum-exp). Its output and q/k/v gradients are
compared with a dense softmax under OLMo-core's mask, (causal & same document) | (same image span), and with
the dense `dot_product` path given the same span ids.
"""

import functools
import os
import sys
import unittest
from unittest import mock

from absl.testing import parameterized
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
import numpy as np

from maxtext.configs import pyconfig
from maxtext.kernels.attention import image_span_attention
from maxtext.layers import attention_op as attention_op_lib
from maxtext.layers import quantizations
import maxtext.models.models as models
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path

IMG = (100278, 100279, 100280, 100281, 100282)
SEQ = 512
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 128


def _row_layout(seq, rows):
  """Packed rows: several documents, several images of different lengths, multi-image documents, a span that
  starts a document, a one-token span, images with one text token between them, and an image run that crosses
  a document boundary (which must split into two spans)."""
  rng = np.random.default_rng(0)
  tokens = rng.integers(1, 1000, (rows, seq)).astype(np.int32)
  seg = np.ones((rows, seq), np.int32)
  spans = []
  for r in range(rows):
    if r % 2 == 0:
      bounds = [0, 200, 330, 450]
      runs = [(10, 60), (61, 75), (190, 230), (300, 420), (449, 452)]
    else:
      bounds = [0, 100, 270]
      runs = [(100, 200), (201, 202), (230, 240), (300, 500)]
    for i, b in enumerate(bounds):
      seg[r, b:] = i + 1
    for s, e in runs:
      tokens[r, s:e] = rng.choice(IMG, e - s)
    spans.append(runs)
  # Trailing padding (segment 0) in the last row.
  seg[-1, seq - 7 :] = 0
  return jnp.asarray(tokens), jnp.asarray(seg)


def _dense_reference(q, k, v, seg, span):
  """Softmax attention under (causal & same document) | (same image span); q: [B, L, H, D]."""
  rep = q.shape[2] // k.shape[2]
  k = jnp.repeat(k, rep, axis=2)
  v = jnp.repeat(v, rep, axis=2)
  logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, precision="highest")
  i = jnp.arange(q.shape[1])
  mask = (i[:, None] >= i[None, :])[None] & (seg[:, :, None] == seg[:, None, :])
  mask = mask | image_span_attention.dense_image_span_mask(span)
  p = jax.nn.softmax(jnp.where(mask[:, None], logits, -1e30), axis=-1)
  return jnp.einsum("bhqk,bkhd->bqhd", p, v, precision="highest")


_make_span_kernels = image_span_attention.make_span_kernels


def _interpret_span_kernels(*args, **kwargs):
  return _make_span_kernels(*args, **{**kwargs, "interpret": True})


class ImageSpanIdsTest(unittest.TestCase):

  def test_span_ids_cut_at_documents_and_text(self):
    tokens = jnp.asarray([[5, IMG[0], IMG[2], 7, IMG[2], IMG[1], IMG[2], IMG[2], 9, IMG[3]]], jnp.int32)
    seg = jnp.asarray([[1, 1, 1, 1, 1, 1, 2, 2, 2, 2]], jnp.int32)
    span = image_span_attention.image_span_ids_from_tokens(tokens, seg, IMG)
    np.testing.assert_array_equal(span, [[0, 1, 1, 0, 2, 2, 3, 3, 0, 4]])
    tail = image_span_attention.image_span_tail(span)
    np.testing.assert_array_equal(tail, [[0, 1, 0, 0, 1, 0, 1, 0, 0, 0]])
    self.assertEqual(image_span_attention.max_image_span_len(np.asarray(tokens), np.asarray(seg), IMG), 2)
    # Without document ids the run 4..7 is one span.
    span_noseg = image_span_attention.image_span_ids_from_tokens(tokens, None, IMG)
    np.testing.assert_array_equal(span_noseg, [[0, 1, 1, 0, 2, 2, 2, 2, 0, 3]])
    self.assertEqual(image_span_attention.max_image_span_len(np.asarray(tokens), None, IMG), 4)

  def test_host_max_span_len_matches_device_spans(self):
    tokens, seg = _row_layout(SEQ, 3)
    span = np.asarray(image_span_attention.image_span_ids_from_tokens(tokens, seg, IMG))
    expected = max(int(np.bincount(row[row > 0]).max()) for row in span)
    self.assertEqual(image_span_attention.max_image_span_len(np.asarray(tokens), np.asarray(seg), IMG), expected)
    self.assertEqual(expected, 200)


class ImageSpanLengthGuardTest(unittest.TestCase):

  def test_guard_refuses_spans_longer_than_the_band(self):
    from maxtext.input_pipeline import olmo_mm_data_processing as dp  # pylint: disable=import-outside-toplevel

    tokens, seg = _row_layout(SEQ, 2)
    batch = {"inputs": np.asarray(tokens), "inputs_segmentation": np.asarray(seg)}

    class _Loader:
      closed = False

      def __iter__(self):
        return iter([batch])

      def close(self):
        _Loader.closed = True

    self.assertIs(next(iter(dp._ImageSpanLengthGuard(_Loader(), IMG, 200))), batch)  # pylint: disable=protected-access
    guard = dp._ImageSpanLengthGuard(_Loader(), IMG, 199)  # pylint: disable=protected-access
    with self.assertRaisesRegex(ValueError, "exceeds olmo_image_span_max_len=199"):
      next(iter(guard))
    guard.close()
    self.assertTrue(_Loader.closed)


class ImageSpanSplashTest(parameterized.TestCase):
  """The two-pass Splash path in `AttentionOp.tpu_flash_attention` against dense references."""

  def _config(self, data, context, attention="flash", max_span=256):
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="olmo_image_span_attention_test",
        enable_checkpointing=False,
        attention=attention,
        dtype="float32",
        ici_data_parallelism=data,
        # The remaining devices shard the batch, so every test uses the whole CPU mesh.
        ici_fsdp_parallelism=jax.device_count() // (data * context),
        ici_context_parallelism=context,
        context_parallel_load_balance=False,
        max_target_length=SEQ,
        per_device_batch_size=1,
        base_num_query_heads=HEADS,
        base_num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        sa_block_q=128,
        sa_block_kv=128,
        sa_block_kv_compute=128,
        sa_block_q_dkv=128,
        sa_block_kv_dkv=128,
        sa_block_kv_dkv_compute=128,
        sa_block_q_dq=128,
        sa_block_kv_dq=128,
        olmo_image_span_max_len=max_span,
    )

  def _inputs(self, cfg):
    batch = cfg.ici_data_parallelism * cfg.ici_fsdp_parallelism
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    q = jax.random.normal(keys[0], (batch, SEQ, HEADS, HEAD_DIM))
    k = jax.random.normal(keys[1], (batch, SEQ, KV_HEADS, HEAD_DIM))
    v = jax.random.normal(keys[2], (batch, SEQ, KV_HEADS, HEAD_DIM))
    dout = jax.random.normal(keys[3], (batch, SEQ, HEADS, HEAD_DIM))
    tokens, seg = _row_layout(SEQ, batch)
    span = image_span_attention.image_span_ids_from_tokens(tokens, seg, IMG)
    return q, k, v, dout, seg, span

  def _run_op(self, cfg, fn, q, k, v, dout, seg, span):
    """Value and q/k/v gradients of sum(fn(op, q, k, v, seg, span) * dout) on the config's mesh."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    op = attention_op_lib.AttentionOp(
        config=cfg,
        num_query_heads=HEADS,
        num_kv_heads=KV_HEADS,
        max_target_length=SEQ,
        mesh=mesh,
        attention_kernel=cfg.attention,
        dtype=jnp.float32,
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      spec = nn_partitioning.logical_to_mesh_axes(("activation_batch", "activation_length", None, None))
      seg_spec = nn_partitioning.logical_to_mesh_axes(("activation_batch", "activation_length"))
      q, k, v, dout = (jax.device_put(t, NamedSharding(mesh, spec)) for t in (q, k, v, dout))
      seg, span = (jax.device_put(t, NamedSharding(mesh, seg_spec)) for t in (seg, span))

      def loss(q, k, v):
        out = fn(op, q, k, v, seg, span)
        return jnp.sum(out * dout), out

      (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    return [np.asarray(x) for x in (out, *grads)]

  def _flash(self, cfg, *args):
    def fn(op, q, k, v, seg, span):
      out, _ = op.tpu_flash_attention(q, k, v, seg, image_span_ids=span)
      return out

    with mock.patch.object(attention_op_lib.image_span_attention, "make_span_kernels", _interpret_span_kernels):
      return self._run_op(cfg, fn, *args)

  def _reference(self, q, k, v, dout, seg, span):
    out, vjp = jax.vjp(functools.partial(_dense_reference, seg=seg, span=span), q, k, v)
    return [np.asarray(x) for x in (out, *vjp(dout))]

  def _assert_close(self, got, want, tol):
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, want):
      self.assertFalse(np.isnan(a).any(), name)
      err = float(np.max(np.abs(a - b)))
      scale = float(np.max(np.abs(b)))
      print(f"  {name}: max abs diff {err:.3e} (max |ref| {scale:.3e})")
      self.assertLess(err, tol * max(scale, 1.0), name)

  @parameterized.named_parameters(
      ("single_device", 1, 1),
      ("cp4", 1, 4),
      ("dp2_cp4", 2, 4),
  )
  def test_flash_matches_dense_reference(self, data, context):
    if jax.device_count() % (data * context):
      self.skipTest(f"needs a multiple of {data * context} devices")
    cfg = self._config(data, context)
    args = self._inputs(cfg)
    got = self._flash(cfg, *args)
    self._assert_close(got, self._reference(*args), 2e-5)

  def test_dot_product_matches_dense_reference(self):
    cfg = self._config(1, 1, attention="dot_product")
    args = self._inputs(cfg)

    def fn(op, q, k, v, seg, span):
      return op(q, k, v, seg, None, "train", image_span_ids=span)

    with jax.default_matmul_precision("highest"):
      got = self._run_op(cfg, fn, *args)
    self._assert_close(got, self._reference(*args), 2e-5)

  def test_bidirectional_mask_path_merges_runs_across_documents(self):
    """The existing `bidirectional_mask` (Gemma 3) merges contiguous image runs and ignores documents. On a
    layout whose image runs stay inside one document it equals the span semantics; across a document boundary
    it lets the two documents' image tokens see each other, which the span ids do not."""
    cfg = self._config(1, 1, attention="dot_product")
    q, k, v, dout, seg, span = self._inputs(cfg)

    def bidir(op, q, k, v, seg, span):
      return op(q, k, v, seg, None, "train", bidirectional_mask=span > 0)

    with jax.default_matmul_precision("highest"):
      got = self._run_op(cfg, bidir, q, k, v, dout, seg, span)
    want = self._reference(q, k, v, dout, seg, span)
    # Even rows have image runs 190..229, 300..419 and 449..451 across the document boundaries at 200, 330 and
    # 450; odd rows have none.
    crossing = np.r_[190:230, 300:420, 449:452]
    inside = np.setdiff1d(np.arange(SEQ), crossing)
    np.testing.assert_allclose(got[0][0, inside], want[0][0, inside], atol=2e-5)
    np.testing.assert_allclose(got[0][1], want[0][1], atol=2e-5)
    leak = np.max(np.abs(got[0][0, crossing] - want[0][0, crossing]), axis=(1, 2))
    self.assertGreater(float(leak.max()), 1e-2)

  def test_text_only_batch_equals_causal_flash(self):
    """No image token: the span path (pass B skipped by lax.cond) equals the causal Splash path."""
    cfg = self._config(1, 1)
    q, k, v, dout, seg, span = self._inputs(cfg)
    span = jnp.zeros_like(span)
    got = self._flash(cfg, q, k, v, dout, seg, span)
    want = self._reference(q, k, v, dout, seg, span)
    self._assert_close(got, want, 2e-5)

  def test_span_longer_than_band_is_cut(self):
    """A span longer than olmo_image_span_max_len loses its far keys (the input pipeline refuses such
    batches); with a band of 64 the 200-token spans differ from the reference, the text does not."""
    cfg = self._config(1, 1, max_span=64)
    args = self._inputs(cfg)
    got = self._flash(cfg, *args)
    want = self._reference(*args)
    np.testing.assert_allclose(got[0][0, :100], want[0][0, :100], atol=2e-5)
    self.assertGreater(float(np.max(np.abs(got[0][0, 300:420] - want[0][0, 300:420]))), 1e-3)

  def test_rejects_unsupported_settings(self):
    cfg = self._config(1, 1)
    q, k, v, _, seg, span = self._inputs(cfg)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    op = attention_op_lib.AttentionOp(
        config=cfg,
        num_query_heads=HEADS,
        num_kv_heads=KV_HEADS,
        max_target_length=SEQ,
        mesh=mesh,
        attention_kernel="flash",
        dtype=jnp.float32,
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      with self.assertRaisesRegex(NotImplementedError, "decoder_segment_ids"):
        op.tpu_flash_attention(q, k, v, None, image_span_ids=span)
      with self.assertRaisesRegex(NotImplementedError, "record_max_logits"):
        op.tpu_flash_attention(q, k, v, seg, record_max_logits=True, image_span_ids=span)


def _model_config(extra=()):
  return pyconfig.initialize(
      [
          "",
          os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml"),
          "model_name=olmoe3-30m",
          "run_name=olmo_image_span_attention_test",
          "enable_checkpointing=False",
          "per_device_batch_size=1",
          "max_target_length=128",
          "override_model_config=True",
          "base_num_decoder_layers=10",
          "dtype=float32",
          "weight_dtype=float32",
          "megablox=False",
          "sparse_matmul=False",
          "attention=dot_product",
          "use_scalable_softmax=True",
          # EMo pools are per document (not causal), so they would carry later tokens into earlier logits.
          "emo_enabled=False",
          "skip_jax_distributed_system=True",
          *extra,
      ],
  )


class OLMoE3ImageSpanModelTest(parameterized.TestCase):
  """The flag reaches the full-attention layers (unrolled and scanned) and nothing else."""

  def _logits(self, cfg, tokens, positions, seg, params=None):
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = models.transformer_as_linen(cfg, mesh, quant=quantizations.configure_quantization(cfg))
    with mesh:
      if params is None:
        params = model.init({"params": jax.random.PRNGKey(0)}, tokens, positions, seg)
      out = model.apply(params, tokens, positions, seg, enable_dropout=False)
    return (out[0] if isinstance(out, tuple) else out), params

  def _inputs(self):
    tokens = np.arange(1, 129, dtype=np.int32)[None, :]
    seg = np.ones((1, 128), np.int32)
    seg[0, 64:] = 2
    tokens[0, 20:40] = IMG[2]
    tokens[0, 20] = IMG[4]
    tokens[0, 39] = IMG[1]
    tokens[0, 80:90] = IMG[2]
    positions = np.concatenate([np.arange(64), np.arange(64)])[None, :].astype(np.int32)
    return jnp.asarray(tokens), jnp.asarray(positions), jnp.asarray(seg)

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_flag_changes_only_image_tokens_and_later(self, scan_layers):
    tokens, positions, seg = self._inputs()
    base, params = self._logits(_model_config([f"scan_layers={scan_layers}"]), tokens, positions, seg)
    calls = []
    real = image_span_attention.dense_image_span_mask

    def counting(span):
      calls.append(span.shape)
      return real(span)

    with mock.patch.object(attention_op_lib.image_span_attention, "dense_image_span_mask", counting):
      cfg_on = _model_config([f"scan_layers={scan_layers}", "olmo_bidirectional_image_attention=True"])
      bidir, _ = self._logits(cfg_on, tokens, positions, seg, params)
    # Two full-attention layers (indices 4 and 9; the second inside the scanned cycle when scanned).
    self.assertLen(calls, 2)
    base, bidir = np.asarray(base), np.asarray(bidir)
    np.testing.assert_array_equal(bidir[0, :20], base[0, :20])
    np.testing.assert_array_equal(bidir[0, 64:80], base[0, 64:80])
    self.assertGreater(float(np.max(np.abs(bidir[0, 20:40] - base[0, 20:40]))), 1e-4)

  def test_text_only_rows_unchanged(self):
    tokens, positions, seg = self._inputs()
    tokens = jnp.where(jnp.isin(tokens, jnp.asarray(IMG)), 7, tokens)
    base, params = self._logits(_model_config(), tokens, positions, seg)
    bidir, _ = self._logits(_model_config(["olmo_bidirectional_image_attention=True"]), tokens, positions, seg, params)
    np.testing.assert_array_equal(np.asarray(bidir), np.asarray(base))

  def test_config_validation(self):
    with self.assertRaisesRegex(ValueError, "olmo_bidirectional_image_attention needs"):
      _model_config(["olmo_bidirectional_image_attention=True", "olmoe3_segments_for_emo_only=True"])
    self.assertFalse(_model_config().olmo_bidirectional_image_attention)


if __name__ == "__main__":
  unittest.main()
