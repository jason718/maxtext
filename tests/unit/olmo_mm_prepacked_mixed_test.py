# Copyright 2026 Google LLC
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

"""olmo_mm OLMO_MM_TEXT_NPZ_DIR: prepacked text rows in file order, image rows in scheduled slots.

Also the two options of a second data order: OLMO_MM_TEXT_ROW_PERM_SEED (the same text rows in a seeded order) and
OLMO_MM_IMAGE_SEED (the image mixture's loader seed).

Set PREPACKED_REAL_DIR to a local directory of real step#####.npz files to also check them against the text
team's prepacked reader (``prepacked.convert_rows`` of their SFT port, copied below).
"""

import hashlib
import io
import json
import os
import tempfile
import types
import unittest
from unittest import mock

import jax
import numpy as np
from jax.sharding import Mesh

from maxtext.input_pipeline import olmo_mm_data_processing as mm

L = 64
CONVERT = dict(
    max_target_length=L,
    max_crops_per_seq=2,
    max_pooled_patches_per_seq=3,
    n_patches_per_crop=4,
    patch_dim=5,
    pool_size=4,
    dtype_mm=np.float32,
    reset_positions_on_segment=True,
    padding_input_token_id=-1,
    use_loss_weights=True,
    include_router_token_mask=True,
)


# sha256[:16] of text_row_permutation(34522, 129216): the text order of the v8 seed pair's second run.
PERM_34522_129216_SHA256 = "7afed75aec5006bb"


def reference_convert_rows(z, rows_total, seq_len):
  """The text team's reader (sft_port.patch, src/maxtext/input_pipeline/prepacked.py convert_rows), verbatim logic."""
  input_ids = np.asarray(z["input_ids"]).astype(np.int64)
  label_mask = np.asarray(z["label_mask"]).astype(bool)
  n_rows, _ = input_ids.shape
  if "doc_lens" in z:
    doc_lens = [json.loads(str(s)) for s in z["doc_lens"]]
  else:
    flat, off = np.asarray(z["doc_lens_flat"]), np.asarray(z["doc_lens_offsets"])
    doc_lens = [flat[off[r] : off[r + 1]].tolist() for r in range(n_rows)]
  keys = ("inputs", "inputs_position", "inputs_segmentation", "targets", "targets_position", "targets_segmentation")
  out = {k: np.zeros((rows_total, seq_len), np.int32) for k in keys}
  for r in range(n_rows):
    ids = input_ids[r]
    seg = np.zeros(seq_len, np.int32)
    pos = np.zeros(seq_len, np.int32)
    s = 0
    for k, n in enumerate(doc_lens[r], start=1):
      seg[s : s + n] = k
      pos[s : s + n] = np.arange(n)
      s += n
    trained = np.zeros(seq_len, bool)
    trained[:-1] = label_mask[r, 1:]
    out["inputs"][r] = ids
    out["targets"][r, :-1] = ids[1:]
    out["inputs_segmentation"][r] = seg
    out["inputs_position"][r] = pos
    out["targets_position"][r] = pos
    out["targets_segmentation"][r] = np.where(trained, np.maximum(seg, 1), 0)
  return out


def assert_same_training_signal(test, ours, ref, used):
  """Same tokens, labels, trained positions, positions and document partition on the row's real tokens."""
  sl = slice(0, used)
  np.testing.assert_array_equal(ours["inputs"][sl], ref["inputs"][sl])
  trained = ref["targets_segmentation"] != 0
  np.testing.assert_array_equal(ours["targets_segmentation"] != 0, trained)
  np.testing.assert_array_equal(ours["targets"][trained], ref["targets"][trained])
  np.testing.assert_array_equal(ours["inputs_position"][sl], ref["inputs_position"][sl])
  seg_o, seg_r = ours["inputs_segmentation"][sl], ref["inputs_segmentation"][sl]
  np.testing.assert_array_equal(np.diff(seg_o) != 0, np.diff(seg_r) != 0)
  np.testing.assert_array_equal(ours["loss_weights"], trained.astype(np.float32))
  np.testing.assert_array_equal(ours["router_token_mask"][:used], 1)
  test.assertFalse(ours["router_token_mask"][used:].any())


def synthetic_file(rng, rows, step):
  ids = rng.integers(1, 1000, size=(rows, L)).astype(np.int32)
  mask = np.zeros((rows, L), bool)
  flat, off = [], [0]
  for r in range(rows):
    ids[r, 0] = 10_000 * step + r  # identifies (file, row)
    used = int(rng.integers(L // 2, L + 1))
    lens, s = [], 0
    while s < used:
      n = int(min(used - s, rng.integers(3, 20)))
      lens.append(n)
      mask[r, s + 1 : s + n] = rng.random(n - 1) < 0.7  # never a document's first token
      s += n
    ids[r, used:] = 0
    flat += lens
    off.append(len(flat))
  return {"input_ids": ids, "label_mask": mask, "doc_lens_flat": np.array(flat, np.int32),
          "doc_lens_offsets": np.array(off, np.int32)}


class FakeImageLoader:
  """Rank r's image sequences: 1-row MaxText batches whose first input token is 900000 + 1000 r + k."""

  def __init__(self, rank, consumed):
    self.rank, self.k = rank, consumed

  def __iter__(self):
    return self

  def __next__(self):
    self.k += 1
    batch = {
        "input_ids": np.full((1, L), 7, np.int64),
        "labels": np.full((1, L), 7, np.int64),
        "loss_masks": np.ones((1, L), np.float32),
        "document_ids": np.zeros((1, L), np.int64),
        "images": np.ones((1, 1, 4, 5), np.float32),
        "pooled_patches_idx": np.zeros((1, 1, 4), np.int64),
    }
    batch["input_ids"][0, 0] = 900_000 + 1000 * self.rank + self.k
    return mm.olmo_core_batch_to_maxtext_batch(batch, **CONVERT)


class PrepackedMixedTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    rng = np.random.default_rng(0)
    self.rows = 4
    self.files = {}
    for step in range(1, 31):
      f = synthetic_file(rng, self.rows, step)
      self.files[step] = f
      np.savez(os.path.join(self.tmp.name, f"step{step:05d}.npz"), **f)

  def tearDown(self):
    self.tmp.cleanup()

  def test_schedule(self):
    s = mm.ImageSlotSchedule(16, 9632, 24896)
    self.assertEqual(s.text_rows, 129216)
    flags = [s.is_image(g) for g in range(s.total)]
    self.assertEqual(sum(flags), 24896)
    text = [s.text_index(g) for g in range(s.total) if not flags[g]]
    self.assertEqual(text, list(range(129216)))  # every text row once, in order
    per_row = [sum(flags[r::16]) for r in range(16)]
    self.assertLessEqual(max(per_row) - min(per_row), 0.05 * np.mean(per_row))  # ranks share the image load
    for row, step in ((0, 1), (3, 100), (15, 9633)):
      self.assertEqual(s.image_count_before_step(row, step), sum(flags[row : (step - 1) * 16 : 16]))
    z = mm.ImageSlotSchedule(16, 8076, 0)
    self.assertFalse(any(z.is_image(g) for g in range(z.total)))

  def test_text_rows_match_text_team_reader(self):
    for step in (1, 2, 3):
      f = self.files[step]
      ref = reference_convert_rows(f, self.rows, L)
      for r in range(self.rows):
        used = int(f["doc_lens_flat"][f["doc_lens_offsets"][r] : f["doc_lens_offsets"][r + 1]].sum())
        b = mm.prepacked_row_to_olmo_core_batch(f["input_ids"][r], f["label_mask"][r],
                                                f["doc_lens_flat"][f["doc_lens_offsets"][r]:f["doc_lens_offsets"][r + 1]])
        ours = {k: v[0] for k, v in mm.olmo_core_batch_to_maxtext_batch(b, **CONVERT).items()}
        assert_same_training_signal(self, ours, {k: v[r] for k, v in ref.items()}, used)

  def _loader(self, image_rows, steps, local_rows, next_step=1, **kwargs):
    text = mm.PrepackedTextRows(self.tmp.name)
    return mm._PrepackedMixedHostLoader(  # pylint: disable=protected-access
        local_rows=local_rows, cutoff=self.rows, text=text,
        schedule=mm.ImageSlotSchedule(self.rows, steps, image_rows),
        image_loader_for_rank=FakeImageLoader, next_step=next_step, convert_kwargs=CONVERT, host=0, hash_steps=-1,
        **kwargs)

  def test_text_only_arm_is_the_file_stream(self):
    local_rows = [2, 0, 9, 3]  # row 9 is not trained
    loader = self._loader(0, 30, local_rows)
    for step in range(1, 31):
      batch = next(loader)
      for i, row in enumerate(local_rows):
        if row >= self.rows:
          self.assertFalse(batch["inputs"][i].any())
          self.assertTrue((batch["pooled_patches_idx"][i] == -1).all())
        else:
          self.assertEqual(batch["inputs"][i, 0], 10_000 * step + row)
    with self.assertRaises(StopIteration):
      next(loader)

  def test_image_arm_interleaves_and_resumes(self):
    steps, n_img = 30, 24  # 120 slots: 96 text rows (files 1..24), 24 image rows
    local_rows = [0, 1, 2, 3]
    full = [next(self._loader(n_img, steps, local_rows)) for _ in range(1)]
    loader = self._loader(n_img, steps, local_rows)
    seen_text, seen_img, batches = [], 0, []
    for _ in range(steps):
      b = next(loader)
      batches.append(b)
      for i in range(4):
        tok = int(b["inputs"][i, 0])
        if tok >= 900_000:
          seen_img += 1
        else:
          seen_text.append(tok)
    self.assertEqual(seen_img, n_img)
    expected = [10_000 * (t // 4 + 1) + t % 4 for t in range(96)]
    self.assertEqual(seen_text, expected)
    np.testing.assert_array_equal(full[0]["inputs"], batches[0]["inputs"])
    # Resume at step 11: the same batches as the uninterrupted run, image ranks fast-forwarded.
    resumed = self._loader(n_img, steps, local_rows, next_step=11)
    for k in range(10, steps):
      b = next(resumed)
      for key in b:
        np.testing.assert_array_equal(b[key], batches[k][key])

  def test_rank_loaders_build_concurrently_with_the_same_batches(self):
    """A host's image rank loaders are built in parallel (a resume replays each rank's drawn rows): the build waits on
    all four at once, and the batches equal an uninterrupted run's after a resume."""
    import threading  # pylint: disable=import-outside-toplevel

    steps, n_img, local_rows = 30, 24, [0, 1, 2, 3]
    barrier = threading.Barrier(4, timeout=10)

    class BarrierImageLoader(FakeImageLoader):

      def __init__(self, rank, consumed):
        barrier.wait()  # raises BrokenBarrierError unless all four ranks are being built at once
        super().__init__(rank, consumed)

    def loader(next_step, factory):
      return mm._PrepackedMixedHostLoader(  # pylint: disable=protected-access
          local_rows=local_rows, cutoff=self.rows, text=mm.PrepackedTextRows(self.tmp.name),
          schedule=mm.ImageSlotSchedule(self.rows, steps, n_img), image_loader_for_rank=factory,
          next_step=next_step, convert_kwargs=CONVERT, host=0, hash_steps=-1)

    reference = loader(1, FakeImageLoader)
    batches = [next(reference) for _ in range(steps)]
    for start in (1, 11, 25):
      barrier.reset()
      resumed = loader(start, BarrierImageLoader)
      for k in range(start - 1, steps):
        b = next(resumed)
        for key in b:
          np.testing.assert_array_equal(b[key], batches[k][key])

  def test_text_row_permutation_is_seeded_and_frozen(self):
    # RandomState's stream is frozen across numpy versions: these values must never change, or a resumed run would
    # train a different order than the one it started with.
    self.assertEqual(mm.text_row_permutation(1, 10).tolist(), [2, 9, 6, 4, 0, 3, 1, 7, 8, 5])
    run = mm.text_row_permutation(34522, 129216)  # the seed and row count of the v8 seed pair's second run
    self.assertEqual(run.dtype, np.int64)
    np.testing.assert_array_equal(np.sort(run), np.arange(129216))
    self.assertEqual(hashlib.sha256(run.tobytes()).hexdigest()[:16], PERM_34522_129216_SHA256)
    np.testing.assert_array_equal(run, mm.text_row_permutation(34522, 129216))
    self.assertFalse(np.array_equal(run, mm.text_row_permutation(34521, 129216)))
    for bad in (-1, 2**32):
      with self.assertRaises(ValueError):
        mm.text_row_permutation(bad, 10)

  def test_text_order_option_trains_the_same_rows_in_the_seeded_order(self):
    steps, n_img, local_rows = 30, 24, [0, 1, 2, 3]  # 120 slots: 96 text rows (files 1..24), 24 image rows
    perm = mm.text_row_permutation(7, 96)
    self.assertNotEqual(perm.tolist(), list(range(96)))
    plain = self._loader(n_img, steps, local_rows)
    base = [next(plain) for _ in range(steps)]
    shuffled = self._loader(n_img, steps, local_rows, text_perm=perm)
    batches = [next(shuffled) for _ in range(steps)]
    with self.assertRaises(StopIteration):
      next(shuffled)
    seen_text = []
    for b0, b1 in zip(base, batches):
      for i in range(4):
        tok0, tok1 = int(b0["inputs"][i, 0]), int(b1["inputs"][i, 0])
        self.assertEqual(tok0 >= 900_000, tok1 >= 900_000)  # the image slots do not move
        if tok1 >= 900_000:
          for key in b1:
            np.testing.assert_array_equal(b1[key][i], b0[key][i])  # and hold the same image rows
        else:
          seen_text.append(tok1)
    self.assertEqual(seen_text, [10_000 * (p // 4 + 1) + p % 4 for p in perm.tolist()])  # text slot t reads perm[t]
    self.assertEqual(sorted(seen_text), [10_000 * (t // 4 + 1) + t % 4 for t in range(96)])  # the same rows, once each
    # The identity order is the plain run, field for field.
    identity = self._loader(n_img, steps, local_rows, text_perm=np.arange(96))
    for k in range(steps):
      b = next(identity)
      for key in b:
        np.testing.assert_array_equal(b[key], base[k][key])
    # Resume at step 11: the same batches as the uninterrupted run.
    resumed = self._loader(n_img, steps, local_rows, next_step=11, text_perm=perm)
    for k in range(10, steps):
      b = next(resumed)
      for key in b:
        np.testing.assert_array_equal(b[key], batches[k][key])
    # Two hosts that each build the order from the seed train the rows of the one-host batch (row 9 is not trained).
    host_a = self._loader(n_img, steps, [3, 1], text_perm=mm.text_row_permutation(7, 96))
    host_b = self._loader(n_img, steps, [0, 9, 2], text_perm=mm.text_row_permutation(7, 96))
    for k in range(steps):
      a, b = next(host_a), next(host_b)
      for key in a:
        np.testing.assert_array_equal(a[key], batches[k][key][[3, 1]])
        np.testing.assert_array_equal(b[key][[0, 2]], batches[k][key][[0, 2]])
      self.assertFalse(b["inputs"][1].any())

  def test_text_order_option_rejects_a_wrong_order(self):
    for bad in (np.arange(95), np.zeros(96, np.int64), np.arange(1, 97)):
      with self.assertRaises(ValueError):
        self._loader(24, 30, [0, 1, 2, 3], text_perm=bad)

  def test_row_log_line_is_unchanged_when_the_option_is_off(self):
    perm = mm.text_row_permutation(7, 120)
    p0, p1 = int(perm[0]), int(perm[1])
    with mock.patch.object(mm.max_logging, "log") as log:
      next(self._loader(0, 30, [0, 1]))
      next(self._loader(0, 30, [0, 1], text_perm=perm))
    lines = [c.args[0] for c in log.call_args_list if c.args[0].startswith("SMALLMM-ROWS")]
    self.assertEqual(len(lines), 2)
    self.assertTrue(
        lines[0].startswith("SMALLMM-ROWS step=1 host=0 0:text:0=step00001.npz#0 1:text:1=step00001.npz#1 hash="))
    self.assertTrue(lines[1].startswith(
        f"SMALLMM-ROWS step=1 host=0 0:text:0->{p0}=step{p0 // 4 + 1:05d}.npz#{p0 % 4} "
        f"1:text:1->{p1}=step{p1 // 4 + 1:05d}.npz#{p1 % 4} hash="))

  def _factory(self, env, image_rows=0, config_path=""):
    """``_make_prepacked_mixed_loader`` on a one-device mesh, with the image side stubbed out."""
    config = types.SimpleNamespace(
        steps=30, global_batch_size_to_train_on=self.rows, max_target_length=L, dtype_mm=np.float32,
        olmo_mm_config_path=config_path, olmo_mm_num_workers=0)
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("data", "fsdp"))
    full_env = {"OLMO_MM_TEXT_NPZ_DIR": self.tmp.name, "OLMO_MM_IMAGE_ROWS": str(image_rows)}
    full_env.update(env)
    drop = ("OLMO_MM_TEXT_ROW_PERM_SEED", "OLMO_MM_IMAGE_SEED", "OLMO_MM_SCHEDULE_STEPS", "OLMO_MM_TEXT_ROWS",
            "OLMO_MM_RESUME_STEP_OFFSET", "OLMO_MM_ROW_HASH_STEPS")
    clean = {k: v for k, v in os.environ.items() if k not in drop}
    clean.update(full_env)
    live = mock.Mock(side_effect=lambda **kw: FakeImageLoader(kw["shard_index"], kw["initial_batch_step"]))
    with mock.patch.dict(os.environ, clean, clear=True), \
         mock.patch.object(mm, "_LiveMixtureHostLoader", live), \
         mock.patch.object(mm, "build_olmo_core_mixture_dataset", mock.Mock(return_value=object())), \
         mock.patch.object(mm.max_logging, "log") as log:
      loader = mm._make_prepacked_mixed_loader(  # pylint: disable=protected-access
          config, global_mesh=mesh, global_load=self.rows, resumed_step=0, caps=(2, 3, 4, 5, 4))
      first = next(loader)
    return loader, first, live, [c.args[0] for c in log.call_args_list]

  def test_factory_reads_the_text_order_seed(self):
    off, first_off, _, lines_off = self._factory({})
    self.assertIsNone(off._text_perm)  # pylint: disable=protected-access
    self.assertFalse([l for l in lines_off if l.startswith(("SMALLMM-TEXT-PERM", "SMALLMM-IMAGE-SEED"))])
    self.assertEqual([int(first_off["inputs"][i, 0]) for i in range(4)], [10_000 + r for r in range(4)])
    blank, first_blank, _, _ = self._factory({"OLMO_MM_TEXT_ROW_PERM_SEED": " "})
    self.assertIsNone(blank._text_perm)  # pylint: disable=protected-access
    np.testing.assert_array_equal(first_blank["inputs"], first_off["inputs"])
    on, first_on, _, lines_on = self._factory({"OLMO_MM_TEXT_ROW_PERM_SEED": "7"})
    perm = mm.text_row_permutation(7, 120)  # 30 steps x 4 rows, no image rows
    np.testing.assert_array_equal(on._text_perm, perm)  # pylint: disable=protected-access
    self.assertEqual([int(first_on["inputs"][i, 0]) for i in range(4)],
                     [10_000 * (int(p) // 4 + 1) + int(p) % 4 for p in perm[:4]])
    tag = [l for l in lines_on if l.startswith("SMALLMM-TEXT-PERM")]
    self.assertEqual(len(tag), 1)
    self.assertIn(f"seed=7 rows=120 sha256={hashlib.sha256(perm.tobytes()).hexdigest()[:16]} ", tag[0])
    # The order covers the scheduled run's text rows, not the rows of a shortened gate.
    gate, _, _, _ = self._factory({"OLMO_MM_TEXT_ROW_PERM_SEED": "7", "OLMO_MM_IMAGE_ROWS": "24"},
                                  config_path=self._image_config(34521))
    np.testing.assert_array_equal(gate._text_perm, mm.text_row_permutation(7, 96))  # pylint: disable=protected-access

  def _image_config(self, seed):
    path = os.path.join(self.tmp.name, "images.json")
    with open(path, "w", encoding="utf-8") as fh:
      json.dump({"dataset": {"sources": {"a": {"_CLASS_": "x.ImageSource"}}}, "data_loader": {"seed": seed}}, fh)
    return path

  def test_factory_reads_the_image_seed(self):
    cfg = self._image_config(34521)
    _, first_off, live_off, lines_off = self._factory({"OLMO_MM_IMAGE_ROWS": "24"}, config_path=cfg)
    self.assertTrue(live_off.call_args_list)
    self.assertTrue(all(c.kwargs["seed_offset"] == 0 for c in live_off.call_args_list))  # the config's own seed
    self.assertFalse([l for l in lines_off if l.startswith("SMALLMM-IMAGE-SEED")])
    _, first_on, live_on, lines_on = self._factory(
        {"OLMO_MM_IMAGE_ROWS": "24", "OLMO_MM_IMAGE_SEED": "34522"}, config_path=cfg)
    offsets = {c.kwargs["seed_offset"] for c in live_on.call_args_list}
    self.assertEqual(len(live_on.call_args_list), 4)  # one loader per trained row
    self.assertEqual(len(offsets), 1)
    # build_olmo_core_mixture_loader sets data_loader.seed = seed ^ seed_offset.
    self.assertEqual(34521 ^ offsets.pop(), 34522)
    self.assertEqual(len([l for l in lines_on if l.startswith("SMALLMM-IMAGE-SEED seed=34522 config_seed=34521 ")]), 1)
    np.testing.assert_array_equal(first_on["inputs"], first_off["inputs"])  # the stub's rows do not depend on the seed
    _, _, live_same, _ = self._factory({"OLMO_MM_IMAGE_ROWS": "24", "OLMO_MM_IMAGE_SEED": "34521"}, config_path=cfg)
    self.assertTrue(all(c.kwargs["seed_offset"] == 0 for c in live_same.call_args_list))
    with self.assertRaises(ValueError):
      self._factory({"OLMO_MM_IMAGE_SEED": "34522"})  # no image rows: nothing would read the seed

  def test_loader_applies_the_seed_offset_by_xor(self):
    """``OLMO_MM_IMAGE_SEED`` relies on this line of ``build_olmo_core_mixture_loader``."""
    import inspect  # pylint: disable=import-outside-toplevel

    self.assertIn('dl_dict["seed"] = int(dl_dict.get("seed", 0)) ^ int(seed_offset)',
                  inspect.getsource(mm.build_olmo_core_mixture_loader))

  @unittest.skipUnless(os.environ.get("PREPACKED_REAL_DIR"), "set PREPACKED_REAL_DIR")
  def test_real_files_match_text_team_reader(self):
    root = os.environ["PREPACKED_REAL_DIR"]
    conv = dict(CONVERT, max_target_length=65536)
    for name in sorted(os.listdir(root)):
      if not (name.startswith("step") and name.endswith(".npz")):
        continue
      with open(os.path.join(root, name), "rb") as fh:
        z = dict(np.load(io.BytesIO(fh.read())))
      rows = z["input_ids"].shape[0]
      ref = reference_convert_rows(z, rows, 65536)
      for r in range(rows):
        dl = z["doc_lens_flat"][z["doc_lens_offsets"][r] : z["doc_lens_offsets"][r + 1]]
        b = mm.prepacked_row_to_olmo_core_batch(z["input_ids"][r], z["label_mask"][r], dl)
        ours = {k: v[0] for k, v in mm.olmo_core_batch_to_maxtext_batch(b, **conv).items()}
        assert_same_training_signal(self, ours, {k: v[r] for k, v in ref.items()}, int(dl.sum()))


if __name__ == "__main__":
  unittest.main()
