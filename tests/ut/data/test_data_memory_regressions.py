# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Regression tests for bounded dataset preparation allocations."""

import base64
import io
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.random import RandomState
from PIL import Image
import pytest
import torch

from hyper_parallel.data.batching.runtime_input import AttentionRuntime
from hyper_parallel.data.offline import helpers
from hyper_parallel.data.omni.omni_transform import AutoProcessorTransform
from hyper_parallel.data.online.mapping import _OnlineBlendedMappingDataset
from hyper_parallel.models.deepseek_v41.adapter.data.image_processor import load_image, load_image_bytes


@pytest.mark.parametrize("build", [helpers.build_sample_index_int32, helpers.build_sample_index_int64])
def test_native_document_id_validation_follows_strides(build):
    """Both output dtypes validate the same logical IDs that sampling reads."""
    lengths = np.array([4, 6, 8], dtype=np.int32)
    for view in (np.array([0, -1, 1, -1, 2], dtype=np.int32)[::2],
                 np.array([0, 1, 2], dtype=np.int32)[::-1]):
        np.testing.assert_array_equal(
            build(lengths, view, 3, 1, 18, True, False),
            build(lengths, view.copy(), 3, 1, 18, True, False),
        )
    bad = np.array([0, 1, 9, 2], dtype=np.int32)[::2]
    with pytest.raises(ValueError, match="Document ID"):
        build(lengths, bad, 3, 1, 12, True, False)


@pytest.mark.parametrize("shuffle", [False, True])
def test_online_sample_indices_own_only_requested_entries(shuffle):
    """Trimming the allocation preserves both permutation and RNG order."""
    source_ids = np.array([1, 2, 2], dtype=np.int64)
    dataset = SimpleNamespace(source_index=source_ids, source_datasets=[None] * 3)
    lengths = [12, 10_000, 1]
    actual = _OnlineBlendedMappingDataset._build_source_shuffle_indices(dataset, lengths, 42, shuffle)
    rng = RandomState(42)
    for result, count, size in zip(actual, [0, 1, 2], lengths):
        expected = np.tile(np.arange(size, dtype=np.int64), (count + size - 1) // size)
        if shuffle:
            rng.shuffle(expected)
        np.testing.assert_array_equal(result, expected[:count])
        owner = result
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        assert owner.nbytes == count * result.itemsize


def test_oversize_omni_input_skips_prompt_encoding():
    """Reject an oversized full input before processing the prompt again."""
    processor = SimpleNamespace(apply_chat_template=lambda *_args, **_kw: {"input_ids": torch.ones((1, 8))})
    transform = AutoProcessorTransform(max_seq_len=4, processor=processor)
    with patch.object(processor, "apply_chat_template", wraps=processor.apply_chat_template) as encode:
        with pytest.raises(ValueError, match="exceeds max_seq_len"):
            transform.encode_sample({"messages": [
                {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
            ]})
        encode.assert_called_once()


def test_dense_mask_budget_and_sliding_window_match_reference():
    """Enforce the combined footprint and preserve the SWA mask semantics."""
    args = {
        "cu_seq_lens": torch.tensor([0, 3, 4]),
        "micro_batch_size": 1,
        "seq_length": 4,
        "device": torch.device("cpu"),
    }
    settings = {"mode": "dense", "create_mask": True, "reset_mask": True, "sliding_window": 1}
    runtime = AttentionRuntime(**settings)
    with patch("hyper_parallel.data.batching.runtime_input._DENSE_MASK_MAX_BYTES", 31), \
         patch("torch.ones", side_effect=AssertionError("allocated before checking budget")):
        with pytest.raises(ValueError, match="need 32 bytes"):
            runtime._build_dense_attention_masks(**args)
    with patch("hyper_parallel.data.batching.runtime_input._DENSE_MASK_MAX_BYTES", 32):
        mask, swa = runtime._build_dense_attention_masks(**args)
    positions = torch.arange(4)
    expected = torch.ones((4, 4), dtype=torch.bool).tril()
    expected[3, :3] = False
    torch.testing.assert_close(mask[0, 0], expected)
    torch.testing.assert_close(swa[0, 0], expected & (positions[:, None] - positions[None, :] <= 1))


def test_image_byte_budget_applies_before_unbounded_reads(tmp_path):
    """Every source respects the same limit and HTTP reads at most limit plus one."""
    data = b"abcd"
    encoded = base64.b64encode(data).decode()
    path = tmp_path / "example.png"
    path.write_bytes(data)
    budget = "hyper_parallel.models.deepseek_v41.adapter.data.image_processor._IMAGE_MAX_BYTES"
    for record in ({"data": data}, {"data": encoded}, {"source": {"data": encoded}},
                   {"url": "data:image/png;base64," + encoded}, {"source": {"url": str(path)}}):
        with patch(budget, 4):
            assert load_image_bytes(record) == data
        with patch(budget, 3), pytest.raises(ValueError, match="budget"):
            load_image_bytes(record)

    with patch(budget, 3), patch("hyper_parallel.models.deepseek_v41.adapter.data.image_processor.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.read.return_value = data
        with pytest.raises(ValueError, match="budget"):
            load_image_bytes({"url": "https://example.com/image.png"})
        response.read.assert_called_once_with(4)


def test_source_pixel_budget_is_checked_before_rgb_decode():
    """An image that exceeds the source budget never reaches RGB conversion."""
    payload = io.BytesIO()
    Image.new("RGB", (8, 8)).save(payload, format="PNG")
    args = SimpleNamespace(vision_patch_size=2)
    with patch("hyper_parallel.models.deepseek_v41.adapter.data.image_processor._IMAGE_MAX_PIXELS", 63), \
         patch.object(Image.Image, "convert", side_effect=AssertionError("RGB conversion started")):
        with pytest.raises(ValueError, match="63-pixel budget"):
            load_image({"data": payload.getvalue()}, args)
