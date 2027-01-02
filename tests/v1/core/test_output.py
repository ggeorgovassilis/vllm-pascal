# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import pickle
from array import array

import torch

from vllm.v1.core.sched.output import NewRequestData


def _create_new_requests_data(prompt_embeds: torch.Tensor | None) -> NewRequestData:
    return NewRequestData(
        req_id="test_req",
        prompt_token_ids=None,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        packed_block_ids=(array("i"),),
        num_computed_tokens=0,
        lora_request=None,
        prompt_embeds=prompt_embeds,
    )


def test_repr_with_none() -> None:
    """Test repr when prompt_embeds is None."""
    new_requests_data = _create_new_requests_data(None)

    assert "prompt_embeds_shape=None" in repr(new_requests_data)
    assert "prompt_embeds_shape=None" in new_requests_data.anon_repr()


def test_repr_with_multi_element_tensor() -> None:
    """Test repr when prompt_embeds is a multi-element tensor."""
    prompt_embeds = torch.randn(10, 768)
    new_requests_data = _create_new_requests_data(prompt_embeds)

    assert "prompt_embeds_shape=torch.Size([10, 768])" in repr(new_requests_data)
    assert "prompt_embeds_shape=torch.Size([10, 768])" in new_requests_data.anon_repr()


def test_new_request_block_id_lists_stay_local() -> None:
    """Connectors read the block IDs as lists, which must not then be sent to the
    workers along with the packed ones."""
    new = _create_new_requests_data(None)
    new.packed_block_ids = (array("i", [3, 1]), array("i"))
    state = new.__getstate__()
    assert new.block_ids == ([3, 1], [])
    assert new.__getstate__() == state
    assert "_block_id_lists" not in state
    assert copy.deepcopy(new).block_ids == new.block_ids


def test_new_request_block_ids_round_trip() -> None:
    """Packing survives pickle (scheduler -> worker) and exposes lists on access."""
    new = _create_new_requests_data(None)
    new.packed_block_ids = (array("i", [5, 2, 7]), array("i"))
    restored = pickle.loads(pickle.dumps(new))
    assert restored.packed_block_ids == new.packed_block_ids
    assert all(isinstance(group, array) for group in restored.packed_block_ids)
    assert restored.packed_block_ids[0].typecode == "i"
    assert restored.block_ids == ([5, 2, 7], [])
