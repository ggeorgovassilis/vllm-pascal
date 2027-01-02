# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngramConfig and its VllmConfig/EngineArgs wiring.

Ported upstream (`vllm-project/vllm#54371`) support infrastructure for the
Qwen4 model port.
"""

import dataclasses
from types import SimpleNamespace

import pytest

from vllm.config import EngramConfig
from vllm.config.engram import is_ple_engram_model, model_has_engram_layers
from vllm.config.vllm import VllmConfig
from vllm.engine.arg_utils import EngineArgs, get_kwargs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _model_config(
    architecture: str,
    ple_layer_ids: list[int] | None = None,
    engram_layer_ids: list[int] | None = None,
):
    hf_text_config = SimpleNamespace(
        ple_layer_ids=ple_layer_ids,
        engram_layer_ids=engram_layer_ids,
    )
    return SimpleNamespace(
        architecture=architecture,
        hf_text_config=hf_text_config,
    )


def _qwen4_model_config():
    return _model_config("Qwen4ExpForCausalLM", ple_layer_ids=[2, 5])


class _FakePlatform:
    def __init__(self, cuda: bool, xpu: bool):
        self._cuda = cuda
        self._xpu = xpu

    def is_cuda(self) -> bool:
        return self._cuda

    def is_xpu(self) -> bool:
        return self._xpu


def test_engram_config_defaults():
    config = EngramConfig()
    assert config.cpu_offload is True
    assert config.disk_offload is False
    assert config.use_thp is False


def test_use_thp_requires_cpu_offload():
    with pytest.raises(ValueError, match="use_thp requires cpu_offload=True"):
        EngramConfig(cpu_offload=False, use_thp=True)
    config = EngramConfig(cpu_offload=False, use_thp=False)
    assert config.cpu_offload is False
    assert config.use_thp is False


def test_engram_helpers():
    assert model_has_engram_layers(None) is False
    assert is_ple_engram_model(None) is False
    assert model_has_engram_layers(_qwen4_model_config()) is True
    assert is_ple_engram_model(_qwen4_model_config()) is True
    assert (
        model_has_engram_layers(
            _model_config("Qwen4ExpForCausalLM", ple_layer_ids=[])
        )
        is False
    )
    assert model_has_engram_layers(_model_config("LlamaForCausalLM")) is False
    deepseek = _model_config("DeepseekV41ForCausalLM", engram_layer_ids=[1])
    assert model_has_engram_layers(deepseek) is True
    assert is_ple_engram_model(deepseek) is False


def test_verify_model_config_rejects_unsupported_models():
    config = EngramConfig()
    with pytest.raises(ValueError, match="requires a model with supported Engram"):
        config.verify_model_config(None)
    with pytest.raises(ValueError, match="requires a model with supported Engram"):
        config.verify_model_config(_model_config("LlamaForCausalLM"))
    with pytest.raises(ValueError, match="requires a model with supported Engram"):
        config.verify_model_config(
            _model_config("Qwen4ExpForCausalLM", ple_layer_ids=[])
        )


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ],
)
def test_verify_model_config_accepts_qwen4(architecture):
    EngramConfig().verify_model_config(
        _model_config(architecture, ple_layer_ids=[0, 3])
    )


def test_disk_offload_requires_qwen4_on_cuda_or_xpu(monkeypatch):
    config = EngramConfig(disk_offload=True)

    # Non-Qwen4 architectures are rejected regardless of platform.
    with pytest.raises(
        ValueError, match="disk_offload requires a Qwen4Exp model on CUDA or XPU"
    ):
        config.verify_model_config(
            _model_config("DeepseekV41ForCausalLM", engram_layer_ids=[1])
        )

    monkeypatch.setattr(
        "vllm.platforms._current_platform", _FakePlatform(cuda=False, xpu=False)
    )
    with pytest.raises(
        ValueError, match="disk_offload requires a Qwen4Exp model on CUDA or XPU"
    ):
        config.verify_model_config(_qwen4_model_config())

    monkeypatch.setattr(
        "vllm.platforms._current_platform", _FakePlatform(cuda=True, xpu=False)
    )
    config.verify_model_config(_qwen4_model_config())

    monkeypatch.setattr(
        "vllm.platforms._current_platform", _FakePlatform(cuda=False, xpu=True)
    )
    config.verify_model_config(_qwen4_model_config())


def test_verify_parallel_config_rejects_elastic_ep():
    config = EngramConfig(disk_offload=True)
    with pytest.raises(
        ValueError, match="disk_offload is not supported with elastic EP"
    ):
        config.verify_parallel_config(SimpleNamespace(enable_elastic_ep=True))
    config.verify_parallel_config(SimpleNamespace(enable_elastic_ep=False))

    EngramConfig().verify_parallel_config(SimpleNamespace(enable_elastic_ep=True))


def test_engram_config_compute_hash():
    default = EngramConfig()
    assert default.compute_hash() == EngramConfig().compute_hash()
    assert len(default.compute_hash()) == 64
    assert default.compute_hash() != EngramConfig(cpu_offload=False).compute_hash()
    assert default.compute_hash() != EngramConfig(disk_offload=True).compute_hash()
    assert default.compute_hash() != EngramConfig(use_thp=True).compute_hash()


def test_vllm_config_engram_field_defaults_to_none():
    fields = {field.name: field for field in dataclasses.fields(VllmConfig)}
    assert "engram_config" in fields
    assert fields["engram_config"].default is None


class _FakeVllmConfig:
    def __init__(
        self,
        model_config,
        engram_config=None,
        enable_elastic_ep: bool = False,
    ):
        self.model_config = model_config
        self.speculative_config = None
        self.parallel_config = SimpleNamespace(enable_elastic_ep=enable_elastic_ep)
        self.engram_config = engram_config


def test_resolve_engram_config_creates_default_for_qwen4():
    fake = _FakeVllmConfig(_qwen4_model_config())
    VllmConfig._resolve_and_verify_engram_config(fake)
    assert isinstance(fake.engram_config, EngramConfig)
    assert fake.engram_config.cpu_offload is True


def test_resolve_engram_config_skips_unsupported_model():
    fake = _FakeVllmConfig(_model_config("LlamaForCausalLM"))
    VllmConfig._resolve_and_verify_engram_config(fake)
    assert fake.engram_config is None


def test_resolve_engram_config_verifies_explicit_config():
    fake = _FakeVllmConfig(
        _model_config("LlamaForCausalLM"),
        engram_config=EngramConfig(disk_offload=True),
    )
    with pytest.raises(ValueError, match="requires a model with supported Engram"):
        VllmConfig._resolve_and_verify_engram_config(fake)


def test_vllm_config_compute_hash_includes_engram_config():
    def _fake(engram_config):
        return SimpleNamespace(
            model_config=None,
            compilation_config=None,
            cache_config=None,
            parallel_config=None,
            scheduler_config=None,
            device_config=None,
            load_config=None,
            offload_config=None,
            attention_config=None,
            engram_config=engram_config,
            lora_config=None,
            speculative_config=None,
            structured_outputs_config=None,
            profiler_config=None,
            observability_config=SimpleNamespace(compute_hash=lambda: "obs"),
            quant_config=None,
            kv_transfer_config=None,
            ec_transfer_config=None,
            additional_config={},
        )

    hash_none = VllmConfig.compute_hash(_fake(None))
    hash_default = VllmConfig.compute_hash(_fake(EngramConfig()))
    hash_other = VllmConfig.compute_hash(_fake(EngramConfig(cpu_offload=False)))
    assert hash_none == VllmConfig.compute_hash(_fake(None))
    assert len(hash_none) == 10
    assert hash_default != hash_none
    assert hash_other != hash_default


def test_get_kwargs_includes_engram_config():
    kwargs = get_kwargs(VllmConfig)
    assert "engram_config" in kwargs
    assert kwargs["engram_config"]["default"] is None
    assert callable(kwargs["engram_config"]["type"])


def test_cli_engram_config_default():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args([])
    assert args.engram_config is None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.engram_config is None


def test_cli_engram_config_json():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        ["--engram-config", '{"cpu_offload": false, "disk_offload": true}']
    )
    assert isinstance(args.engram_config, EngramConfig)
    assert args.engram_config.cpu_offload is False
    assert args.engram_config.disk_offload is True
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.engram_config == EngramConfig(
        cpu_offload=False, disk_offload=True
    )


def test_engine_args_converts_engram_config_dict():
    engine_args = EngineArgs(model="dummy", engram_config={"cpu_offload": False})
    assert isinstance(engine_args.engram_config, EngramConfig)
    assert engine_args.engram_config.cpu_offload is False
