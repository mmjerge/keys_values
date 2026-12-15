# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math

import pytest
import torch

pytest.importorskip("transformers")
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.llama import LlamaConfig
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

from litgpt.scripts.convert_hf_checkpoint import copy_weights_qwen_3

from keys_values.config import Config
from keys_values.finetune.args import RoPEArgs
from keys_values.model import GPT
from keys_values.pos_encoding import (
    AdjustedPositionEncoding,
    DynamicYaRNPositionEncoding,
    LinearPositionEncoding,
    StaticYaRNPositionEncoding,
    position_encoding_factory,
)
from keys_values.rope_utils import get_cos_sin_for_rope


def yarn_scaling(factor):
    return {
        "rope_type": "yarn",
        "factor": factor,
        "original_max_position_embeddings": 32768,
    }


def static_yarn(config, factor):
    return position_encoding_factory(
        config, yarn_variant="static", factor=factor, original_max_seq_len=32768
    )


def hf_qwen3_config(config, **kwargs):
    return Qwen3Config(
        vocab_size=config.padded_vocab_size,
        hidden_size=config.n_embd,
        head_dim=config.head_size,
        num_attention_heads=config.n_head,
        num_key_value_heads=config.n_query_groups,
        num_hidden_layers=config.n_layer,
        intermediate_size=config.intermediate_size,
        max_position_embeddings=config.block_size,
        rms_norm_eps=config.norm_eps,
        rope_theta=config.rope_base,
        tie_word_embeddings=False,
        **kwargs,
    )


def assert_inv_freq(pe, inv_freq, attention_factor):
    """Recovers inv_freq and cos/sin scale from the encoding at position 1."""
    cos, sin = get_cos_sin_for_rope(
        torch.tensor([1]),
        n_elem=pe.n_elem,
        base=pe.rope_base,
        extra_config=pe._cos_sin_extra_config(),
    )
    half = pe.n_elem // 2
    theta = torch.atan2(sin[0, :half], cos[0, :half])
    torch.testing.assert_close(theta, inv_freq.float(), rtol=1e-6, atol=0)
    scale = torch.hypot(cos[0], sin[0])
    torch.testing.assert_close(
        scale, torch.full_like(scale, attention_factor), rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("factor", [4.0, 2.0])
def test_static_yarn_inv_freq_vs_hf(factor):
    config = Config.from_name("Qwen3-0.6B")
    hf_config = hf_qwen3_config(config, rope_scaling=yarn_scaling(factor))
    inv_freq, attention_factor = ROPE_INIT_FUNCTIONS["yarn"](hf_config, "cpu")
    pe = static_yarn(config, factor)
    assert isinstance(pe, StaticYaRNPositionEncoding)
    for width in (4096, 70000):
        pe.set_context_width(width)
        assert_inv_freq(pe, inv_freq, attention_factor)
        assert pe.sdpa_scale_factor() == 1 / math.sqrt(config.head_size)


@torch.inference_mode()
@pytest.mark.parametrize("factor", [4.0, 2.0])
def test_static_yarn_logits_vs_hf(factor):
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    config = Config.from_name(
        "Qwen3-0.6B",
        n_layer=2,
        n_head=2,
        n_query_groups=1,
        n_embd=64,
        intermediate_size=86,
        padded_vocab_size=1024,
        vocab_size=1024,
    )
    hf_config = hf_qwen3_config(config, rope_scaling=yarn_scaling(factor))
    hf_config._attn_implementation = "eager"
    theirs = Qwen3ForCausalLM(hf_config).eval()
    state_dict = {}
    copy_weights_qwen_3(config, {}, state_dict, theirs.state_dict())
    ours = GPT(config, pos_encoding=static_yarn(config, factor)).eval()
    ours.load_state_dict(state_dict)
    x = torch.randint(0, config.padded_vocab_size, (1, 256))
    theirs_y = theirs(x).logits
    ours_y = {}
    for width in (4096, 70000):
        ours.set_max_seq_length(width)
        ours_y[width] = ours(x)
        torch.testing.assert_close(ours_y[width], theirs_y)
    # Static YaRN does not depend on the context width
    assert torch.equal(ours_y[4096], ours_y[70000])


def test_llama3_default_is_adjusted_vs_hf():
    config = Config.from_name("Llama-3.1-8B")
    ra = config.rope_adjustments
    hf_config = LlamaConfig(
        rope_theta=config.rope_base,
        hidden_size=config.n_embd,
        num_attention_heads=config.n_head,
        head_dim=config.head_size,
        max_position_embeddings=config.block_size,
        rope_scaling={
            "rope_type": "llama3",
            "factor": ra["factor"],
            "low_freq_factor": ra["low_freq_factor"],
            "high_freq_factor": ra["high_freq_factor"],
            "original_max_position_embeddings": ra["original_max_seq_len"],
        },
    )
    inv_freq, attention_factor = ROPE_INIT_FUNCTIONS["llama3"](hf_config, "cpu")
    pe = position_encoding_factory(config)
    assert type(pe) is AdjustedPositionEncoding
    assert_inv_freq(pe, inv_freq, attention_factor)


QWEN, LLAMA, OMS = "Qwen3-0.6B", "Llama-3.1-8B", "original_max_seq_len"


@pytest.mark.parametrize(
    "name, kwargs, cls, factor, train_width",
    [
        (QWEN, {}, LinearPositionEncoding, None, 40960),
        (QWEN, {"factor": 4.0}, LinearPositionEncoding, 4.0, 40960),
        (QWEN, {"factor": 4.0, OMS: 32768}, AdjustedPositionEncoding, 4.0, 32768),
        (LLAMA, {}, AdjustedPositionEncoding, 8.0, 8192),
        (LLAMA, {"factor": 4.0}, AdjustedPositionEncoding, 4.0, 8192),
        (LLAMA, {OMS: 16384}, AdjustedPositionEncoding, 8.0, 16384),
        (QWEN, {"yarn_variant": "dynamic"}, DynamicYaRNPositionEncoding, None, 40960),
        (
            QWEN,
            {"yarn_variant": "static", "factor": 4.0, OMS: 32768},
            StaticYaRNPositionEncoding,
            4.0,
            None,
        ),
    ],
)
def test_factory_routing(name, kwargs, cls, factor, train_width):
    config = Config.from_name(name)
    for pe in (
        position_encoding_factory(config, **kwargs),
        position_encoding_factory(config, **RoPEArgs(**kwargs).kwargs_for_factory()),
    ):
        assert type(pe) is cls
        assert pe._fixed_factor == factor
        if train_width is not None:
            assert pe.train_context_width == train_width


@pytest.mark.parametrize(
    "kwargs",
    [{"yarn_variant": "static"}, {OMS: 32768}],
)
def test_factory_requires_factor(kwargs):
    with pytest.raises(ValueError, match="factor"):
        position_encoding_factory(Config.from_name(QWEN), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"yarn_variant": "foo"},
        {"factor": -1.0},
        {"yarn_beta_fast": 32.0},
        {"static_yarn_truncate": False},
        {"yarn_variant": "dynamic", "factor": 4.0},
        {"yarn_variant": "dynamic", "static_yarn_mscale": 1.0},
    ],
)
def test_rope_args_validation(kwargs):
    with pytest.raises(ValueError):
        RoPEArgs(**kwargs)
