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
"""
RoPE in the RL drivers: `--rope-*` flags -> `RoPEArgs` ->
`get_mha_and_cache_kwargs`, and `check_rl_rope`.
"""

import argparse

import pytest
import torch

from keys_values.config import Config
from keys_values.finetune.args import KVCacheArgs, RoPEArgs, SDPAArgs
from keys_values.finetune.longcontext_full import get_mha_and_cache_kwargs
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.model import GPT
from keys_values.pos_encoding import (
    LinearPositionEncoding,
    StaticYaRNPositionEncoding,
)
from keys_values.rl.grpo.attention import (
    add_rope_arguments,
    check_rl_rope,
    rope_args_from_cli,
)

CACHE_LENGTH = 64
STATIC = ["--rope-yarn-variant", "static", "--rope-factor", "2"]
STATIC += ["--rope-original-max-seq-len", "32768"]


def _tiny_qwen3_config() -> Config:
    return Config.from_name(
        "Qwen3-0.6B",
        n_layer=2,
        n_head=4,
        n_query_groups=2,
        n_embd=64,
        head_size=16,
        intermediate_size=64,
        vocab_size=128,
        padded_vocab_size=128,
    )


def _rope(argv) -> RoPEArgs:
    p = argparse.ArgumentParser()
    add_rope_arguments(p)
    return rope_args_from_cli(p.parse_args(argv))


def _model(config, rope):
    kv_cache = KVCacheArgs(
        name="dense-default", cache_length=CACHE_LENGTH, chunk_size=8, cache_kwargs={}
    )
    sdpa = SDPAArgs(flex_attention=False, flashinfer_attention=False)
    mha_kwargs = get_mha_and_cache_kwargs(
        attention_forward_temp_size_gb=None,
        config=config,
        kv_cache=kv_cache,
        sdpa=sdpa,
        rope=rope,
        devices=1,
    )
    torch.manual_seed(0)
    with torch.device("cpu"):
        gpt_model = GPT(config, **mha_kwargs)
        gpt_model.apply(gpt_model._init_weights)
    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name="dense-default",
            max_batch_size=1,
            cache_length=CACHE_LENGTH,
            dtype=torch.float32,
            cache_kwargs=kv_cache.cache_kwargs,
        )
    )
    return gpt_model


@pytest.mark.parametrize(
    "argv, cls",
    [([], LinearPositionEncoding), (STATIC, StaticYaRNPositionEncoding)],
)
def test_encoding_shared_by_model_and_caches(argv, cls):
    gpt_model = _model(_tiny_qwen3_config(), _rope(argv))
    pos_encoding = gpt_model.mha.pos_encoding
    assert type(pos_encoding) is cls
    for kv_cache in gpt_model.get_kv_caches():
        assert kv_cache.mha.pos_encoding is pos_encoding


def test_static_logits_same_at_rollout_and_gradient_width():
    torch.set_default_dtype(torch.float32)
    config = _tiny_qwen3_config()
    gpt_model = _model(config, _rope(STATIC))
    torch.manual_seed(1)
    idx = torch.randint(0, config.vocab_size, (1, 12))
    outs = []
    with torch.no_grad():
        for width in (4096, 70000):
            gpt_model.set_max_seq_length(width)
            gpt_model.reset()
            outs.append(gpt_model(idx))
    assert torch.equal(outs[0], outs[1])


def test_check_rl_rope():
    config = _tiny_qwen3_config()
    assert config.block_size == 40960 and config.rope_adjustments is None
    check_rl_rope(config, _rope([]), 40960)
    check_rl_rope(config, _rope(STATIC), 70000)
    with pytest.raises(ValueError, match="--rope-yarn-variant static"):
        check_rl_rope(config, _rope([]), 40961)
    with pytest.raises(ValueError, match="dynamic"):
        check_rl_rope(config, RoPEArgs(yarn_variant="dynamic"), 1024)
    with pytest.raises(SystemExit):
        _rope(["--rope-yarn-variant", "dynamic"])
