# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
# ruff: noqa: F401


import dataclasses
import enum
import os
from pathlib import Path
from pprint import pprint

import tvm_ffi
from tvm_ffi import Shape

import tvm
import tvm_tirx
from tvm import relax, te
from tvm.relax import register_pipeline
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import Tensor, op
from tvm.relax.frontend.nn.llm.kv_cache import PagedKVCache, TIRPagedKVCache
from tvm.s_tir import dlight
from tvm_tirx import tirx


@dataclasses.dataclass
class LlamaConfig:
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_attention_heads: int = 32
    num_hidden_layers: int = 22
    rms_norm_eps: float = 1e-05
    vocab_size: int = 32000
    rope_theta: int = 10000
    context_window_size: int = 2048
    prefill_chunk_size: int = 2048
    num_key_value_heads: int = 4
    head_dim: int = 64


dev = tvm_tirx.cuda(0)
target = (tvm_tirx.target.Target.from_device(dev) if dev.exist
          else tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"}))


class RopeMode(enum.IntEnum):
    """The RoPE mode of the Paged KV cache.
    If it is none, the KV cache will not apply RoPE to q and k.
    If it is normal, RoPE will be applied to k before adding k to cache.
    Otherwise, RoPE will be applied to q/k in attention kernel on-the-fly.
    """

    NONE = 0
    NORMAL = 1
    INLINE = 2


class LlamaFFN(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.gate_up_proj = nn.Linear(
            in_features=config.hidden_size,
            out_features=2 * config.intermediate_size,
            bias=False,
        )
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor):
        concat_x1_x2 = self.gate_up_proj(x)
        x1, x2 = op.split(concat_x1_x2, 2, axis=-1)
        return self.down_proj(op.silu(x1) * x2)


class LlamaAttention(nn.Module):
    def __init__(self, config: LlamaConfig):
        self.head_dim = config.head_dim
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads

        self.qkv_proj = nn.Linear(
            in_features=config.hidden_size,
            out_features=(self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, hidden_states: Tensor, paged_kv_cache: PagedKVCache, layer_id: int):
        d, h_q, h_kv = self.head_dim, self.num_q_heads, self.num_kv_heads
        b, s, _ = hidden_states.shape

        qkv = self.qkv_proj(hidden_states)
        qkv = op.reshape(qkv, (b, s, h_q + h_kv + h_kv, d))

        output = op.reshape(
            paged_kv_cache.attention_with_fused_qkv(
                layer_id, qkv, self.num_q_heads, sm_scale=self.head_dim**-0.5
            ),
            (b, s, h_q * d),
        )

        return self.o_proj(output)


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig):
        rms_norm_eps = config.rms_norm_eps
        self.self_attn = LlamaAttention(config)
        self.mlp = LlamaFFN(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, -1, rms_norm_eps, bias=False)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, -1, rms_norm_eps, bias=False)

    def forward(self, hidden_states: Tensor, paged_kv_cache: PagedKVCache, layer_id: int):
        hidden_states += self.self_attn(
            self.input_layernorm(hidden_states), paged_kv_cache, layer_id
        )
        hidden_states += self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class LlamaModel(nn.Module):
    def __init__(self, config: LlamaConfig):
        assert config.hidden_size % config.num_attention_heads == 0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = nn.RMSNorm(config.hidden_size, -1, config.rms_norm_eps, bias=False)

    def forward(self, input_embed: Tensor, paged_kv_cache: PagedKVCache):
        hidden_states = input_embed
        for layer_id, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, paged_kv_cache, layer_id)
        hidden_states = self.norm(hidden_states)
        return hidden_states


class LlamaForCausalLM(nn.Module):
    def __init__(self, config: LlamaConfig):
        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.num_hidden_layers = config.num_hidden_layers
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.rope_theta = config.rope_theta
        self.dtype = "float32"

    def to(self, dtype: str | None = None):
        super().to(dtype=dtype)
        if dtype is not None:
            self.dtype = dtype

    def embed(self, input_ids: Tensor):
        return self.model.embed_tokens(input_ids)

    def get_logits(self, hidden_states: Tensor):
        logits = self.lm_head(hidden_states)
        if logits.dtype != "float32":
            logits = logits.astype("float32")
        return logits

    def prefill(self, input_embed: Tensor, paged_kv_cache: PagedKVCache):
        def _index(x: te.Tensor):
            b, s, d = x.shape
            return te.compute((b, 1, d), lambda i, _, k: x[i, s - 1, k], name="index")

        hidden_states = self.model(input_embed, paged_kv_cache)
        hidden_states = op.tensor_expr_op(_index, name_hint="index", args=[hidden_states])
        logits = self.get_logits(hidden_states)
        return logits, paged_kv_cache

    def decode(self, input_embed: Tensor, paged_kv_cache: PagedKVCache):
        hidden_states = self.model(input_embed, paged_kv_cache)
        logits = self.get_logits(hidden_states)
        return logits, paged_kv_cache

    def create_tir_paged_kv_cache(
        self,
        max_batch_size: tirx.Var,
        max_total_seq_len: tirx.Var,
        prefill_chunk_size: tirx.Var,
        page_size: tirx.Var,
    ) -> PagedKVCache:
        return TIRPagedKVCache(
            attn_kind="mha",
            max_batch_size=max_batch_size,
            max_total_seq_len=max_total_seq_len,
            prefill_chunk_size=prefill_chunk_size,
            page_size=page_size,
            support_sliding_window=0,
            layer_partition=relax.ShapeExpr([0, self.num_hidden_layers]),
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            mla_original_qk_head_dim=0,
            mla_original_v_head_dim=0,
            rope_mode=RopeMode.NORMAL,
            rope_scale=1,
            rope_theta=self.rope_theta,
            rope_scaling={},
            rope_ext_factors=tvm_tirx.ir.IntImm("int64", 0),
            rotary_dim=self.head_dim,
            dtype=self.dtype,
            target=target,
            enable_disaggregation=False,
        )

    def get_default_spec(self):
        mod_spec = {
            "embed": {
                "input_ids": nn.spec.Tensor(["seq_len"], "int32"),
                "$": {
                    "param_mode": "packed",
                    "effect_mode": "none",
                },
            },
            "prefill": {
                "input_embed": nn.spec.Tensor([1, "seq_len", self.hidden_size], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "$": {
                    "param_mode": "packed",
                    "effect_mode": "none",
                },
            },
            "decode": {
                "input_embed": nn.spec.Tensor([1, 1, self.hidden_size], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "$": {
                    "param_mode": "packed",
                    "effect_mode": "none",
                },
            },
            "create_tir_paged_kv_cache": {
                "max_batch_size": int,
                "max_total_seq_len": int,
                "prefill_chunk_size": int,
                "page_size": int,
                "$": {
                    "param_mode": "none",
                    "effect_mode": "none",
                },
            },
        }
        return nn.spec.ModuleSpec.from_raw(mod_spec, self)


model_config = LlamaConfig()
model = LlamaForCausalLM(model_config)
model.to("float16")
mod, named_params = model.export_tvm(spec=model.get_default_spec())
prefill_str = mod["prefill"].script()
print(*prefill_str.split("\n")[3:20], sep="\n")
print("        ...")

print("\nParameters:")
pprint(named_params[:5])


@register_pipeline("opt_llm")
def _pipeline(
    target: tvm_tirx.target.Target,
    ext_mods: list[nn.ExternModule] | None = None,
):
    ext_mods = ext_mods or []

    @tvm_tirx.ir.transform.module_pass(opt_level=0)
    def _pipeline(
        mod: tvm_tirx.ir.IRModule, _ctx: tvm_tirx.ir.transform.PassContext
    ) -> tvm_tirx.ir.IRModule:
        seq = tvm_tirx.ir.transform.Sequential(
            [


                relax.transform.FuseTransposeMatmul(),

                relax.transform.LegalizeOps(target=target),
                relax.transform.AnnotateTIROpPattern(),
                relax.transform.FoldConstant(),
                relax.transform.FuseOps(),
                relax.transform.FuseTIR(),

                relax.transform.DeadCodeElimination(),

                dlight.ApplyDefaultSchedule(
                    dlight.gpu.Matmul(),
                    dlight.gpu.GEMV(),
                    dlight.gpu.Reduction(),
                    dlight.gpu.GeneralReduction(),
                    dlight.gpu.Fallback(),
                    target=target,
                ),

                relax.transform.RewriteDataflowReshape(),
                relax.transform.ToNonDataflow(),
                relax.transform.RemovePurityChecking(),
                relax.transform.CallTIRRewrite(),
                relax.transform.StaticPlanBlockMemory(),
                relax.transform.RewriteCUDAGraph(),
                relax.transform.LowerAllocTensor(),
                relax.transform.KillAfterLastUse(),
                relax.transform.LowerRuntimeBuiltin(),
                relax.transform.VMShapeLower(),
                relax.transform.AttachGlobalSymbol(),
                relax.transform.AttachExternModules(ext_mods),
            ]
        )
        mod = seq(mod)
        return mod

    return _pipeline


# The importer of this model owns VM creation, KV cache setup and generation.
# if HAS_GPU:
#     ex = tvm.compile(mod, target, relax_pipeline=relax.get_pipeline("opt_llm", target=target))
#     vm = relax.VirtualMachine(ex, dev)


IS_IN_CI = os.getenv("CI", "") == "true"

HF_WEIGHT_PATH = Path("/opt/tinyllama")


# The importer of this model owns VM creation, KV cache setup and generation.
# if not IS_IN_CI:
#     import numpy as np
#     import safetensors.torch
#     import torch

#     if HF_WEIGHT_PATH is None or not HF_WEIGHT_PATH.exists():
#         raise ValueError("Please set the HF_WEIGHT_PATH to the path of the pre-trained weights.")


#     param_dict = safetensors.torch.load_file(HF_WEIGHT_PATH / "model.safetensors", device="cpu")

#     param_dict = {
#         k: v.half().numpy() if v.dtype == torch.bfloat16 else v.numpy()
#         for k, v in param_dict.items()
#     }

#     named_params = dict(named_params)
#     for i in range(model_config.num_hidden_layers):

#         attn = f"model.layers.{i}.self_attn"
#         param_dict[f"{attn}.qkv_proj.weight"] = np.concatenate(
#             [
#                 param_dict.pop(f"{attn}.q_proj.weight"),
#                 param_dict.pop(f"{attn}.k_proj.weight"),
#                 param_dict.pop(f"{attn}.v_proj.weight"),
#             ],
#             axis=0,
#         )

#         mlp = f"model.layers.{i}.mlp"
#         param_dict[f"{mlp}.gate_up_proj.weight"] = np.concatenate(
#             [
#                 param_dict.pop(f"{mlp}.gate_proj.weight"),
#                 param_dict.pop(f"{mlp}.up_proj.weight"),
#             ],
#             axis=0,
#         )


#     params = [
#         tvm_tirx.runtime.tensor(param_dict[k].astype("float16"), device=dev)
#         for k in named_params.keys()
#     ]


# if not IS_IN_CI:
#     from transformers import AutoTokenizer

#     tokenizer = AutoTokenizer.from_pretrained(HF_WEIGHT_PATH)
#     messages = [
#         {"role": "user", "content": "What's your name?"},
#     ]
#     prompt = tokenizer.apply_chat_template(messages)
#     input_len = len(prompt)


#     tokens = tvm_tirx.runtime.tensor(np.array(prompt).astype("int32"), device=dev)


# The importer of this model owns VM creation, KV cache setup and generation.
# if not IS_IN_CI and HAS_GPU:
#     kv_cache = vm["create_tir_paged_kv_cache"](
#         Shape([1]),
#         Shape([2048]),
#         Shape([2048]),
#         Shape([16]),
#     )


nd_view_func = tvm_ffi.get_global_func("vm.builtin.reshape")


def embed(tokens, params):
    _embed = vm["embed"](tokens, params)

    _embed = nd_view_func(_embed, Shape([1, _embed.shape[0], _embed.shape[1]]))
    return _embed


add_sequence_func = tvm_ffi.get_global_func("vm.builtin.kv_state_add_sequence")
begin_forward_func = tvm_ffi.get_global_func("vm.builtin.kv_state_begin_forward")
end_forward_func = tvm_ffi.get_global_func("vm.builtin.kv_state_end_forward")


# The importer of this model owns VM creation, KV cache setup and generation.
# if not IS_IN_CI and HAS_GPU:
#     seq_id = 0
#     add_sequence_func(kv_cache, seq_id)
#     hidden_states = embed(tokens, params)
#     begin_forward_func(kv_cache, Shape([seq_id]), Shape([input_len]))
#     logits, kv_cache = vm["prefill"](hidden_states, kv_cache, params)
#     end_forward_func(kv_cache)


def sample_token(logits):
    logits_np = logits.numpy()
    return np.argmax(logits_np)


# The importer of this model owns VM creation, KV cache setup and generation.
# if not IS_IN_CI and HAS_GPU:
#     last_token = sample_token(logits)
#     output_tokens = [last_token]


# if not IS_IN_CI and HAS_GPU:
#     print("The generated token:")

#     while last_token != tokenizer.eos_token_id:
#         tokens = tvm_tirx.runtime.tensor(np.array([last_token]).astype("int32"), device=dev)
#         hidden_states = embed(tokens, params)
#         begin_forward_func(kv_cache, Shape([seq_id]), Shape([1]))
#         logits, kv_cache = vm["decode"](hidden_states, kv_cache, params)

#         end_forward_func(kv_cache)
#         last_token = sample_token(logits)
#         output_tokens.append(last_token)

#     print(tokenizer.decode(output_tokens))
