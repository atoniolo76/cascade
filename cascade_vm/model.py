"""A dynamic, dense Qwen-style decoder for profiling the Relax VM."""

from dataclasses import dataclass

import tvm
from tvm import relax, te
from tvm import tirx as tir
from tvm.relax.frontend import nn
from tvm.s_tir import dlight


@dataclass(frozen=True)
class QwenStyleConfig:
    vocab_size: int = 32_000
    hidden_size: int = 2_048
    intermediate_size: int = 5_632
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    dtype: str = "float16"
    rms_norm_eps: float = 1e-6

    def __post_init__(self):
        dimensions = (
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
        )
        if min(dimensions) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.dtype not in {"float16", "float32"}:
            raise ValueError("dtype must be float16 or float32")
        if not self.rms_norm_eps > 0:
            raise ValueError("rms_norm_eps must be positive")

    @classmethod
    def tiny(cls):
        return cls(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            dtype="float32",
        )


class Attention(nn.Module):
    def __init__(self, config: QwenStyleConfig):
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.scale = self.head_dim**-0.5
        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: nn.Tensor, mask: nn.Tensor):
        batch, seq, hidden = x.shape
        q = self.q_proj(x).reshape(batch, seq, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq, self.num_kv_heads, self.head_dim)
        groups = self.num_heads // self.num_kv_heads
        if groups > 1:
            k = nn.op.repeat(k, groups, axis=2)
            v = nn.op.repeat(v, groups, axis=2)

        q = nn.op.permute_dims(q, [0, 2, 1, 3])
        k = nn.op.permute_dims(k, [0, 2, 3, 1])
        v = nn.op.permute_dims(v, [0, 2, 1, 3])
        scores = nn.op.matmul(q, k, out_dtype="float32") * self.scale + mask
        probs = nn.op.softmax(scores, axis=-1).astype(x.dtype)
        context = nn.op.matmul(probs, v)
        context = nn.op.permute_dims(context, [0, 2, 1, 3]).reshape(batch, seq, hidden)
        return self.o_proj(context)


def _norm(config: QwenStyleConfig):
    return nn.RMSNorm(config.hidden_size, axes=-1, epsilon=config.rms_norm_eps, bias=False)


class DecoderBlock(nn.Module):
    def __init__(self, config: QwenStyleConfig):
        self.attention_norm = _norm(config)
        self.attention = Attention(config)
        self.mlp_norm = _norm(config)
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: nn.Tensor, mask: nn.Tensor):
        x = x + self.attention(self.attention_norm(x), mask)
        normalized = self.mlp_norm(x)
        return x + self.down_proj(nn.op.silu(self.gate_proj(normalized)) * self.up_proj(normalized))


def _causal_mask(seq_len):
    return te.compute(
        (seq_len, seq_len),
        lambda row, col: tir.if_then_else(
            col <= row, tir.const(0.0, "float32"), tir.const(float("-inf"), "float32")
        ),
        name="causal_mask",
    )


class QwenStyleModel(nn.Module):
    def __init__(self, config: QwenStyleConfig):
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = _norm(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.to(config.dtype)

    def forward(self, input_ids: nn.Tensor):
        _, seq = input_ids.shape
        mask = nn.op.tensor_expr_op(_causal_mask, "causal_mask", [seq])
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x, mask)
        return self.lm_head(self.norm(x))


def export_ir_module(config: QwenStyleConfig):
    """Return the Relax module and its ordered (name, parameter) specification."""
    batch_size = tir.Var("batch_size", "int64")
    seq_len = tir.Var("seq_len", "int64")
    return QwenStyleModel(config).export_tvm(
        {
            "forward": {
                "input_ids": nn.spec.Tensor([batch_size, seq_len], "int32"),
                "$": {"param_mode": "plain", "effect_mode": "none"},
            },
        }
    )


def compile_for_cuda(ir_module, target="cuda -arch=sm_80"):
    """Lower and schedule the model's kernels for CUDA."""
    if isinstance(target, str):
        kind, _, arch = target.partition(" -arch=")
        target = tvm.target.Target({"kind": kind, **({"arch": arch} if arch else {})})
    with target:
        mod = relax.get_pipeline("zero")(ir_module)
        mod = dlight.ApplyDefaultSchedule(
            dlight.gpu.Matmul(),
            dlight.gpu.GEMV(),
            dlight.gpu.Reduction(),
            dlight.gpu.GeneralReduction(),
            dlight.gpu.Fallback(),
        )(mod)
    return relax.build(mod, target=target, relax_pipeline=relax.get_pipeline("default"))


def compile_for_cpu_stub(ir_module):
    """Build the same VM call graph for LLVM, with no-op model kernel bodies.

    Relax shape computation and VM allocation builtins still run, so the
    output has the correct shape but no meaningful numerical values.
    """
    target = tvm.target.Target("llvm")
    with target:
        mod = relax.get_pipeline("zero")(ir_module)
        kernel_names = [
            gv.name_hint for gv, func in mod.functions.items() if isinstance(func, tir.PrimFunc)
        ]
        mod = relax.get_pipeline("default")(mod)
    for name in kernel_names:
        if name in mod:
            gv = mod.get_global_var(name)
            mod[gv] = mod[gv].with_body(tir.Evaluate(0))
    return relax.build(mod, target=target, relax_pipeline=None)
