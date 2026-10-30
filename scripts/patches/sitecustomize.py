"""Auto-imported by every Python process that has this dir on PYTHONPATH (verl Ray workers).

transformers 5.15 renamed Qwen3_5DecoderLayer.layer_type -> block_type, but verl 0.9's Qwen3.5
remove-padding patch (verl/models/transformers/qwen3_5.py) still reads .layer_type and the
linear-attention kernels as module attributes. Alias them back,
lazily (an import hook), so processes that never load the model don't import transformers.
"""
import importlib.abc
import importlib.machinery
import sys

_TARGET = "transformers.models.qwen3_5.modeling_qwen3_5"


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        cls = getattr(module, "Qwen3_5DecoderLayer", None)
        if cls is not None and not hasattr(cls, "layer_type"):
            cls.layer_type = property(lambda self: self.block_type)
        # verl also expects the linear-attention kernels as attributes (transformers now uses module functions)
        gdn = getattr(module, "Qwen3_5GatedDeltaNet", None)
        if gdn is not None and not hasattr(gdn, "chunk_gated_delta_rule"):
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
            gdn.chunk_gated_delta_rule = staticmethod(chunk_gated_delta_rule)
            gdn.recurrent_gated_delta_rule = staticmethod(fused_recurrent_gated_delta_rule)
            gdn.causal_conv1d_fn = None  # -> verl's packed causal-conv fallback
            gdn.causal_conv1d_update = None  # only used for cached decoding, never in training


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


sys.meta_path.insert(0, _Finder())
