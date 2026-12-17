from contextlib import contextmanager
from typing import Callable, Dict, List, Optional
import torch


class GPT2HookEngine:
    """
    Leak-safe PyTorch hook engine for GPT-2 caching and activation patching.
    Supported hook points:
      - 'wte'                : token embeddings (B, T, d_model), preserving wpe
      - 'resid_post.{layer}' : block output residual stream (B, T, d_model)
      - 'attn_z.{layer}'     : per-head pre-c_proj activations (B, T, n_head, d_head)
    """

    def __init__(self, model):
        self.model = model
        self.n_layer = model.config.n_layer
        self.n_head = model.config.n_head
        self.d_model = model.config.n_embd
        self.d_head = self.d_model // self.n_head
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _resolve_target(self, hook_name: str):
        if hook_name == "wte":
            return self.model.transformer.wte, "wte"
        prefix, idx_str = hook_name.split(".")
        layer = int(idx_str)
        if prefix == "resid_post":
            return self.model.transformer.h[layer], "resid_post"
        if prefix == "attn_z":
            return self.model.transformer.h[layer].attn.c_proj, "attn_z"
        raise ValueError(f"Unknown hook point: {hook_name}")

    def clear_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @contextmanager
    def hooks(
        self,
        cache_names: Optional[List[str]] = None,
        patch_fns: Optional[Dict[str, Callable[[torch.Tensor], torch.Tensor]]] = None,
    ):
        cache: Dict[str, torch.Tensor] = {}
        cache_set = set(cache_names or [])
        patch_fns = patch_fns or {}
        all_names = list(dict.fromkeys(list(cache_set) + list(patch_fns.keys())))

        try:
            for name in all_names:
                module, kind = self._resolve_target(name)
                do_cache = name in cache_set
                pfn = patch_fns.get(name)

                if kind == "attn_z":
                    def pre_hook(_mod, args, _name=name, _cache=do_cache, _pfn=pfn):
                        x = args[0]
                        B, T, _ = x.shape
                        z = x.view(B, T, self.n_head, self.d_head)
                        if _cache:
                            cache[_name] = z.detach().clone()
                        if _pfn is not None:
                            z_new = _pfn(z.clone())
                            return (z_new.reshape(B, T, self.d_model),) + args[1:]
                        return None

                    self._handles.append(module.register_forward_pre_hook(pre_hook))

                elif kind == "wte":
                    def fwd_hook(_mod, _inp, out, _name=name, _cache=do_cache, _pfn=pfn):
                        if _cache:
                            cache[_name] = out.detach().clone()
                        if _pfn is not None:
                            return _pfn(out.clone())
                        return None

                    self._handles.append(module.register_forward_hook(fwd_hook))

                elif kind == "resid_post":
                    def fwd_hook(_mod, _inp, out, _name=name, _cache=do_cache, _pfn=pfn):
                        is_tuple = isinstance(out, tuple)
                        h = out[0] if is_tuple else out
                        if _cache:
                            cache[_name] = h.detach().clone()
                        if _pfn is not None:
                            h_new = _pfn(h.clone())
                            return (h_new,) + out[1:] if is_tuple else h_new
                        return None

                    self._handles.append(module.register_forward_hook(fwd_hook))

            yield cache
        finally:
            self.clear_hooks()

    @torch.no_grad()
    def run_with_cache(self, input_ids: torch.Tensor, cache_names: List[str], output_attentions: bool = False):
        with self.hooks(cache_names=cache_names) as cache:
            out = self.model(input_ids, output_attentions=output_attentions, use_cache=False)
        return out, cache