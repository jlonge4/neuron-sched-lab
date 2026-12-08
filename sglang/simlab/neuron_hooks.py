"""Install sglang-neuron's scheduling hooks into SGLang's own HookRegistry.

These are the plugin's real functions, registered on the same targets with the same hook types that
sglang_neuron.general_plugin registers them on in a Neuron launch:

* PrefillAdder.add_chunked_req      AROUND  general_plugin._note_chunked_request
* PrefillAdder.add_one_req          AROUND  general_plugin._one_request_per_prefill
* PrefillAdder.preempt_to_schedule  AROUND  general_plugin._preempt_only_for_an_admitted_request
* prefill_chunk_grid.register(...)          whole-chunk prefill grid (add_chunked_req REPLACE,
                                            add_one_req_ignore_eos AROUND, init_deterministic_inference_config AROUND)

The md5 pins the plugin keeps for these targets are checked first, so the lab refuses to run against an
SGLang whose scheduling code differs from the one sglang-neuron was written for.
"""

from __future__ import annotations

_INSTALLED = False

_POLICY = "sglang.srt.managers.schedule_policy"


def install() -> dict:
    global _INSTALLED
    if _INSTALLED:
        return {"installed": True}
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang_neuron import general_plugin as gp
    from sglang_neuron.sglang_patches import prefill_chunk_grid, source_guard

    pinned = {k: v for k, v in gp._RUNTIME_SOURCES_MD5.items() if k[0] == _POLICY}
    source_guard.check_targets(pinned, "neuron-sched-lab")

    HookRegistry.register(f"{_POLICY}.PrefillAdder.add_chunked_req", gp._note_chunked_request, HookType.AROUND)
    HookRegistry.register(f"{_POLICY}.PrefillAdder.add_one_req", gp._one_request_per_prefill, HookType.AROUND)
    HookRegistry.register(f"{_POLICY}.PrefillAdder.preempt_to_schedule",
                          gp._preempt_only_for_an_admitted_request, HookType.AROUND)
    prefill_chunk_grid.register(HookRegistry, HookType.AROUND, HookType.REPLACE)
    # models/base.segmented_prefill_cache_policy calls keep() for the segmented-prefill families
    # (Qwen3, GPT-OSS, GLM-4); the lab models one of those.
    prefill_chunk_grid.keep()
    HookRegistry.apply_hooks()
    _INSTALLED = True
    return {"installed": True, "pinned_targets": sorted(".".join(k) for k in pinned),
            "patched": sorted(HookRegistry._patched)}
