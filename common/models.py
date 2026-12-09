"""Which models each lab may run, and their HF configs.

A lab runs a model by its Hugging Face id. Only the model's config.json is fetched, and the model
must be one its stack's repo serves, read from the repo itself:

  vllm-neuron    vllm_neuron/model/registry.py get_models(), and every contrib/models/*/ model
                 (the architecture its ModelRegistry.register_model call names)
  sglang-neuron  sglang_neuron/models/catalog.py MODELS

    python common/models.py vllm   /path/to/vllm-neuron            # list the architectures
    python common/models.py sglang /path/to/sglang-neuron
    python common/models.py vllm   /path/to/vllm-neuron Qwen/Qwen3-8B   # resolve one model

Gated models (meta-llama/*, for example) need HF_TOKEN. After the first fetch the config comes
from the Hugging Face cache, so HF_HUB_OFFLINE=1 works.
"""

from __future__ import annotations

import functools
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import os

# served by both stacks, and the model the sglang hardware traces used; SIMLAB_MODEL picks another
DEFAULT_MODEL = os.environ.get("SIMLAB_MODEL", "Qwen/Qwen3-8B")


@dataclass(frozen=True)
class Model:
    model_id: str
    architecture: str
    source: str          # "official" or "contrib/<dir>" (vllm), "catalog" (sglang)
    config_dir: Path     # holds the fetched config.json only
    config: dict

    @property
    def max_positions(self):
        c = self.config.get("text_config", self.config)
        return c.get("max_position_embeddings")

    @property
    def vocab_size(self):
        return self.config.get("text_config", self.config).get("vocab_size")


def fetch_config(model_id: str) -> Path:
    """Download (or read from the HF cache) the model's config.json and return its directory."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(model_id, "config.json")).parent


# ------------------------------------------------------------------ what each repo serves

_ARCH = re.compile(r'["\']([A-Z][A-Za-z0-9_]*(?:For[A-Z][A-Za-z]+|Model))["\']')
_DRAFTS = ("Eagle3", "PEagle", "DFlash")   # speculative-decoding drafts, not served on their own


def vllm_neuron_architectures(repo: Path) -> dict:
    """architecture -> "official" | "contrib/<dir>", read from a vllm-neuron clone.

    official: the list get_models() always returns (not the test-only synthetic models it adds
    under VLLM_NEURON_SYNTHETIC_MODEL=1), drafts left out. contrib: the architecture strings each
    contrib model's plugin, factory and pyproject name (vLLM's ModelRegistry keys)."""
    repo = Path(repo)
    reg = (repo / "vllm_neuron/model/registry.py").read_text()
    body = reg[reg.index("models = ["):]
    body = body[:body.index("]")]
    archs = {a: "official" for a in re.findall(r'\(\s*"([A-Za-z0-9_]+)"\s*,', body) if not a.startswith(_DRAFTS)}
    contrib = repo / "contrib/models"   # absent from a non-editable pip install: official models only
    for d in sorted(p for p in contrib.iterdir() if p.is_dir() and p.name != "template") if contrib.is_dir() else []:
        for f in [d / "pyproject.toml"] + [d / "src" / n for n in ("plugin.py", "__init__.py", "factory.py")]:
            if f.exists():
                for a in _ARCH.findall(f.read_text(errors="ignore")):
                    if not a.startswith(("Auto", "PreTrained", "Neuron", "HF")):
                        archs.setdefault(a, f"contrib/{d.name}")
    return archs


def sglang_neuron_architectures(repo: Path) -> dict:
    """architecture -> "catalog", read from a sglang-neuron clone (or its installed package dir)."""
    repo = Path(repo)
    cat = repo / "sglang_neuron/models/catalog.py"
    if not cat.exists():
        cat = repo / "models/catalog.py"
    text = cat.read_text()
    body = text[text.index("MODELS = {"):]
    return {a: "catalog" for a in re.findall(r'^    "([A-Za-z0-9_]+)": ModelSpec\(', body, re.M)}


def sglang_neuron_ladders(repo: Path, architecture: str) -> dict:
    """The model class's prefill_ladder and decode_context_ladder (sglang_neuron/models/host.py
    defaults, overridden in the model's sglang_model.py), which set its graph buckets."""
    repo = Path(repo)
    pkg = repo / "sglang_neuron" if (repo / "sglang_neuron").is_dir() else repo
    cat = (pkg / "models/catalog.py").read_text()
    m = re.search(rf'"{architecture}": ModelSpec\(\s*package="sglang_neuron\.models\.([a-z0-9_]+)"', cat)

    def flags(path):
        out = {}
        if path.exists():
            for k, v in re.findall(r"^    (prefill_ladder|decode_context_ladder) = (True|False)", path.read_text(), re.M):
                out[k] = v == "True"
        return out

    res = {"prefill_ladder": True, "decode_context_ladder": False}
    res.update(flags(pkg / "models/host.py"))
    if m:
        res.update(flags(pkg / "models" / m.group(1) / "sglang_model.py"))
    return res


# ------------------------------------------------------------------ resolve

def _repo_of(module: str) -> Path:
    mod = __import__(module)
    return Path(mod.__file__).resolve().parents[1]


@functools.lru_cache(maxsize=None)
def resolve(lab: str, model_id: str = DEFAULT_MODEL, repo: Path | None = None) -> Model:
    """Fetch model_id's config and check that the lab's stack serves its architecture."""
    if repo is None:
        repo = _repo_of("vllm_neuron" if lab == "vllm" else "sglang_neuron")
    served = vllm_neuron_architectures(repo) if lab == "vllm" else sglang_neuron_architectures(repo)
    cdir = fetch_config(model_id)
    config = json.loads((cdir / "config.json").read_text())
    archs = config.get("architectures") or []
    hit = next((a for a in archs if a in served), None)
    if hit is None:
        stack = "vllm-neuron" if lab == "vllm" else "sglang-neuron"
        raise SystemExit(f"{model_id}: architecture {archs} is not served by {stack} at {repo} "
                         f"(it serves {len(served)}: python common/models.py {lab} {repo})")
    return Model(model_id, hit, served[hit], cdir, config)


if __name__ == "__main__":
    lab, repo = sys.argv[1], Path(sys.argv[2])
    if len(sys.argv) > 3:
        m = resolve(lab, sys.argv[3], repo)
        extra = sglang_neuron_ladders(repo, m.architecture) if lab == "sglang" else {}
        print(json.dumps({"model": m.model_id, "architecture": m.architecture, "source": m.source,
                          "max_positions": m.max_positions, "vocab_size": m.vocab_size, **extra}))
    else:
        served = vllm_neuron_architectures(repo) if lab == "vllm" else sglang_neuron_architectures(repo)
        for a, s in sorted(served.items(), key=lambda kv: (kv[1] != "official", kv[1], kv[0])):
            print(f"{s:28s} {a}")
        print(f"{len(served)} architectures", file=sys.stderr)
