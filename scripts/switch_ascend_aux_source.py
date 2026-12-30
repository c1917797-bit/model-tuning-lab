"""Export metadata-only parameter tables from the reviewed Qwen3.5 image.

Read vLLM as source. Instantiate only the two Transformers submodules on meta.
No checkpoint-derived code, weights, vLLM imports, forward pass or accelerator.
"""

import ast
from hashlib import sha256
import os
from pathlib import Path
import sys

import switch_ascend_engine as engine
from switch_large_layout import TEXT, VISION
from switch_trial import digest, require, script_id

RELEASE = "0.30.0"
PINS = {
    "configuration_qwen3_5.py": "3c01b3cdcff8d77cbafac9841bc48c41e5a5b38637231f1bde3d843cd198dbaf",
    "modeling_qwen3_5.py": "0e2cd8dc50885b2701d26b116c585eedcdc62a24080ec34345af55b963126ded",
    "qwen3_5_mtp.py": "a7550c4954899b38cecc536633c0fffd04820ed802610fb28cd4d79971b4f1f1",
    "qwen3_5.py": "3abeac36180df7bd1bd96b1a7c698a8f212d92c063026420cbdd16d1980e90e6",
    "qwen3_next.py": "4fa5112ac2bf7886d41d9e1f6c3da8793620d1ec49c961b31e9609459a6a7f7a",
    "qwen3_vl.py": "22f02a1ee1faba276a93243d23ecada1094484e39e5bde79452d8a44f32238ba",
    "qwen2_moe.py": "cecb5fb8c82bc92743016a56bc3991f3bd612b9767063ccdc0715a49a3e54442",
    "layernorm.py": "4126258bf85aa3af54c78cfbf2a0f32000491e42be37661f2d1ac9f0beea00f3",
    "linear.py": "094fdf956c35bcfcb44b924a4ff60bb1768285963e4e1ae27f3022dd7e1e852d",
}


def _source(root):
    root = Path(root).absolute()
    require(root.resolve(strict=True) == root, "need a plain extracted image")
    image = engine.audit_image(root, RELEASE)
    packages, _ = engine.inventory.paths(root)
    hf = packages / "transformers/models/qwen3_5"
    base = root / "vllm-workspace/vllm/vllm/model_executor"
    sources = {}
    for name, pin in PINS.items():
        folder = (
            hf
            if name.endswith("_qwen3_5.py")
            else base / ("models" if name.startswith("qwen") else "layers")
        )
        path = folder / name
        require(
            path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 2 << 20,
            "linked or oversized implementation source",
        )
        data = path.read_bytes()
        require(sha256(data).hexdigest() == pin, "different auxiliary model source " + name)
        sources[name] = data
    return packages, image, sources


def _method(raw, cls, name):
    one = engine.inventory.one
    c = one(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == cls)
    return one(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _mtp_contract(raw):
    """Project the pinned vLLM predictor's dense, unsharded checkpoint declarations."""
    init = _method(raw, "Qwen3_5MultiTokenPredictor", "__init__")
    attrs = {}
    for stmt in init.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            target = stmt.targets[0]
            if isinstance(target, ast.Attribute) and ast.unparse(target.value) == "self":
                attrs[target.attr] = stmt.value
    fc = attrs["fc"]
    fc_kw = {k.arg: ast.unparse(k.value) for k in fc.keywords}
    require(
        ast.unparse(fc.func) == "ColumnParallelLinear"
        and [ast.unparse(x) for x in fc.args]
        == ["self.config.hidden_size * 2", "self.config.hidden_size"]
        and fc_kw["bias"] == "False"
        and fc_kw["gather_output"] == "True",
        "different MTP input projection",
    )
    norms = sorted(
        key
        for key, call in attrs.items()
        if ast.unparse(call.func) == "Qwen3_5RMSNorm"
        and [ast.unparse(x) for x in call.args] == ["config.hidden_size"]
    )
    layers = attrs["layers"].args[0]
    require(
        norms == ["norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"]
        and isinstance(layers, ast.GeneratorExp)
        and ast.unparse(layers.elt.func) == "Qwen3_5DecoderLayer"
        and ast.unparse(layers.generators[0].iter) == "range(self.num_mtp_layers)"
        and any(
            k.arg == "layer_type"
            and isinstance(k.value, ast.Constant)
            and k.value.value == "full_attention"
            for k in layers.elt.keywords
        ),
        "different MTP norms or attention layout",
    )
    loader = _method(raw, "Qwen3_5MTP", "load_weights")
    strings = {
        v.value for v in ast.walk(loader) if isinstance(v, ast.Constant) and type(v.value) is str
    }
    require({"mtp.", "model.", "embed_tokens", "lm_head"} <= strings, "different MTP mapping")
    return dict(
        norms=norms,
        layer_type="full_attention",
        fc_multiplier=2,
        constructor_line=init.lineno,
        loader_line=loader.lineno,
    )


def _runtime(packages):
    require(
        os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and Path(sys.prefix).resolve() == packages.parents[2]
        and all(sys.modules.get(m) is None for m in ("torch_npu", "vllm", "vllm_ascend")),
        "use the isolated offline CPU interpreter of the reviewed image",
    )
    import torch
    import transformers
    from transformers.models.qwen3_5 import configuration_qwen3_5 as config
    from transformers.models.qwen3_5 import modeling_qwen3_5 as model

    require(
        torch.__version__ == "2.10.0+cpu"
        and torch.version.cuda is None
        and transformers.__version__ == "5.14.1"
        and all(sys.modules.get(m) is None for m in ("torch_npu", "vllm", "vllm_ascend")),
        "unexpected backend or package version",
    )
    for module, relative in (
        (torch, "torch/__init__.py"),
        (transformers, "transformers/__init__.py"),
        (config, "transformers/models/qwen3_5/configuration_qwen3_5.py"),
        (model, "transformers/models/qwen3_5/modeling_qwen3_5.py"),
    ):
        require(Path(module.__file__).resolve() == packages / relative, "different module origin")
    return torch, config, model


def _table(module, torch):
    table = {}
    for key, value in module.to(dtype=torch.bfloat16).state_dict().items():
        require(
            value.is_meta and value.dtype == torch.bfloat16 and value.numel() > 0,
            "non-meta or non-BF16 reference",
        )
        table[key] = [list(value.shape), "BF16"]
    return table


def _export(config, contract, runtime):
    torch, hf, model = runtime
    text = config["text_config"]
    require(
        config["model_type"] == "qwen3_5"
        and digest({k: text.get(k) for k in TEXT}) == digest(TEXT)
        and digest({k: config["vision_config"].get(k) for k in VISION}) == digest(VISION)
        and all(
            not row.get(k)
            for row in (config, text, config["vision_config"])
            for k in ("auto_map", "quantization_config", "quant_method")
        )
        and text["model_type"] == "qwen3_5_text"
        and text["dtype"] == "bfloat16"
        and text["mtp_num_hidden_layers"] == 1
        and text["mtp_use_dedicated_embeddings"] is False
        and not text.get("layer_scale")
        and not text.get("qkv_bias")
        and text["attn_output_gate"] is True
        and text["attention_bias"] is False
        and not config["vision_config"]["deepstack_visual_indexes"],
        "unsupported auxiliary storage variant",
    )
    with torch.device("meta"):
        vision = hf.Qwen3_5VisionConfig(**config["vision_config"])
        visual = _table(model.Qwen3_5VisionModel(vision), torch)
        cfg = hf.Qwen3_5TextConfig(**text)
        # Native vLLM uses full attention for every MTP layer, even if text layer 0 is linear.
        index = cfg.layer_types.index(contract["layer_type"])
        decoder = model.Qwen3_5DecoderLayer(cfg, index)
        require(decoder.block_type == contract["layer_type"], "wrong dense attention block")
        mtp = torch.nn.Module()
        width = cfg.hidden_size
        mtp.fc = torch.nn.Linear(width * contract["fc_multiplier"], width, bias=False)
        for key in contract["norms"]:
            mtp.add_module(key, model.Qwen3_5RMSNorm(width, eps=cfg.rms_norm_eps))
        mtp.layers = torch.nn.ModuleList([decoder])
        predictor = _table(mtp, torch)
    return {"mtp": predictor, "vision": visual}


def collect(rootfs, configs):
    """Return layout originals. The catalog decision belongs to an independent reviewer."""
    require(configs.keys() == {"source", "target"}, "need two independent configs")
    packages, image, sources = _source(rootfs)
    contract = _mtp_contract(sources["qwen3_5_mtp.py"])
    runtime = _runtime(packages)
    layouts = {side: _export(cfg, contract, runtime) for side, cfg in configs.items()}
    require(_source(rootfs) == (packages, image, sources), "image changed during reference export")
    return dict(
        schema="switch-ascend-aux-source/v1",
        method="transformers_meta_and_vllm_declarations",
        image_sha256=digest(image),
        sources=dict(PINS),
        contract=contract,
        layouts=layouts,
        script_sha256=script_id("switch_ascend_aux_source.py"),
        weights_read=False,
        device_requested=False,
        service_evidence=False,
        reviewed=False,
    )
