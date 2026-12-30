"""Rebuild public evaluation input lengths without loading model code or weights."""

import json

import switch_ascend_public_quality as public
import switch_checkpoint as checkpoint
import switch_large_tokens as shared
import switch_rewrite_tokenizer as native
from switch_trial import digest, require
from switch_tuning import bound_sha


class Unverified(ValueError):
    """Local metadata is intact, but the reviewed input could not be reproduced."""


def _render(root, config, pin):
    # No filesystem loader, template imports, tokenizer_class imports or auto_map.
    # Consume only the pinned local template and literal token metadata.
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        # Render the body once in caller scope. Only assistant-token masking needs
        # character offsets. Removing the tags would change whitespace and scope.
        tags = {"generation"}

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("emit"), [], [], body).set_lineno(line)

        def emit(self, caller):
            return caller()

    text = public.templates._raw(root, "chat_template.jinja", optional=True)
    if text is None:
        text = config.get("chat_template")
    require(digest(text) == pin, "changed local chat template")
    if not text:
        raise Unverified("missing_chat_template")
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation]
    )
    if any(
        env.parse(text).find_all((nodes.Import, nodes.FromImport, nodes.Include, nodes.Extends))
    ):
        raise Unverified("unsupported_template_import")

    def reject(*args):
        raise Unverified("template_rejected_prompt")

    env.globals["raise_exception"] = reject
    env.filters["tojson"] = lambda value, **kw: json.dumps(
        value, **dict({"ensure_ascii": False}, **kw)
    )
    template = env.from_string(text)
    specials = {}
    for key in ("bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "mask_token"):
        token = config.get(key)
        if type(token) is dict:
            token = token.get("content")
        if type(token) is str:
            specials[key] = token
    return lambda messages, **options: template.render(
        messages=messages,
        tools=None,
        documents=None,
        add_generation_prompt=True,
        enable_thinking=options["enable_thinking"],
        **specials,
    )


def _encoder(root, expected, template_pin, needs_chat, supplied):
    import tokenizers

    files, hashes = checkpoint._read(root)
    config = files["config.json"]
    text = config.get("text_config", config)
    special = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (config, text)
    ]
    bundle = digest([{k: v for k, v in hashes.items() if k != "config.json"}, special])
    require(
        bundle == expected["tokenizer_bundle_sha256"]
        and hashes["config.json"] == expected["config_sha256"]
        and hashes["tokenizer.json"] == expected["tokenizer_json_sha256"]
        and expected["tokenizers_version"] == tokenizers.__version__
        and text["vocab_size"] == expected["vocab_size"]
        and text["max_position_embeddings"] == expected["max_position_embeddings"],
        "different context tokenizer, dimensions or runtime",
    )
    # Use the same two offline vocabulary loaders as the fixed-batch preflight.
    if "stop_contract" in expected:
        tok = shared._encode(files, hashes, text, None)
    else:
        tok = native._encoder(files, text, text["vocab_size"])[0]
    render = None
    if supplied is not None:
        require(
            supplied.tokenizer_bundle_sha256 == bundle
            and digest(supplied.chat_template) == template_pin,
            "different trusted synchronous tokenizer",
        )
        if needs_chat:
            render = supplied.apply_chat_template
    elif needs_chat:
        render = _render(root, files["tokenizer_config.json"], template_pin)

    def encode(value):
        ids = tok.encode(value, add_special_tokens=False).ids
        if supplied is not None:
            rows = supplied.encode(value, add_special_tokens=False)
            require(list(getattr(rows, "ids", rows)) == ids, "different live and local input IDs")
        return ids

    return encode, render, tok, hashes


def _questions(request, sandbox):
    spec, paths = request["spec"], request["paths"]
    public.quality._fields(spec, "environment_sha256 template_sha256 generation datasets")
    require(
        request.keys() <= {"spec", "paths", "contract_sha256", "arm_templates"}
        and paths.keys() == spec["datasets"].keys() <= set(public.DATASETS)
        and bound_sha(spec["environment_sha256"])
        and bound_sha(spec["template_sha256"]),
        "invalid public context request",
    )
    gen = spec["generation"]
    generation = public._generation(gen["enable_thinking"])
    require(
        digest(gen)
        in (digest(generation), digest(public.quality.generation(gen["enable_thinking"]))),
        "different public sampling or output caps",
    )
    # The HYPIC loader verifies a repository-fixed content hash before import.
    scorer = public.quality._scorer()
    questions, pending, pins = {}, {}, set()
    for ds in public.DATASETS:
        if ds not in paths:
            pending[ds] = "missing_dataset"
            continue
        src = spec["datasets"][ds]
        public.quality._fields(src, "dataset_sha256 count gates")
        pin = src["dataset_sha256"]
        require(
            bound_sha(pin) and pin not in pins and pin != public.quality.workload.SHA256,
            "invalid public context data",
        )
        pins.add(pin)
        path = public._local(paths[ds])
        rows, _ = public._load(ds, path, pin)
        require(type(src["count"]) is int and len(rows) == src["count"] > 0, "dataset coverage")
        if ds in public.EXTRA:
            grader = public._extra()
            if ds == "humaneval":
                if sandbox is None:
                    pending[ds] = "missing_sandbox"
                    continue
                require(
                    isinstance(sandbox, (grader.RunscSandbox, grader.TrustedJudge)), "unsafe judge"
                )
            samples = [dict(id=digest([ds, row["id"]]), category=row["category"]) for row in rows]
            for _, ids, gates in public.quality._groups(ds, samples, src["gates"]):
                public.quality.pairs.validate(ids, gates)
            questions[ds] = [grader.build_case(ds, row)[0] for row in rows]
        else:
            samples, _ = public.quality._data(ds, path, src, scorer)
            prompts = [scorer["build_case"](ds, row)[0] for row in rows]
            require(
                [public.quality.text_pin(p) for p in prompts]
                == [s["prompt_sha256"] for s in samples],
                "public context prompts changed",
            )
            questions[ds] = prompts
    return questions, pending, generation


def _measure(ds, prompts, generation, tokenizer, vocab):
    encode, render, tok, _ = tokenizer
    raw = ds in generation["raw_prompts"]
    errors = []
    if ds == "mmlu" and not all(
        any(len(encode(prefix + choice)) == 1 for prefix in ("", " ")) for choice in "ABCD"
    ):
        errors.append("mmlu_option_width")
    pins, lengths, ids_pins = [], [], []
    exact = preserved = True
    for prompt in prompts:
        text = (
            prompt
            if raw
            else render(
                [dict(role="user", content=prompt)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=generation["enable_thinking"],
            )
        )
        require(type(text) is str and text and prompt, "empty public prompt")
        ids = encode(text)
        require(ids and all(0 <= i < vocab for i in ids), "invalid public token IDs")
        preserved &= prompt in text
        exact &= tok.decode(ids, skip_special_tokens=False) == text
        pins.append(public.quality.text_pin(text))
        lengths.append(len(ids))
        ids_pins.append(digest(ids))
    if not preserved:
        errors.append("prompt_changed")
    if not exact:
        errors.append("lossy_input")
    return dict(
        lengths=lengths,
        raw_prompt=raw,
        errors=errors,
        rendered_sha256=digest(pins),
        input_ids_sha256=digest(ids_pins),
        roundtrip_exact=exact,
        prompt_preserved=preserved,
    )


def measure(plan, request, roots, sandbox, encoders):
    require(type(roots) is dict and roots.keys() == {"source", "target"}, "need both model roots")
    roots = {k: public._local(v) for k, v in roots.items()}
    if encoders is not None:
        require(type(encoders) is dict and encoders.keys() == roots.keys(), "need both encoders")
    templates = public.templates.inspect_pair(**roots)
    if "arm_templates" in request:
        public._validate_templates(request["arm_templates"], request["spec"])
        require(request["arm_templates"] == templates["arm_templates"], "changed model templates")
    else:
        require(
            templates["shared_template"]
            and request["spec"]["template_sha256"] == templates["source"]["template_sha256"],
            "different shared template",
        )
    questions, pending, generation = _questions(request, sandbox)
    results = {}
    if not questions:
        return results, pending, generation
    for side, role in (("source", "old"), ("target", "new")):
        root = roots[side]
        expected = plan["preflight"]["tokens"][role]
        try:
            tokenizer = _encoder(
                root,
                expected,
                templates[side]["template_sha256"],
                bool(questions.keys() - set(generation["raw_prompts"])),
                None if encoders is None else encoders[side],
            )
            results[role] = {
                ds: _measure(ds, rows, generation, tokenizer, expected["vocab_size"])
                for ds, rows in questions.items()
            }
            require(checkpoint._read(root)[1] == tokenizer[3], "context tokenizer changed")
        except ImportError:
            raise Unverified("missing_local_tokenizer_or_template_runtime") from None
        except Exception as exc:
            if type(exc).__module__.startswith("jinja2."):
                raise Unverified("unsupported_chat_template") from None
            raise
    return results, pending, generation
