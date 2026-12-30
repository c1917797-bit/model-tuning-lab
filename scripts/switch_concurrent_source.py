"""Read-only, stdlib-only inventory for the two reviewed vLLM streaming frontends."""

import argparse
import hashlib
import json
from pathlib import Path

# Hashes are over original installed files, including line endings.
SOURCES = {
    "0.30.0": {
        "v1/engine/__init__.py": "4e59828787634123026a6b424f48c21d691913dd338b59dd13f25fa260f2284b",
        "v1/engine/input_processor.py": "c8abd8e4e14d99929d45a7ff3b2a74898269c5e2a7fa30b826623ee85e4ce813",
        "sampling_params.py": "f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea",
        "utils/argparse_utils.py": "3c99367eb8a5462d3cfd1c5f41732279ca977bbb57bd6b50d7f337e849b0941e",
        "engine/arg_utils.py": "ead004ca266419cd25f54a7aefc0e20e1eb046f363b7f5cc977e14f52ee44bb1",
        "entrypoints/launchers/api_server/routers.py": "c2f1bb2708f44f0fe24f3d8ab8f884c7262e551c6557ebc606263abc4d7b1db1",
        "entrypoints/launchers/cli_args.py": "859704a8c7d0e0769a7b92c5bdc269bbfc391cb39487c3fb579064a683bd3e34",
        "entrypoints/launchers/app.py": "1f1ea5b79688cc042d9418435e84a6d04c17a46f6de6a98e560fe2f2ac5eeca4",
        "entrypoints/launchers/api_server/entry.py": "db689f8486e5d2c9eb59d347e03a27ce837d014f8d3d7f84d55a0e382813ca84",
        "entrypoints/openai/completion/protocol.py": "5f7930635fd3924826015211032fb298206b27c7f04cd6cd2224bb128e4a3a50",
        "entrypoints/openai/completion/api_router.py": "b93b00298a74a62a3f2d8da1c0a9380a2be5823f5ab7ab99a2c911906280d769",
        "entrypoints/openai/completion/serving.py": "75d05ddddf303734a078a3e42fcb173fef58ea56da09bc0b5c7525cb9bbbf527",
        "entrypoints/openai/models/serving.py": "2028c0f57d27cd8bb02ab25449855fbd5ae46818b4fb13217369f8feb0abd029",
        "entrypoints/openai/models/protocol.py": "e4daed546c5d4e6f4aa71d83c7ec1d7d1122f31f170fbcf8df004f39eb0e8b09",
        "entrypoints/openai/models/api_router.py": "58d7bf90b7dd2a896441d3085b8a4467c12412120f21fe53d838109b7b85f48b",
        "entrypoints/openai/api_server.py": "470ff555bdc19f8e17edf4ee7b6ec3f49ff5af0f773e2a7f91bab536e2239109",
        "entrypoints/generate/api_router.py": "0978c84a2aaf29efc1195b1f5c8e3f45df407c7d51c65c5338966f7cde84e0de",
        "entrypoints/launchers/api_server/app_state.py": "7a00aa48a9b4d62961e64b33d78c3016e6eccd684c7f8bf5ff221b2ac27eeb10",
        "v1/engine/async_llm.py": "52cbf404f1dbc99c6bebf4a50a7eb18ff842a1f53106a45f365523192d816be1",
        "v1/engine/core_client.py": "fd6ca0cb7499b3086eef2fc57674b7ace56ef1c648f09e92e144b255b79018f8",
        "v1/engine/output_processor.py": "e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329",
        "config/scheduler.py": "822179da62be4bca0619c8590082ae09123f5c4415f9cc2037be673748239edb",
        "v1/engine/llm_engine.py": "d4d5fba309db4d3f271ac7479e3ddaa623045499e4c6cfac41c0c7710012413c",
    },
    "0.23.0": {
        "v1/engine/__init__.py": "6eb1175dd76d5099dd4b6297d12c682f13ca42e297968983bc433894c1b82245",
        "v1/engine/input_processor.py": "c5673988c0f7cfec268220e3f044e718702c015a4f236c020937cfd40a793f15",
        "sampling_params.py": "2e2d240bb8f3192e9a1551f3b2bef6e98ef0de5782422f182449d847767eb747",
        "entrypoints/openai/cli_args.py": "b10da703f00977dcbbd379f6e0898087a8036693258c4d0c066a2a99b19b0334",
        "utils/argparse_utils.py": "e00efebd4e4f459391769ab8a46af9401e830e3be5226abcacfdfd09a77c6a4d",
        "engine/arg_utils.py": "3ade2488897d08b5c1fd4ddb815eb5743169907d59741a47867185caab7f250d",
        "entrypoints/openai/completion/protocol.py": "93c720549f2a9ef217d7c2a60710225c862032517520dd9ba693d4820f55365c",
        "entrypoints/openai/completion/api_router.py": "9347872bbdd3f2488b35a9db59bdb85e4dd990a6559a2615145e8a1e5dd3239a",
        "entrypoints/openai/completion/serving.py": "c67bff55fa29c5f89000c3afdc9c7c66305612b13a8a1d85976e5872cee086d7",
        "entrypoints/openai/models/serving.py": "5ab10d58d5a396a57283789a7c37cb806526b1da07bc8c45dbfa6ad30651846e",
        "entrypoints/openai/models/protocol.py": "e4daed546c5d4e6f4aa71d83c7ec1d7d1122f31f170fbcf8df004f39eb0e8b09",
        "entrypoints/openai/models/api_router.py": "58d7bf90b7dd2a896441d3085b8a4467c12412120f21fe53d838109b7b85f48b",
        "entrypoints/openai/api_server.py": "6d8df133280618a1afffa9d03e4655af011f2f94ced0f90c15f7fc8b0afc538f",
        "entrypoints/generate/api_router.py": "eed72cdc15a84b31e1e345133b217ded05d3f9e4ba15562af16a95b9bc7cbaa3",
        "v1/engine/async_llm.py": "2128cf018fe136b698c5e89dc7325bc6dced9d516cc9d772695f044716970b64",
        "v1/engine/core_client.py": "e41fe15caa59dfd289ae212b3eaefc20c34be87a72e779df03d970f9714b793d",
        "v1/engine/output_processor.py": "464c3cda347512cf1090f8e6471d0d3f0f65e286eb9a7b97be52efbc1ffd572a",
        "config/scheduler.py": "36bdfcf50a8f30d9f1c0dbdd3630a0075234f5c9e1a77943a934c45329f25c86",
        "v1/engine/llm_engine.py": "2900f6732a1e507f6ced6f75f05f1fcaf2cc2929df0f5066574e9077ad3fbde1",
    },
}
ENGINE = "v1/engine/llm_engine.py"


def checked(row):
    if (
        type(row) is not dict
        or set(row) != {"schema", "version", "sources"}
        or row["schema"] != "switch-completion-source/v1"
        or row["version"] not in SOURCES
        or row["sources"] != SOURCES[row["version"]]
    ):
        raise ValueError("unreviewed or incomplete completions frontend")
    return row


def collect(core):
    """Check all routes, async engine and stream processing without importing vLLM."""
    core = Path(core).resolve(strict=True)

    def pin(name):
        p = (core / name).resolve(strict=True)
        if not p.is_relative_to(core) or not p.is_file() or p.stat().st_size > 2_000_000:
            raise ValueError("invalid serving source")
        return hashlib.sha256(p.read_bytes()).hexdigest()

    engine = pin(ENGINE)
    matches = [v for v, files in SOURCES.items() if files[ENGINE] == engine]
    if len(matches) != 1:
        raise ValueError("unknown serving engine")
    version = matches[0]
    found = {name: pin(name) for name in SOURCES[version]}
    return checked(dict(schema="switch-completion-source/v1", version=version, sources=found))


def inventory(root):
    root = Path(root).resolve(strict=True)
    core = (root / "vllm-workspace/vllm/vllm").resolve(strict=True)
    if not core.is_relative_to(root):
        raise ValueError("frontend outside image")
    return collect(core)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(inventory(cli.parse_args().root), sort_keys=True))
