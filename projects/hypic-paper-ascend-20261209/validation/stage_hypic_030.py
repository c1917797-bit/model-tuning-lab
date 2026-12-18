"""Recreate the exact 0.30 service driver for each isolated validation directory."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path


def build(source, mode):
    if mode == "sparse":
        driver = (source / "hypic_auto_service.py").read_bytes()
        if sha256(driver).hexdigest() != "88e96cc5503b5a83bd22c2a80b446c634ff173cc6771a6932c055d5293ee159a":
            raise ValueError("unexpected auto driver (use Git LF checkout)")
        new = driver.replace(b'"hypic_multi_probe.py" if args.probe', b'"sparse_trial.py" if args.probe')
        if sha256(new).hexdigest() != "0b22a175d08413b690a5288f61934deff17b33d561e113c494936f478e7b6779":
            raise ValueError("sparse client did not bind")
        return new
    driver = (source / "prefix_quality_service.py").read_bytes()
    if sha256(driver).hexdigest() != "73060aea48c12a26b8af4018a056e15d1671e30363c2d72cc5934c4002f3860c":
        raise ValueError("unexpected QA driver (use Git LF checkout)")
    before = driver.index(b'        check(wheel==')
    after = driver.index(b'    write(evidence/"launch.json"')
    # Preserve the old driver, challenge, client, order and all common flags.
    return driver[:before] + b'''        check(wheel=="8d9631017829be91d6e9f07a1c4b5301cfec56786a0bb743eab0a27e35032c93", "automatic wheel identity")
        folder = evidence/"prefix"
        cmd.append("--enable-hypic")
        env.update(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",hypic_prefix", PYTHONPATH=str(site),
                   HYPIC_TRACE="1", HYPIC_TRACE_DIR=str(folder))
''' + driver[after:]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("sparse", "quality"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = build(args.source, args.mode)
    compile(result, "hypic_auto_service.py", "exec")
    with (args.destination/"hypic_auto_service.py").open("xb") as f:
        f.write(result)
    print(sha256(result).hexdigest())
