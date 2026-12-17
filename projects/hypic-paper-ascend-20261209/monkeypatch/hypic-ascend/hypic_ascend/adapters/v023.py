"""Archived V1 runner, including the reviewed decode graph change."""
VERSION = "0.23.0"
MAX_BATCH = 16
PINS = {
    "runner": "68c227842c63eda95108358f6fe50fb09585cab7275d8eae0ebb381753dc5405",
    "worker": "c392da56095b255d47fe5ad7ffdfbedd269fe69851690e89a8d2ed44c073f6c3",
    "gdn": "d6ec29919268178f5bf6e70e689c1d273d04b1cb1d84dc94efa7bbbc35490816",
}
GRAPH = "27f3b838f223dec86113649625f65b158969a30ce0265271d6a3ce1403db2491"


def check(runner):
    if runner.speculative_config is not None:
        raise RuntimeError("The 0.23 adapter requires speculation disabled")
    return False
