"""Test the three pairwise compositions of the previous fixed tile changes."""
import argparse
from pathlib import Path
import xy_tile30 as parent
import json
from types import FunctionType

PAIRS={"nk":(128,256,256),"mk":(256,128,256),"mn":(256,256,128)}


def specializing(fn, **bindings):
    return FunctionType(fn.__code__,dict(fn.__globals__, **bindings),fn.__name__)


def build(dst):
    variants=specializing(parent.variants,TILES=PAIRS)
    return specializing(parent.build,variants=variants)(dst)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("destination",type=Path)
    print(json.dumps(build(cli.parse_args().destination),sort_keys=True))
