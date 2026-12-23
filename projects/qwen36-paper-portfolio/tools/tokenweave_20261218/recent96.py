"""S96: report the current thread's CANN error immediately after S94 fails."""
import ctypes
import os
from pathlib import Path
import sys
import fla94

ERROR = "aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002"


def inspect_call(original, report, destination):
    def checked(*args):
        try:
            return original(*args)
        except RuntimeError as err:
            if ERROR in str(err):
                msg = report()
                with destination.open("xb") as handle:
                    handle.write(msg if msg else b"No recent ACL error text")
            raise
    return checked


def main():
    directory = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    lib = ctypes.CDLL("libascendcl.so")
    read = lib.aclGetRecentErrMsg
    read.argtypes = []
    read.restype = ctypes.c_char_p
    # Worker calls the same native FLA as S94. Only attach to the
    # candidate path. Native-vs-service checks must succeed first.
    fla94.fused = inspect_call(fla94.fused, read, directory/"recent-error.txt")
    return fla94.main()


if __name__ == "__main__":
    sys.exit(main())
