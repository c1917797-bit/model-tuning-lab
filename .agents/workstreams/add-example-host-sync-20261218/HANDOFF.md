# ACLNN operator quickstart

Completed and merged. Source `e89e692f5ea4b73b27f424a6b9e6eb2221fb7f85` and product `a4b78e04ebc5a81594d7216140fc1ed4e15e038e` against `cc2cfc1986937f784498206bef1f3b531c1a1757`.

76 offline tests and 30 skills passed. Compiled a CPU negation trial with an intentional wrong result and checked stream order, cleanup and unsupported fast mode with a mock. Verified the six measured sources, four archive hashes, both timing batches, both transfer batches and 1045 profiled calls. No new NPU run.

Use examples/aclnn-quickstart for the next operator. Verify on the actual device before adoption. No device lease. Keep raw logs external and retire only this temporary branch after verifying main.
