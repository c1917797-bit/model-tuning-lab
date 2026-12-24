"""Reconstruct local decisions from retained records. Never stitch different runs."""
import json
import replay_skill_workflows as history
import verify_device_evidence as device
from .procedural_graph import require


def cases():
    r = history.replay(history.load())
    speed = r['ascend-benchmark-evidence']
    quality = r['ascend-model-quality-evaluation']
    canary = r['ascend-canary-implementation']
    loop = r['mst-loop-engineering-framework']
    delivery = r['runtime-monkeypatch-delivery']
    receipt = json.loads(device.RECORD.read_bytes())
    device.verify(receipt)
    require(speed['hot'] == 120 and speed['scored'] == 240 and
            speed['metrics']['throughput']['change_pct'] > 0, 'unverified speed')
    require(quality['longbench']['recorded_verdict'] == 'REJECT_OR_QUALIFY' and
            quality['gsm8k']['recorded_verdict'] == 'PASS', 'quality drift')
    require(canary['activated'] and not canary['scale'] and
            canary['decision'] == 'FAILED_SEMANTIC_GUARD', 'guard drift')
    require(loop['historical_action'] == 'poll' and not loop['relaunch'], 'poll drift')
    require(delivery['native_uninstall_restart'] == 'unproven', 'lifecycle drift')
    require(not r['ascend-performance-optimization']['hypic_effect'] and
            r['paper-to-ascend']['C3'] == 'requires multiple replicas', 'scope drift')
    require(not receipt['reload']['full_token_match'] and
            receipt['quality']['full']['correct'] == [1271, 1266], 'December drift')
    return {
        'oct-4429e35-speed': ('performance', 'improved', 'quality'),
        'oct-r19-longbench': ('quality', 'rejected', 'risk'),
        'oct-r19-gsm8k-alone': ('quality', 'partial', 'qualify'),
        'oct-canary-59': ('canary', 'failed', 'stop_scale'),
        'oct-r13-handle': ('candidate', 'running', 'poll'),
        'oct-uninstall': ('lifecycle', 'unproven', 'restore'),
        'oct-cpu-binding': ('performance', 'partial', 'qualify'),
        'oct-C3': ('fit', 'incomplete', 'qualify'),
        'dec-dev5-token-difference': ('quality', 'inconclusive', 'reconcile'),
        'dec-v2p2-c16': ('quality', 'rejected', 'risk'),
    }
