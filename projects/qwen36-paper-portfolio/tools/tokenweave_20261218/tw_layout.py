"""One physical placement on an already admitted full synchronous MTP1 step.

The scheduler plan, previous-step maps and all request contents are read-only.
No reference run, request numbers, prompt files or HTTP ordering are consulted.
"""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from tw_observe import digest
from tw_capture import physical, sha

FILES = {
    "vllm_ascend.worker.block_table":"215305c699a9df9c118f47c6f7b71d8457ef54e98b5b8571536fd373de7b21ed",
    "vllm_ascend.worker.model_runner_v1":"7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e",
    "vllm.v1.worker.gpu_model_runner":"87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51",
    "vllm_ascend.worker.npu_input_batch":"091187802ece762ecd8a18b1b269dab254f48bf7decc926933cb496ffaf1b870",
    "vllm.v1.worker.gpu_input_batch":"18cf455c9d0eea61cc581c7932f2e6cd09786914e82dd35eef1c1430da359a0f",
}


def check(condition,message):
    if not condition:
        raise RuntimeError("layout: "+message)


def plan(out):
    return (tuple(out.num_scheduled_tokens.items()),
            tuple((k,tuple(v)) for k,v in out.scheduled_spec_decode_tokens.items()),
            out.total_num_scheduled_tokens)


def state(batch,rid,index,draft,length):
    """Check all active token rows and block groups in host memory only."""
    start = int(batch.num_computed_tokens_cpu[index])
    accepted = int(batch.num_accepted_tokens_cpu[index])
    scheduled = tuple(int(t) for t in batch.spec_token_ids[index])
    end = int(batch.num_tokens_no_spec[index])
    check(batch.req_id_to_index[rid]==index and int(batch.num_prompt_tokens[index])==length
          and scheduled==(draft,) and end==start+1 and accepted in (1,2),"MTP1 state")
    active = batch.token_ids_cpu[index,:end+1]
    output = batch.req_output_token_ids[index]
    check(int(active[end])==draft and len(output)==end-length and
          int(active[start])==int(output[-1]),"token or draft binding")
    blocks = []
    for table in batch.block_table.block_tables:
        n = int(table.num_blocks_per_row[index])
        blocks.append((n,table.get_numpy_array()[index,:n].tobytes()))
    check(blocks,"empty block table")
    return ((start,accepted,digest([int(active[start])]),digest([draft])),
            sha256(active.tobytes()).digest(),sha256(batch.is_token_ids[index,:end+1].tobytes()).digest(),
            digest(output),tuple(blocks))


def place(runner,out,length):
    if hasattr(runner,"_tw_layout_done"):
        return None
    b = runner.input_batch
    ids = tuple(b.req_ids)
    if len(ids)!=32:
        return None
    counts,drafts = out.num_scheduled_tokens,out.scheduled_spec_decode_tokens
    if (len(set(ids))!=32 or set(ids)!=set(counts) or set(ids)!=set(drafts)
            or out.total_num_scheduled_tokens!=64 or any(
                counts[k]!=2 or len(drafts[k])!=1 or int(b.num_computed_tokens_cpu[i])<length
                or int(b.num_prompt_tokens[i])!=length for i,k in enumerate(ids))):
        return None
    check(not runner.use_async_scheduling and not getattr(runner,"use_async_spec_decode",False)
          and runner.num_spec_tokens==1 and runner.cache_config.mamba_cache_mode=="align"
          and not getattr(b,"use_replayssm",False) and not b.is_pooling_model,"unexpected runner")
    # Synchronous scheduling still uses a nonblocking D2H copy of accepted counts.
    # Fence that copy before touching their old rows, never remap them a second time.
    check(runner.num_accepted_tokens_event is not None,"missing D2H event")
    runner.num_accepted_tokens_event.synchronize()
    prompts = {k:runner.requests[k].prompt_token_ids for k in ids}
    check(all(p is not None and len(p)==length for p in prompts.values()),"unknown prompt")
    keys = {k:digest(p) for k,p in prompts.items()}
    snapshot = plan(out)
    prior = dict(b.prev_req_id_to_index or {})
    previous = b.prev_sampled_token_ids
    before = {k:state(b,k,i,int(drafts[k][0]),length) for i,k in enumerate(ids)}
    target = tuple(sorted(ids,key=keys.__getitem__))
    swaps = 0
    for i,k in enumerate(target):
        j = b.req_id_to_index[k]
        if i!=j:
            b.swap_states(i,j)
            swaps += 1
    check(tuple(b.req_ids)==target and plan(out)==snapshot and
          dict(b.prev_req_id_to_index or {})==prior and b.prev_sampled_token_ids is previous,
          "scheduler plan or previous-step map changed")
    after = {k:state(b,k,i,int(drafts[k][0]),length) for i,k in enumerate(target)}
    check(before==after,"token, accepted-count or KV/SSM row drift")
    runner._tw_layout_done = True
    return dict(before=[keys[k] for k in ids],after=[keys[k] for k in target],swaps=swaps,
                states=[before[k][0] for k in target],groups=len(b.block_table.block_tables),
                state_equal=True,plan_equal=True)


def register():
    if not os.getenv("Q38_LAYOUT"):
        return
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner._may_reorder_batch
    if getattr(old,"_tw_layout",False):
        return
    root = Path(os.environ["Q38_LAYOUT"])
    length = int(os.environ["Q38_OBSERVE_LENGTH"])
    check(length in (32768,65536),"prompt length")

    @wraps(old)
    def reorder(self,scheduler_output):
        result = old(self,scheduler_output)
        if len(self.input_batch.req_ids)==32 and not getattr(self,"_tw_api_checked",False):
            check(all(m in sys.modules and sha(sys.modules[m].__file__)==pin
                      for m,pin in FILES.items()),"installed API drift")
            self._tw_api_checked = True
        event = place(self,scheduler_output,length)
        if event is not None:
            rank = torch.distributed.get_rank()
            logical = torch.npu.current_device()
            event.update(rank=rank,physical=physical(logical),logical=logical,pid=os.getpid(),
                         pins=FILES,source=sha(__file__),length=length)
            with (root/f"layout-{rank}.json").open("x",encoding="utf-8") as fp:
                json.dump(event,fp,separators=(",",":"))
        return result

    reorder._tw_layout = True
    NPUModelRunner._may_reorder_batch = reorder
