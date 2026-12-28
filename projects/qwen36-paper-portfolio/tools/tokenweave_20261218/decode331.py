"""Audit mixed-step decode prefixes under the FIFO hypothesis, using S330 as a control."""
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import sys

from context329 import audit, need, read
from stripe327 import cuts

PIN = "b012b7c304ddc6169486a90f2ae6ea067ed1fd9620ba92b57502b3574311cf54"


def zone0(step):
    # All decode rows in the first K64 zone, regardless of slot order within that prefix.
    pre, rows, active, width = step
    n = rows+width
    return bool(pre and active and width and n>=96 and 5120*width<=cuts(n)[1])


def room(items,j):
    step,_,_,n = items[j]
    end = next((i for i,x in enumerate(items) if x[0]>step),len(items))
    if end == len(items):
        return "all"
    _,a,b,_ = items[end]
    return "fits_one_more" if n+b-a<=8064 else "budget"


class Track:
    def __init__(self):
        self.by_arm = {k:dict(follow=Counter(),suffix=Counter(),on_loss=[],slots=Counter())
                       for k in ("32","64")}

    def __call__(self,k,first,j,tag,a,b,layouts,u,v,lost):
        dst = self.by_arm[k]
        left,right = [z[j] for z in layouts]
        if len(layouts[0])>1 and layouts[0][0][0]==layouts[1][0][0]==0:
            # One record per packet, second step of solo-first cases only.
            if j==1 and left[0]==right[0]==1:
                key = "/".join(room(z,1) for z in layouts)
                dst["slots"][key] += 1
        if lost:
            dst["on_loss"].append(dict(ordinal=first+j,
                                      second=[room(z,1) if z[1][0]==1 else "initial_multi"
                                              for z in layouts]))
        if tag!="same_span_height" or u==v:
            return
        i = left[0]
        if right[0]!=i or a[:i+1]!=b[:i+1]:
            dst["follow"]["prior_different"]+=1
            return
        dst["follow"]["aligned"]+=1
        need(i+1<len(a) and i+1<len(b),"no decode step")
        x,y = a[i+1],b[i+1]
        dst["follow"]["same_next"] += int(x==y)
        dst["follow"]["both_mixed"] += int(bool(x[0] and x[2] and y[0] and y[2]))
        dst["follow"]["both_zone_zero"] += int(zone0(x) and zone0(y))
        dst["follow"]["both_zone_zero_solo"] += int(zone0(x) and zone0(y) and x[2]==y[2]==1)
        pos = next(t for t,(left_id,right_id) in enumerate(zip_longest(u,v),1) if left_id!=right_id)
        dst["suffix"]["token_1" if pos==1 else "token_2_or_3" if pos<=3 else "after_3"] += 1


def run(l,review,home,control):
    track = Track()
    repeated = audit(l,review,home,include_apc=True,observer=track)
    need(json.loads(json.dumps(repeated))==read(control,PIN),"S330 replay")
    return dict(profiles=track.by_arm,observed_rank_order=False,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True))
