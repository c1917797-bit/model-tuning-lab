"""Read only completed Q64 pairs, one frozen native arm per candidate. Never write scores."""
import json
import sys
import measure252 as m


def partial(count):
    m.check(1 <= count <= 3, "count")
    ident = m.read(m.CLAIM)
    m.guard(ident["launch"])
    m.check(ident == m.read(m.HERE/"identity.json") and ident["job"] == m.HERE.name, "owner")
    t, plan = m.context(ident["proof"])
    rows = m.archived()
    m.launch_compatibility(t, plan, rows)
    results = []
    for a, key in zip(rows[:count], m.KEYS[:count], strict=True):
        stats, raw = m.score.readback(t, m.q.E/a["owner"]/"native", "A")
        m.check(all(a[k] == v for k,v in stats.items()), "native")
        packet, candidate = m.inspect(t, plan, key, ident["proof"])
        b = packet["row"]
        path = m.HERE/(key+".json")
        m.check(m.read(path) == packet and a["warm_apc"] == b["warm_apc"] and
                a["apc_hit_tokens"] == b["apc_hit_tokens"] == 0 and a["peak_http"] == b["peak_http"] == 32
                and a["round"] == b["round"] and a["protocol"] == b["protocol"]
                and a["inputs"] == b["inputs"] and a["base_env"] == b["base_env"]
                and a["argv"] == b["argv"] and a["wheel"] is None and b["wheel"] == m.WHEEL,
                "binding")
        def public(x):
            return {k:x[k] for k in ("owner","receipt","tree","metrics","wheel","arm","round")}
        metrics = {k: (b["metrics"][k]/a["metrics"][k]-1)*100 for k in
                   ("output_tok_s", "ttft_ms", "tpot_ms", "e2e_ms")}
        comparisons = m.score.qa.compare_streams(t.h.KEYS,raw,candidate)
        results.append(dict(a=public(a),b=public(b),change_pct=metrics,digest=m.digest(path),
                            free=comparisons,goal_wall_ns=a["metrics"]["wall_ns"]/1.1))
    return dict(pairs=results,qualification=ident["proof"],accepted=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(partial(int(sys.argv[1])),sort_keys=True,allow_nan=False))
