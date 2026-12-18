"""Read the three JSON output lines of probe.py from stdin."""
import json, math, statistics, sys
rows = [json.loads(line) for line in sys.stdin if line.startswith('{"m":')]
if [r['m'] for r in rows] != [16,128,512]:
    raise ValueError('incomplete sweep')
for row in rows:
    pairs = row['pairs']
    if (len(pairs)!=40 or any(len(p)!=2 or not all(math.isfinite(x) and x>0 for x in p) for p in pairs)
            or len(row['errors'])!=2 or not all(0<=x<0.002 for x in row['errors'])):
        raise ValueError('invalid timings or correctness')
    stats = [(statistics.median(c), sorted(c)[37]) for c in zip(*pairs)]
    print('M={} relative_L2={} A_median_us={} A_p95_us={} B_median_us={} B_p95_us={}'.format(
        row['m'], row['errors'], *stats[0], *stats[1]))
