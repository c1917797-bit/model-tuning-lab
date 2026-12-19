"""Mixed-step opportunity estimates. Q64 has no measured GEMM time fraction."""
from json import dumps

# Workload seconds, mixed seconds, mixed count, eligible count, post-APC rows.
DATA = {"Q32": (123.856, 87.719, 70, 68, 532480),
        "Q64": (433.239, 363.740, 297, 272, 2097152)}


def estimate(wall, mixed, count, hits, rows):
    saved = wall * (1 - 1 / 1.30)
    positions = 63 * hits
    wide = 0.38495  # Historical M3616 only. This is a sensitivity scenario.
    ffn = (118.13 + 56.20) / 249.805 * wide
    return dict(target_saved_seconds=saved, target_mixed_fraction=saved / mixed,
                target_ms_per_mixed=saved * 1000 / count,
                target_ms_per_eligible={str(g): wall * (1 - 1 / (1 + g / 100)) * 1000 / positions
                                        for g in (1, 30)},
                ffn_context_pflop_per_rank=rows * 64 * 2 * 5120 * (8704 + 4352) / 1e15,
                if_old_m3616_fractions_held=dict(
                    gate_up_plus_down_seconds=mixed * ffn,
                    wide_seconds=mixed * wide,
                    required_wide_speedup=mixed * wide / (mixed * wide - saved)))


if __name__ == "__main__":
    print(dumps({key: estimate(*values) for key, values in DATA.items()}, indent=2))
