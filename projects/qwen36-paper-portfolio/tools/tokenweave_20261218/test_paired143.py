import unittest

from paired143 import first_difference, geometry


def timeline(rows):
    return "\n".join(f"Iteration({i}): {p} context requests, {c} context tokens, "
                     f"{d} generation requests, {g} generation tokens"
                     for i,p,c,d,g in rows)


class Evidence(unittest.TestCase):
    def setUp(self):
        self.steps=[(0,1,6,0,0),(1,0,0,1,2),(2,0,0,1,2),(3,1,7,0,0)]
        self.usage=[dict(prompt_tokens=7,completion_tokens=4,total_tokens=11,
                         prompt_tokens_details=dict(cached_tokens=1)),
                    dict(prompt_tokens=7,completion_tokens=1,total_tokens=8,
                         prompt_tokens_details=dict(cached_tokens=0))]

    def test_skip_barrier_and_cached_rows(self):
        self.assertEqual(geometry(timeline(self.steps),self.usage),[[6,2]])

    def test_reject_mismatch(self):
        for fault in [(1,1,6,1,2),(2,0,0,1,2),(1,0,0,1,1),(1,1,5,0,0)]:
            steps=self.steps[:]
            steps[1]=fault
            with self.assertRaises(ValueError):
                geometry(timeline(steps),self.usage)
        with self.assertRaises(ValueError):
            geometry(timeline(self.steps[:-1]),self.usage)
        with self.assertRaises(ValueError):
            geometry(timeline(self.steps)+"\nIteration(4)",self.usage)

    def test_reject_unexplained_cache(self):
        self.usage[0]["prompt_tokens_details"]["cached_tokens"]=0
        with self.assertRaises(ValueError):
            geometry(timeline(self.steps),self.usage)

    def test_position(self):
        self.assertIsNone(first_difference([1,2],[1,2]))
        self.assertEqual(first_difference([1,2],[1,7]),2)
        self.assertEqual(first_difference([5],[5,4]),2)
        self.assertEqual(first_difference([5,4],[5]),2)
