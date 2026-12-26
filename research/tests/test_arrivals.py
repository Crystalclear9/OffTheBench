"""Open-loop release tests without experiment or model calls."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from runtime.batch import arrival_times, run_batch
from runtime.sandbox import Pool


class Arrivals(unittest.IsolatedAsyncioTestCase):
    def test_offline_capacity(self):
        with patch("runtime.sandbox.sys.platform", "linux"), patch(
            "runtime.sandbox.os.sched_getaffinity", return_value=set(range(8)), create=True
        ):
            self.assertEqual(Pool(2, threads=4).offline_pool().slots, 2)
            self.assertEqual(Pool(2, threads=5).offline_pool().slots, 1)
            self.assertEqual(Pool(1, threads=2).offline_pool().slots, 1)
            self.assertEqual(Pool(8, threads=1).offline_pool().slots, 2)
            with self.assertRaises(ValueError):
                Pool(1).offline_pool(2)

    async def test_lazy_creation_and_offline_pool(self):
        order, online, offline = [], object(), object()
        def project(case, library, pool, key, *, full_data):
            self.assertFalse(full_data)
            self.assertIs(pool, online)
            order.append(("create", case))
            return SimpleNamespace(instance=case, event=Mock())

        async def work(p, team, deadline):
            return p.instance

        async def finish(p, team, result, deadline, *, audit, evaluation_timeout):
            self.assertIs(p.pool, offline)
            order.append(("evaluate", result))
            return result

        with (patch("runtime.batch.Project", project), patch("runtime.batch.deliver", work),
              patch("runtime.batch.signing_key", return_value=b"key") as key,
              patch("runtime.batch.evaluate", finish)):
            for audit in ("quick", "sample", "full"):
                order.clear()
                result = await run_batch(["late", "early"], None, online, object(),
                                         arrivals=[0.06, 0], audit=audit, evaluation_pool=offline)
                self.assertEqual(result, ["late", "early"])
                self.assertEqual(order[0], ("create", "early"))
                self.assertEqual(order[1], ("create", "late"))
            self.assertEqual(key.call_count, 3)

    def test_plans(self):
        self.assertEqual(arrival_times(3, None), [0, 0, 0])
        self.assertEqual(arrival_times(3, {"interval_s": 4}), [0, 4, 8])
        self.assertEqual(arrival_times(5, {"interval_s": 4, "burst": 2}), [0, 0, 4, 4, 8])
        self.assertEqual(arrival_times(3, [3, 0, 5]), [3, 0, 5])
        plan = dict(rate=0.4, seed=23)
        times = arrival_times(5, plan)
        self.assertEqual(times, arrival_times(5, plan))
        self.assertEqual(sorted(times), times)
        self.assertNotEqual(times, arrival_times(5, dict(plan, seed=24)))
        for invalid in ([0], [0, -1], dict(rate=0), dict(interval_s=2, burst=0)):
            with self.assertRaises(ValueError):
                arrival_times(2, invalid)

    async def test_later_project_can_start_before_the_first_finishes(self):
        started = asyncio.Event()
        order = []

        async def work(p, team, deadline):
            order.append(p.instance)
            if p.instance == "first":
                await asyncio.wait_for(started.wait(), 2)
            else:
                started.set()
            return p.arrival

        async def finish(p, team, result, deadline, *, audit, evaluation_timeout):
            return result

        def project(case, *_, full_data):
            self.assertTrue(full_data)
            return SimpleNamespace(instance=case, event=Mock())

        with (patch("runtime.batch.Project", project), patch("runtime.batch.deliver", work),
              patch("runtime.batch.evaluate", finish)):
            rows = await run_batch(["first", "second"], None, None, full_data=True, arrivals=[0, 0.01])
        self.assertEqual(order, ["first", "second"])
        self.assertEqual([r["planned_s"] for r in rows], [0, 0.01])
        self.assertGreaterEqual(rows[1]["actual_s"], 0.009)
