"""Regression tests for the boundary between simulation and policy."""
import unittest

from observable_queue import SolverQueue


class SolverQueueTest(unittest.TestCase):
    def test_admission_estimates_do_not_use_hidden_finish_times(self):
        shorter = SolverQueue(1, 60, .30, [75, 55], lambda *_: None)
        longer = SolverQueue(1, 60, .30, [110, 120], lambda *_: None)
        for queue in (shorter, longer):
            queue.enqueue((0,), 0)
            queue.enqueue((1,), 5)
            queue.advance(40)
        self.assertEqual(shorter.wait_estimate(40), longer.wait_estimate(40))
        shorter.advance(80)
        longer.advance(80)
        self.assertNotEqual(shorter.wait_estimate(80), longer.wait_estimate(80))

    def test_callbacks_only_on_completion_in_fcfs_order(self):
        seen = []
        queue = SolverQueue(2, 60, .3, [70, 40, 10, 11],
                            lambda job, start, end: seen.append((job[0], start, end)))
        queue.enqueue((0,), 0)
        queue.enqueue((1,), 15)
        queue.enqueue((2,), 30)
        queue.enqueue((3,), 35)
        queue.advance(54)
        self.assertEqual(seen, [])
        queue.advance(65)
        self.assertEqual(seen, [(1, 15, 55), (2, 55, 65)])
        queue.advance(76)
        self.assertEqual(seen, [(1, 15, 55), (2, 55, 65), (0, 0, 70), (3, 65, 76)])
        self.assertEqual(queue.wait_estimate(76), 0)


if __name__ == "__main__":
    unittest.main()
