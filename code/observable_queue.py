"""FCFS simulation with a causal interface for solver admission."""
from collections import deque
from heapq import heappop, heappush

import numpy as np
from scipy.special import ndtr

class SolverQueue:
    def __init__(self, servers, mean, cv, service, completed):
        self.running = {}
        self.finishes = []
        self.waiting = deque()
        self.idle = list(range(servers))
        self.mean = mean
        self.sigma = np.sqrt(np.log1p(cv ** 2))
        self.service = service
        self.completed = completed

    def _start(self, slot, job, now):
        self.running[slot] = now
        heappush(self.finishes, (now + self.service[job[0]], slot, job, now))

    def advance(self, now):
        while self.finishes and self.finishes[0][0] <= now:
            end, slot, job, start = heappop(self.finishes)
            self.completed(job, start, end)
            del self.running[slot]
            if self.waiting:
                self._start(slot, self.waiting.popleft(), end)
            else:
                self.idle.append(slot)

    def enqueue(self, job, now):
        if self.idle:
            self._start(self.idle.pop(), job, now)
        else:
            self.waiting.append(job)

    def wait_estimate(self, now):
        # Conditional residual service of a running job given its observable age.
        # Hidden sampled completion times are confined to the event simulator.
        availability = [0.0] * len(self.idle)
        for start in self.running.values():
            age = now - start
            if age <= 0:
                residual = self.mean
            elif self.sigma == 0:
                residual = max(0.0, self.mean - age)
            else:
                z = (np.log(self.mean / age) - self.sigma ** 2 / 2) / self.sigma
                residual = self.mean * ndtr(z + self.sigma) / max(ndtr(z), 1e-300) - age
            availability.append(max(0.0, residual))
        for _ in self.waiting:
            slot = int(np.argmin(availability))
            availability[slot] += self.mean
        return min(availability)
