"""UCB-AIR: UCB with the Arm-Increasing Rule (Wang, Audibert & Munos 2008).

Infinitely-many-armed bandit strategy for a reservoir of arms whose mean-reward
tail satisfies  P(mu >= mu* - x) = Theta(x^beta)  near the top (the beta-
regularity used throughout the IMAB literature).  It has two moving parts:

  1. Arm-Increasing Rule (AIR).  Rather than reveal all (infinitely many) arms,
     keep an *active set* whose size grows with time (Wang et al. 2008, Sec. 3):

         K(t) = ceil( t ** (beta / 2) )               if beta < 1 and mu* < 1
         K(t) = ceil( t ** (beta / (beta + 1)) )      otherwise

     Here beta is the tail index of the reservoir, NOT the exponent of IMOSS's
     schedule t**beta: beta = 1 gives K(t) = ceil(sqrt(t)), and the exponent
     grows with beta (2/3 for beta = 2).  Whenever the current step index t
     makes K(t) exceed the number of arms already drawn, we draw a fresh arm
     uniformly from the reservoir and add it to the active set.

  2. UCB-V index on the active set.  Among the active arms, pull the one
     maximising the variance-aware bound

         mu_hat_i + sqrt( 2 * var_i * E_t / n_i ) + 3 * E_t / n_i ,
         E_t = min( log t, 2 * log(10 * log t) ),

     with var_i the empirical variance of arm i.  A never-pulled active arm is
     pulled first, so a newly drawn arm is always tried once immediately --
     this is how AIR injects breadth.

Same generator-based interface as the other baselines (suggest / observe /
best_config).  Rewards are assumed already normalised to [0, 1] by the caller;
the recommendation is the active arm with the highest empirical mean among
those pulled at least once.

Reference: Y. Wang, J.-Y. Audibert, R. Munos, "Algorithms for Infinitely
Many-Armed Bandits", NeurIPS 2008.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)

from imabo.search_space import SearchSpace


class _Arm:
    __slots__ = ("cfg", "key", "n", "sum", "sum_sq")

    def __init__(self, cfg: dict[str, Any], key: tuple):
        self.cfg = cfg
        self.key = key
        self.n = 0  # number of observed rewards
        self.sum = 0.0  # sum of observed rewards
        self.sum_sq = 0.0  # sum of squared observed rewards

    @property
    def mean(self) -> float:
        return self.sum / self.n if self.n > 0 else 0.0

    @property
    def var(self) -> float:
        # empirical variance; 0 for n <= 1 (no dispersion observed yet)
        if self.n == 0:
            return 0.0
        return max(0.0, self.sum_sq / self.n - self.mean**2)


class UCBAIR:
    """UCB with the Arm-Increasing Rule for infinitely-many-armed bandits."""

    def __init__(
        self,
        search_space: dict[str, Any],
        beta: float = 1.0,
        mu_star_is_one: bool = True,
        seed: int | None = 42,
    ):
        """
        Args:
            search_space: repo-style search-space dict.
            beta: tail index of the reservoir, P(mu >= mu* - x) = Theta(x^beta).
                It is not IMOSS's schedule exponent.  K(t) = ceil(t**(beta/2))
                if beta < 1 and not mu_star_is_one, else
                ceil(t**(beta/(beta+1))).  beta=1 is the neutral default
                (uniform-ish reservoir) and gives K(t) = ceil(sqrt(t)) whatever
                mu_star_is_one.
            mu_star_is_one: whether the best mean of the reservoir is 1.  It
                changes K(t) only when beta < 1.
            seed: RNG seed for drawing reservoir arms.
        """
        # A dict, a suggestion function, or a ready-made SearchSpace: the same forms
        # IMABO accepts.
        self.space = (
            search_space
            if isinstance(search_space, SearchSpace)
            else SearchSpace(search_space)
        )
        self.param_names = self.space.names
        self.distributions = self.space.distributions
        self.beta = beta
        self.rng = np.random.default_rng(seed)

        self.arms: list[_Arm] = []
        self.t = 0  # step counter (number of suggest() calls)
        self._pending: _Arm | None = None
        self.mu_star_is_one = mu_star_is_one
        self._seen_keys: set[tuple] = set()

    # -- reservoir ----------------------------------------------------------
    def _draw_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        for name in self.param_names:
            dist = self.distributions[name]
            if isinstance(dist, FloatDistribution):
                if dist.log:
                    cfg[name] = math.exp(
                        self.rng.uniform(math.log(dist.low), math.log(dist.high))
                    )
                else:
                    cfg[name] = self.rng.uniform(dist.low, dist.high)
            elif isinstance(dist, IntDistribution):
                cfg[name] = int(self.rng.integers(dist.low, dist.high + 1))
            elif isinstance(dist, CategoricalDistribution):
                cfg[name] = dist.choices[int(self.rng.integers(len(dist.choices)))]
        return cfg

    def _target_num_arms(self, t: int) -> int:
        t = max(1, t)

        if self.beta < 1.0 and not self.mu_star_is_one:
            exponent = self.beta / 2
        else:
            exponent = self.beta / (self.beta + 1.0)
        return max(1, math.ceil(t**exponent))

    def _maybe_add_arm(self) -> None:
        """Arm-Increasing Rule: grow the active set toward K(t)."""
        target = self._target_num_arms(self.t)
        while len(self.arms) < target:
            cfg = self._draw_config()
            key = self.space.encode(cfg)
            if key in self._seen_keys:
                continue
            self._seen_keys.add(key)
            self.arms.append(_Arm(cfg, key))

    def _exploration_sequence(self, t: int) -> float:
        t = max(3, t)
        log_t = math.log(t)
        lower = 2.0 * math.log(10.0 * log_t)
        return min(log_t, lower)

    # -- generator interface -----------------------------------------------
    def suggest(self) -> dict[str, Any]:
        self.t += 1
        self._maybe_add_arm()
        unpulled = [a for a in self.arms if a.n == 0]
        if unpulled:
            arm = unpulled[0]
        else:
            E_t = self._exploration_sequence(self.t)

            def ucb_v(a: _Arm) -> float:
                return a.mean + math.sqrt(2.0 * a.var * E_t / a.n) + 3.0 * E_t / a.n

            arm = max(self.arms, key=ucb_v)
        self._pending = arm
        return arm.cfg

    def observe(self, reward: float) -> None:
        if self._pending is None:
            raise RuntimeError("observe() called before suggest()")
        self._pending.n += 1
        self._pending.sum += reward
        self._pending.sum_sq += reward**2
        self._pending = None

    @property
    def best_config(self) -> dict[str, Any] | None:
        pulled = [a for a in self.arms if a.n > 0]
        if not pulled:
            return None
        return max(pulled, key=lambda a: a.mean).cfg

    @property
    def best_x(self) -> dict[str, Any] | None:
        return self.best_config


class MOSSAIR(UCBAIR):
    """AIR schedule (same as UCB-AIR) but with the MOSS index instead of UCB-V.

    This isolates the *index* choice: MOSSAIR and UCBAIR draw arms on the
    identical arm-increasing schedule K(t), so any performance difference is
    attributable to MOSS-anytime vs the UCB-V bonus, not to how fast the active
    set grows.  The MOSS bonus is an O(1) radius calibrated for rewards in
    [0, 1] (same assumption the toy harness enforces by normalising).
    """

    def suggest(self) -> dict[str, Any]:
        self.t += 1
        self._maybe_add_arm()

        unpulled = [a for a in self.arms if a.n == 0]
        if unpulled:
            arm = unpulled[0]
        else:
            from imabo import anytime_moss_index

            k = len(self.arms)
            arm = max(
                self.arms,
                key=lambda a: anytime_moss_index(
                    a.mean, n_pulls=a.n, n_arms=k, t=self.t
                ),
            )
        self._pending = arm
        return arm.cfg
