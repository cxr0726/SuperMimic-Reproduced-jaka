"""PartyMimic's cluster-balanced, return-prioritized and failure reset shares.

Algorithm adapted from Roboparty/PartyMimic (MIT), commit 8ee98945,
src/partymimic/env.py. The motion command supplies real completed-episode
targets. Reset eligibility and clip boundaries follow this repository's H32
contract, rather than PartyMimic's unrestricted final-bin reset behavior.
"""

# MIT License
#
# Copyright (c) 2026 PartyMimic authors
# Copyright (c) 2026 Fuyi Chen (BlinkMimic, from which this software is derived)
# Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which BlinkMimic is derived)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class PartyResetSamplerCfg:
    clusters: int = 24
    cluster_power: float = 0.0
    failure_share: float = 0.3
    uniform_ratio: float = 0.5
    hard_ratio: float = 0.4
    memory_ratio: float = 0.1
    softmax_temp: float = 25.0
    return_ema: float = 0.2
    memory_ema: float = 0.001
    failure_ema: float = 0.1
    failure_decay: float = 0.999


def _tensor_hash(value):
    if value is None:
        return None
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class PartyResetSampler:
    """Statistics updated once per vector of completed physical episodes.

    Imagined terminations never enter this table. ``reset_probabilities`` is
    called once per nonempty reset batch, matching PartyMimic's eager sampler
    memory clock. Reading ``probabilities`` does not advance that clock.
    """

    def __init__(self, cfg: PartyResetSamplerCfg, *, bin_clip, sampleable_bins,
                 cluster_labels, g_max: float, features=None):
        if isinstance(cfg.clusters, bool) or not isinstance(cfg.clusters, int) or cfg.clusters < 0:
            raise ValueError("Party sampler clusters must be a nonnegative integer")
        scalars = [getattr(cfg, name) for name in asdict(cfg) if name != "clusters"]
        if not all(math.isfinite(x) for x in [*scalars, g_max]) or g_max <= 0:
            raise ValueError("Party sampler parameters must be finite and g_max positive")
        if not 0 <= cfg.cluster_power <= 1 or not 0 <= cfg.failure_share <= 1:
            raise ValueError("Party sampler cluster_power and failure_share must lie in [0, 1]")
        if min(cfg.uniform_ratio, cfg.hard_ratio, cfg.memory_ratio, cfg.softmax_temp) < 0:
            raise ValueError("Party sampler mixture and temperature must be nonnegative")
        if not math.isclose(cfg.uniform_ratio + cfg.hard_ratio + cfg.memory_ratio, 1., abs_tol=1e-7):
            raise ValueError("Party sampler base mixture weights must sum to one")
        if not all(0 < x <= 1 for x in (cfg.return_ema, cfg.memory_ema, cfg.failure_ema, cfg.failure_decay)):
            raise ValueError("Party sampler EMA weights and failure decay must lie in (0, 1]")
        if (bin_clip.ndim != 1 or bin_clip.dtype != torch.long or bin_clip.numel() < 1
                or sampleable_bins.shape != bin_clip.shape or sampleable_bins.dtype != torch.bool
                or cluster_labels.shape != bin_clip.shape or cluster_labels.dtype != torch.long
                or sampleable_bins.device != bin_clip.device or cluster_labels.device != bin_clip.device):
            raise ValueError("Party sampler bin mapping, eligibility and clusters have incompatible shape/dtype/device")
        if bool((bin_clip < 0).any()) or bool((bin_clip[1:] < bin_clip[:-1]).any()):
            raise ValueError("Party sampler bin clips must be nonnegative and ordered")
        if not bool(sampleable_bins.any()):
            raise ValueError("Party sampler needs at least one eligible reset bin")
        if bool((cluster_labels[sampleable_bins] < 0).any()) or bool((cluster_labels[~sampleable_bins] != -1).any()):
            raise ValueError("Party sampler cluster labels must cover exactly the eligible bins")
        if bool((cluster_labels >= max(cfg.clusters, 1)).any()):
            raise ValueError("Party sampler cluster label exceeds requested cluster count")
        if features is not None and (features.shape != (bin_clip.numel(), 5) or not bool(torch.isfinite(features).all())):
            raise ValueError("Party sampler features must be a finite bin-by-five tensor")
        self.cfg, self.g_max = cfg, float(g_max)
        self.bin_clip = bin_clip.clone()
        self.sampleable_bins = sampleable_bins.clone()
        self.cluster_labels = cluster_labels.clone()
        self.features = features.clone() if features is not None else None
        self.uniform = sampleable_bins.float() / sampleable_bins.sum()
        labels = cluster_labels[sampleable_bins]
        counts = torch.bincount(labels, minlength=max(cfg.clusters, 1)).float()
        mass = torch.where(counts > 0, counts.clamp_min(1).pow(cfg.cluster_power), 0.)
        self.cluster_probabilities = torch.zeros_like(self.uniform)
        self.cluster_probabilities[sampleable_bins] = (mass / mass.sum())[labels] / counts[labels]
        # Failure locations may be in an excluded tail. Project their preceding
        # bin to the nearest eligible predecessor in the SAME clip. A clip
        # without any admissible reset contributes no failure reset mass.
        index = torch.arange(bin_clip.numel(), device=bin_clip.device)
        prev = (index - 1).clamp_min(0)
        candidate = torch.where(bin_clip[prev] == bin_clip, prev, index)
        legal = sampleable_bins.nonzero().flatten()
        rank = torch.searchsorted(legal, candidate, right=True) - 1
        projected = legal[rank.clamp_min(0)]
        valid = (rank >= 0) & (bin_clip[projected] == bin_clip)
        self.failure_reset_bins = torch.where(valid, projected, -1)
        self._failure_valid = valid
        self._failure_indices = self.failure_reset_bins.clamp_min(0)
        self._contract = {
            "algorithm_config": asdict(cfg), "g_max": self.g_max,
            "cluster_labels_sha256": _tensor_hash(cluster_labels),
            "sampleable_bins_sha256": _tensor_hash(sampleable_bins),
            "failure_reset_bins_sha256": _tensor_hash(self.failure_reset_bins),
            "features_sha256": _tensor_hash(features),
            "feature_schema": "partymimic_height_height_std_log_root_xy_speed_abs_world_omega_z_log_joint_speed_v1",
            "clustering": "eligible_bins_standardized_lloyd50_seed0_empty_centers_retained",
            "failure_location": "pre_transition_frame_bin",
            "failure_predecessor": "previous_bin_projected_to_same_clip_eligible_predecessor",
            "memory_clock": "nonempty_reset_batch",
            "failure_decay_clock": "nonempty_completed_episode_batch",
            "failure_timeout_precedence": "physical_termination",
        }
        self.value = torch.zeros_like(self.uniform)
        self.memory = self.uniform.clone()
        self.failure = torch.zeros_like(self.uniform)
        self.reset_count = torch.zeros_like(bin_clip)
        self.episode_count = torch.zeros_like(bin_clip)
        self.probabilities = torch.zeros_like(self.uniform)
        self.num_updates = 0
        self.num_samples = 0
        self.probabilities.copy_(self._distribution())

    def contract(self):
        # Do not expose nested mutable config dictionaries owned by the sampler.
        return {**self._contract, "algorithm_config": dict(self._contract["algorithm_config"])}

    def _hard(self):
        return torch.softmax((-self.cfg.softmax_temp * self.value / self.g_max).masked_fill(
            ~self.sampleable_bins, -torch.inf), 0)

    def failure_distribution(self):
        weights = torch.zeros_like(self.failure).scatter_add_(
            0, self._failure_indices, torch.where(self._failure_valid, self.failure, 0.))
        return weights / weights.sum().clamp_min(1e-6)

    def _distribution(self, hard=None):
        cfg = self.cfg
        hard = self._hard() if hard is None else hard
        base = (cfg.uniform_ratio * self.cluster_probabilities + cfg.hard_ratio * hard
                + cfg.memory_ratio * self.memory / self.memory.sum())
        fail = self.failure_distribution()
        result = (1 - cfg.failure_share) * base + cfg.failure_share * torch.where(fail.sum() > 0, fail, base)
        return result / result.sum()

    @torch.no_grad()
    def reset_probabilities(self):
        hard = self._hard()
        self.memory.lerp_(hard, self.cfg.memory_ema)
        self.probabilities.copy_(self._distribution(hard))
        self.num_samples += 1
        return self.probabilities

    @torch.no_grad()
    def record_resets(self, bins):
        self.reset_count.scatter_add_(0, bins, torch.ones_like(bins))

    @torch.no_grad()
    def update_episodes(self, start_bins, end_bins, targets, terminated):
        if not (start_bins.ndim == 1 and end_bins.shape == start_bins.shape
                and targets.shape == start_bins.shape and terminated.shape == start_bins.shape):
            raise ValueError("Party episode statistics must be matching vectors")
        if start_bins.numel() == 0:
            return
        torch._assert_async(torch.isfinite(targets).all(), "Party sampler episode targets must be finite")
        # Fixed-size scatter reductions average duplicate episodes first, then
        # apply a SINGLE EMA per observed bin, as in PartyMimic _bin_ema.
        returns = targets.to(self.value)
        count = torch.zeros_like(self.value).scatter_add_(0, start_bins, torch.ones_like(returns))
        self.episode_count.add_(count.long())
        total = torch.zeros_like(self.value).scatter_add_(0, start_bins, returns)
        self.value.copy_(torch.where(count > 0, torch.lerp(self.value, total / count.clamp_min(1), self.cfg.return_ema), self.value))
        count = torch.zeros_like(self.failure).scatter_add_(0, end_bins, torch.ones_like(returns))
        total = torch.zeros_like(self.failure).scatter_add_(0, end_bins, terminated.to(self.failure))
        decayed = self.failure * self.cfg.failure_decay
        self.failure.copy_(torch.where(count > 0, torch.lerp(decayed, total / count.clamp_min(1), self.cfg.failure_ema), decayed))
        self.num_updates += 1

    @torch.no_grad()
    def reset(self):
        self.value.zero_()
        self.memory.copy_(self.uniform)
        self.failure.zero_()
        self.reset_count.zero_()
        self.episode_count.zero_()
        self.num_updates = self.num_samples = 0
        self.probabilities.copy_(self._distribution())

    def state_dict(self):
        return {"version": 1, "contract": self.contract(), "num_updates": self.num_updates,
                "num_samples": self.num_samples,
                "cluster_labels": self.cluster_labels.clone(),
                "features": self.features.clone() if self.features is not None else None,
                **{name: getattr(self, name).clone() for name in (
                    "value", "memory", "failure", "probabilities", "reset_count", "episode_count")}}

    def validate_state_dict(self, state):
        if (not isinstance(state, Mapping) or type(state.get("version")) is not int
                or state.get("version") != 1 or state.get("contract") != self.contract()):
            raise ValueError("Party sampler checkpoint contract differs from runtime")
        labels = state.get("cluster_labels")
        if (not isinstance(labels, torch.Tensor) or labels.dtype != self.cluster_labels.dtype
                or labels.shape != self.cluster_labels.shape
                or not torch.equal(labels.to(self.cluster_labels.device), self.cluster_labels)):
            raise ValueError("Party sampler checkpoint cluster_labels differ from runtime")
        features = state.get("features")
        if self.features is None:
            if features is not None:
                raise ValueError("Party sampler checkpoint features differ from runtime")
        elif (not isinstance(features, torch.Tensor) or features.dtype != self.features.dtype
              or features.shape != self.features.shape
              or not torch.equal(features.to(self.features.device), self.features)):
            raise ValueError("Party sampler checkpoint features differ from runtime")
        for key in ("num_updates", "num_samples"):
            if isinstance(state.get(key), bool) or not isinstance(state.get(key), int) or state[key] < 0:
                raise ValueError(f"Party sampler checkpoint {key} is invalid")
        converted = {}
        for key in ("value", "memory", "failure", "probabilities", "reset_count", "episode_count"):
            value, target = state.get(key), getattr(self, key)
            if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Party sampler checkpoint {key} has incompatible shape/dtype")
            value = value.to(target)
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Party sampler checkpoint {key} contains nonfinite values")
            if key != "value" and bool((value < 0).any()):
                raise ValueError(f"Party sampler checkpoint {key} must be nonnegative")
            if key in ("memory", "probabilities") and (
                not bool(torch.isclose(value.sum(), value.new_tensor(1.), atol=2e-5, rtol=2e-5))
                or bool((value[~self.sampleable_bins] != 0).any())
            ):
                raise ValueError(f"Party sampler checkpoint {key} has invalid probability support")
            if key == "failure" and bool((value > 1).any()):
                raise ValueError("Party sampler checkpoint failure must lie in [0, 1]")
            converted[key] = value
        return converted

    @torch.no_grad()
    def load_state_dict(self, state):
        converted = self.validate_state_dict(state)
        for key, value in converted.items():
            getattr(self, key).copy_(value)
        self.num_updates, self.num_samples = state["num_updates"], state["num_samples"]
