"""PartyMimic's five reference-motion features and diversity reset clusters.

Features follow PartyMimic ``motion.py`` at commit
``8ee98945a36b4c4bd4288ba686989ec2029b3112``. The reductions use this
library's actual bin mapping, including merged tails, and read references in
bounded chunks so a compact FP16 library is never expanded in full. Feature
reductions and clustering run on the CPU to avoid nondeterministic CUDA atomic
reductions changing the sampler's checkpoint fingerprints on reconstruction.
"""

# Adapted from PartyMimic under the MIT License:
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
import json
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from supermimic.envs.mdp.motion_library import MotionLibrary


REFERENCE_CHUNK_FRAMES = 65_536


@torch.no_grad()
def motion_reference_digest(library: MotionLibrary) -> str:
    """SHA-256 of stored reference shape, dtype and row-ordered raw bytes.

    This fingerprints the compact tensor without a full CPU copy or FP32
    expansion. Bin/clip layout is deliberately separate: sampler contracts must
    bind those as well. Libraries exposing only ``ref`` use that accessor's
    state representation as a fallback, with the same chunk bound.
    """
    num_frames = int(library.num_frames)
    if num_frames < 1:
        raise ValueError("reference digest needs at least one reference frame")
    digest = hashlib.sha256()
    raw = getattr(library, "_ref", None)
    if raw is not None:
        if not isinstance(raw, torch.Tensor) or raw.ndim != 2 or raw.shape[0] != num_frames:
            raise ValueError("stored reference must be a frame-major tensor")
        shape, dtype = list(raw.shape), str(raw.dtype)
        chunks = (raw[start:start + REFERENCE_CHUNK_FRAMES]
                  for start in range(0, num_frames, REFERENCE_CHUNK_FRAMES))
    else:
        device = torch.device(library.device)

        def read(start):
            frame = torch.arange(start, min(start + REFERENCE_CHUNK_FRAMES, num_frames), device=device)
            reference = library.ref(frame)
            return torch.cat((reference.root_pos_w, reference.root_quat_w, reference.joint_pos,
                              reference.root_lin_vel_w, reference.root_ang_vel_w,
                              reference.joint_vel), dim=-1)

        first = read(0)
        shape, dtype = [num_frames, first.shape[-1]], str(first.dtype)

        def references():
            yield first
            for start in range(REFERENCE_CHUNK_FRAMES, num_frames, REFERENCE_CHUNK_FRAMES):
                yield read(start)

        chunks = references()
    header = {"format": "supermimic.reference_tensor.sha256.v1", "shape": shape, "dtype": dtype}
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    for chunk in chunks:
        # uint8 also supports dtypes NumPy cannot represent (for example BF16).
        block = chunk.detach().to(device="cpu").contiguous().view(torch.uint8)
        digest.update(block.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def build_motion_clusters(
    library: MotionLibrary,
    k: int = 24,
    iters: int = 50,
    seed: int = 0,
    sampleable_bins: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return all-bin labels and raw ``(num_bins, 5)`` motion features.

    The columns are mean root height, its population standard deviation,
    ``log1p(mean horizontal root speed)``, mean absolute world-z angular
    velocity, and ``log1p(mean joint-velocity norm)``. Features are standardized
    over eligible bins only, using PartyMimic's sample standard deviation.
    Ineligible labels are -1. Empty clusters retain their previous centers.
    Initialization uses a private CPU generator and never consumes global RNG.
    All fitting arithmetic runs on the CPU; returned tensors use the library's
    device. Persist the returned labels/features for exact cross-machine resume,
    where BLAS implementations can differ even with the same reference data.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("motion cluster count k must be a positive integer")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("motion clustering iters must be a positive integer")
    num_bins, num_frames = int(library.num_bins), int(library.num_frames)
    if num_bins < 1 or num_frames < 1:
        raise ValueError("motion clustering needs nonempty reference bins and frames")
    device = torch.device(library.device)
    if sampleable_bins is None:
        eligible = torch.ones(num_bins, dtype=torch.bool)
    else:
        if sampleable_bins.dtype != torch.bool or sampleable_bins.shape != (num_bins,):
            raise ValueError("sampleable_bins must be a boolean vector with one entry per bin")
        eligible = sampleable_bins.to(device="cpu")
    count_eligible = int(eligible.sum().item())
    if count_eligible < 1:
        raise ValueError("motion clustering needs at least one sampleable bin")

    # Accumulate z, z², horizontal speed, |world yaw rate|, joint speed and count.
    sums = torch.zeros(num_bins, 6, dtype=torch.float32)
    for start in range(0, num_frames, REFERENCE_CHUNK_FRAMES):
        frame = torch.arange(start, min(start + REFERENCE_CHUNK_FRAMES, num_frames), device=device)
        reference = library.ref(frame)
        # Transfer only the needed reference columns, then compute norms on CPU
        # as well so the feature values do not depend on the library's device.
        z = reference.root_pos_w[:, 2].to(device="cpu", dtype=torch.float32)
        linear_xy = reference.root_lin_vel_w[:, :2].to(device="cpu", dtype=torch.float32)
        omega_z = reference.root_ang_vel_w[:, 2].to(device="cpu", dtype=torch.float32)
        joint_velocity = reference.joint_vel.to(device="cpu", dtype=torch.float32)
        values = torch.stack((
            z, z.square(), linear_xy.norm(dim=-1), omega_z.abs(),
            joint_velocity.norm(dim=-1), torch.ones_like(z),
        ), dim=-1)
        sums.index_add_(0, library.bin_of_frame(frame).cpu(), values)
    counts = sums[:, 5]
    if bool((counts <= 0).any()):
        raise ValueError("motion bins must each contain at least one reference frame")
    means = sums[:, :5] / counts[:, None]
    features = torch.stack((
        means[:, 0], (means[:, 1] - means[:, 0].square()).clamp_min(0).sqrt(),
        means[:, 2].log1p(), means[:, 3], means[:, 4].log1p(),
    ), dim=-1)
    if not bool(torch.isfinite(features).all()):
        raise ValueError("motion clustering reference features must be finite")

    selected = features[eligible]
    correction = 1 if count_eligible > 1 else 0
    x = (selected - selected.mean(0)) / selected.std(0, correction=correction).clamp_min(1e-6)
    cluster_count = min(k, count_eligible)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randperm(count_eligible, generator=generator)[:cluster_count]
    centers = x[initial].clone()
    for _ in range(iters):
        assigned = torch.cdist(x, centers).argmin(1)
        cluster_sum = torch.zeros_like(centers).index_add_(0, assigned, x)
        cluster_size = torch.zeros(cluster_count, dtype=x.dtype).index_add_(
            0, assigned, torch.ones(count_eligible, dtype=x.dtype),
        )
        centers = torch.where(
            cluster_size[:, None] > 0,
            cluster_sum / cluster_size[:, None].clamp_min(1),
            centers,
        )
    labels = torch.full((num_bins,), -1, dtype=torch.long)
    labels[eligible] = torch.cdist(x, centers).argmin(1)
    return labels.to(device), features.to(device)
