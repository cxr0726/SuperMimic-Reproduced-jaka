"""Diversity clusters retain PartyMimic semantics and compact-library boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from supermimic.envs.mdp.motion_clusters import (
    REFERENCE_CHUNK_FRAMES,
    build_motion_clusters,
    motion_reference_digest,
)
from supermimic.envs.mdp.motion_library import MotionLibrary


def _library(lengths=(21, 19, 17), *, dtype=torch.float32, merge=False, bin_frames=4):
    """Use the real reference split and bin lookup, without loading a robot/FK."""
    library = MotionLibrary.__new__(MotionLibrary)
    library.device = torch.device("cpu")
    library.dtype = torch.float32
    library.num_joints = 3
    library.num_frames = sum(lengths)
    library.clip_start = torch.tensor([sum(lengths[:i]) for i in range(len(lengths))])
    library.clip_len = torch.tensor(lengths)
    library.frame_clip = torch.repeat_interleave(torch.arange(len(lengths)), library.clip_len)
    library.bin_frames = bin_frames
    library.merge_short_tail_bins = merge
    bins = (library.clip_len + bin_frames - 1) // bin_frames
    if merge:
        bins -= ((library.clip_len % bin_frames > 0) & (library.clip_len >= bin_frames)).long()
    library.bins_per_clip = bins
    library.clip_bin_offset = bins.cumsum(0) - bins
    library.num_bins = int(bins.sum())
    frame = torch.arange(library.num_frames, dtype=torch.float32)
    ref = torch.zeros(library.num_frames, 19)
    ref[:, 2] = .5 + .2 * torch.sin(frame / 4) + .003 * frame
    ref[:, 3] = 1
    ref[:, 10] = torch.sin(frame / 7)
    ref[:, 11] = torch.cos(frame / 11)
    ref[:, 12] = 30  # Vertical velocity must not enter horizontal root speed.
    ref[:, 13] = 80  # World x/y rates must not enter world-z angular speed.
    ref[:, 14] = 90
    ref[:, 15] = torch.sin(frame / 3)
    ref[:, 16:] = torch.stack((frame / 10, frame.sin(), frame.cos()), dim=-1)
    library._ref = ref.to(dtype)
    return library


def _party_features(library):
    ref = library.ref(torch.arange(library.num_frames))
    mapping = library.bin_of_frame(torch.arange(library.num_frames))
    result = []
    for b in range(library.num_bins):
        mask = mapping == b
        z = ref.root_pos_w[mask, 2]
        mean_z = z.mean()
        result.append(torch.stack((
            mean_z, (z.square().mean() - mean_z.square()).clamp_min(0).sqrt(),
            ref.root_lin_vel_w[mask, :2].norm(dim=-1).mean().log1p(),
            ref.root_ang_vel_w[mask, 2].abs().mean(),
            ref.joint_vel[mask].norm(dim=-1).mean().log1p(),
        )))
    return torch.stack(result)


def _party_labels(features, k, iters=50, seed=0):
    x = (features - features.mean(0)) / features.std(0).clamp_min(1e-6)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    centers = x[torch.randperm(len(x), generator=generator)[:k]].clone()
    for _ in range(iters):
        labels = torch.cdist(x, centers).argmin(1)
        for j in range(k):
            selected = labels == j
            if selected.any():
                centers[j] = x[selected].mean(0)
    return torch.cdist(x, centers).argmin(1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("merge", [False, True])
def test_features_match_party_formula_and_real_bin_mapping(dtype, merge):
    library = _library(dtype=dtype, merge=merge)
    _, actual = build_motion_clusters(library, k=4)
    torch.testing.assert_close(actual, _party_features(library), atol=3e-6, rtol=3e-5)
    assert actual.dtype == torch.float32
    assert actual.shape == (library.num_bins, 5)


def test_vectorized_lloyd_matches_party_per_cluster_updates():
    library = _library()
    labels, features = build_motion_clusters(library, k=4, seed=13)
    torch.testing.assert_close(labels, _party_labels(features, k=4, seed=13), rtol=0, atol=0)


def test_only_eligible_bins_determine_standardization_and_clusters():
    library = _library(merge=True)
    eligible = torch.arange(library.num_bins) % 3 != 0
    labels, features = build_motion_clusters(library, k=3, seed=5, sampleable_bins=eligible)
    assert (labels[~eligible] == -1).all()
    torch.testing.assert_close(
        labels[eligible], _party_labels(features[eligible], k=3, seed=5), rtol=0, atol=0,
    )
    # Eligibility affects clustering, not the raw feature definition.
    _, unmasked = build_motion_clusters(library, k=3)
    torch.testing.assert_close(features, unmasked, rtol=0, atol=0)


def test_private_initialization_is_repeatable_and_preserves_global_rng():
    library = _library()
    initial = torch.random.get_rng_state().clone()
    first = build_motion_clusters(library, k=4, seed=42)
    second = build_motion_clusters(library, k=4, seed=42)
    assert torch.equal(torch.random.get_rng_state(), initial)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cpu_and_cuda_libraries_have_identical_features_and_labels():
    cpu, cuda = _library(dtype=torch.float16), _library(dtype=torch.float16)
    for name, value in vars(cuda).copy().items():
        if isinstance(value, torch.Tensor):
            setattr(cuda, name, value.cuda())
    cuda.device = torch.device("cuda")
    cpu_labels, cpu_features = build_motion_clusters(cpu, k=4)
    cuda_labels, cuda_features = build_motion_clusters(cuda, k=4)
    assert cuda_labels.is_cuda and cuda_features.is_cuda
    torch.testing.assert_close(cpu_labels, cuda_labels.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cpu_features, cuda_features.cpu(), rtol=0, atol=0)
    assert motion_reference_digest(cpu) == motion_reference_digest(cuda)


def test_single_eligible_bin_and_more_clusters_than_bins():
    library = _library()
    eligible = torch.zeros(library.num_bins, dtype=torch.bool)
    eligible[2] = True
    labels, features = build_motion_clusters(library, k=24, sampleable_bins=eligible)
    assert labels[2] == 0 and (labels[~eligible] == -1).all()
    assert torch.isfinite(features).all()
    labels, _ = build_motion_clusters(library, k=100, iters=2)
    assert labels.min() >= 0 and labels.max() < library.num_bins


def test_constant_features_and_empty_clusters_remain_finite():
    library = _library(lengths=(16, 16, 16))
    library._ref.zero_()
    library._ref[:, 2] = .75
    library._ref[:, 3] = 1
    labels, features = build_motion_clusters(library, k=8)
    assert labels.eq(0).all()
    assert torch.isfinite(features).all()
    torch.testing.assert_close(features[:, 1:], torch.zeros_like(features[:, 1:]), rtol=0, atol=0)


def test_compact_references_are_only_read_in_bounded_chunks():
    library = _library(lengths=(REFERENCE_CHUNK_FRAMES + 7,), bin_frames=50, dtype=torch.float16)
    original_ref, requested = library.ref, []

    def checked_ref(frame):
        requested.append(frame.numel())
        assert frame.numel() <= REFERENCE_CHUNK_FRAMES
        return original_ref(frame)

    library.ref = checked_ref
    labels, features = build_motion_clusters(library, k=1, iters=1)
    assert requested == [REFERENCE_CHUNK_FRAMES, 7]
    assert labels.eq(0).all() and torch.isfinite(features).all()


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": True}, {"iters": 0}])
def test_invalid_fit_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        build_motion_clusters(_library(), **kwargs)


def test_invalid_eligibility_and_nonfinite_features_are_rejected():
    library = _library()
    for invalid in (torch.zeros(library.num_bins, dtype=torch.bool), torch.ones(library.num_bins),
                    torch.ones(library.num_bins + 1, dtype=torch.bool)):
        with pytest.raises(ValueError):
            build_motion_clusters(library, sampleable_bins=invalid)
    library._ref[0, 2] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        build_motion_clusters(library)


def test_reference_digest_binds_actual_values_and_storage_dtype():
    first, second = _library(), _library()
    first.names = second.names = ["same clip names"]
    assert motion_reference_digest(first) == motion_reference_digest(second)
    second._ref[3, 2] += .1
    assert motion_reference_digest(first) != motion_reference_digest(second)
    # Shape/dtype are part of the contract even when all scalar values match.
    first._ref.zero_()
    second._ref = torch.zeros_like(first._ref, dtype=torch.float16)
    assert motion_reference_digest(first) != motion_reference_digest(second)


def test_reference_digest_accessor_fallback_matches_raw_tensor_and_stays_chunked():
    library = _library(lengths=(REFERENCE_CHUNK_FRAMES + 7,), bin_frames=50)
    calls = []

    def read(frame):
        calls.append(frame.numel())
        assert frame.numel() <= REFERENCE_CHUNK_FRAMES
        return library.ref(frame)

    accessor = SimpleNamespace(device=library.device, num_frames=library.num_frames, ref=read)
    assert motion_reference_digest(library) == motion_reference_digest(accessor)
    assert calls == [REFERENCE_CHUNK_FRAMES, 7]


def test_reference_digest_is_independent_of_tensor_strides():
    library = _library()
    before = motion_reference_digest(library)
    library._ref = library._ref.T.contiguous().T
    assert not library._ref.is_contiguous()
    assert motion_reference_digest(library) == before
