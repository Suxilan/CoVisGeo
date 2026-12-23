"""Localize a ground image in a reconstructed drone orbit."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .localization import LocalizationOptions, Pose, generate_sector_hypotheses
from .matching import AerialMatcher, FlexGlueMatcher, MatchingOptions, epipolar_support
from .quality import GeometryCheck, QualityOptions, check_cross_matcher, check_geometry
from .refinement import RefinedPose, RefinementOptions, refine_hypotheses
from .scene import Cameras, SceneGeometry
from .triangulation import Matches, cluster_query_observations


@dataclass(frozen=True)
class PositioningOptions:
    matching: MatchingOptions = field(default_factory=MatchingOptions)
    localization: LocalizationOptions = field(default_factory=LocalizationOptions)
    refinement: RefinementOptions = field(default_factory=RefinementOptions)
    quality: QualityOptions = field(default_factory=QualityOptions)


@dataclass
class LocalizationResult:
    """Only accepted poses can be used to produce visibility labels."""

    reasons: tuple[str, ...]
    primary: RefinedPose | None = None
    verification_views: tuple[int, ...] = ()
    independent_pose: Pose | None = None
    primary_support: int | None = None
    alternative_support: int | None = None

    @property
    def accepted(self) -> bool:
        return (
            not self.reasons
            and self.primary is not None
            and self.independent_pose is not None
        )


def _rank_views(mode: RefinedPose, limit: int) -> list[int]:
    counts = Counter(view for track in mode.tracks for view in track.observations)
    return sorted(counts, key=lambda view: (-counts[view], view))[:limit]


def verification_views(
    check: GeometryCheck, options: MatchingOptions
) -> tuple[int, ...]:
    """Include the competing facade only if it has substantial support."""
    selected = _rank_views(check.primary, options.primary_views)
    if (
        check.alternative is not None
        and check.alternative_ratio >= options.alternative_min_ratio
    ):
        selected.extend(_rank_views(check.alternative, options.alternative_views))
    return tuple(sorted(set(selected)))


def verify_pose(
    check: GeometryCheck,
    matches: dict[int, Matches],
    cameras: Cameras,
    scene: SceneGeometry,
    options: PositioningOptions,
) -> LocalizationResult:
    """Estimate a second pose from independent matches in the same world frame."""
    matching = options.matching
    groups = cluster_query_observations(
        matches, matching.cluster_radius_px, matching.verification_confidence
    )
    local_cameras = {view: cameras[view] for view in matches}
    modes = generate_sector_hypotheses(
        groups, local_cameras, scene, options.localization
    )
    independent = modes[0].pose if modes else None
    support = epipolar_support(matches, check.primary.pose, cameras, matching)
    alternative = None
    ratio = None
    if check.alternative is not None:
        alternative = epipolar_support(
            matches, check.alternative.pose, cameras, matching
        )
        ratio = alternative / max(support, 1)
    reasons = check_cross_matcher(
        check, independent, scene.orbit_radius, ratio, options.quality
    )
    return LocalizationResult(
        reasons,
        check.primary,
        tuple(sorted(matches)),
        independent,
        support,
        alternative,
    )


def localize_query(
    query: Path,
    drones: dict[int, Path],
    cameras: Cameras,
    scene: SceneGeometry,
    primary: AerialMatcher,
    verifier: FlexGlueMatcher,
    options: PositioningOptions | None = None,
) -> LocalizationResult:
    """Run automatic ground localization using the full registered drone orbit."""
    if drones.keys() != cameras.keys():
        raise ValueError("Drone view IDs must match the registered aerial cameras")
    options = options or PositioningOptions()
    matching = options.matching
    ordered = {view: drones[view] for view in sorted(cameras)}
    matches = primary.match(query, ordered)
    groups = cluster_query_observations(
        matches, matching.cluster_radius_px, matching.primary_confidence
    )
    hypotheses = generate_sector_hypotheses(
        groups, cameras, scene, options.localization
    )
    if not hypotheses:
        return LocalizationResult(("NO_MULTIVIEW_POSE",))
    refined = refine_hypotheses(
        hypotheses, groups, cameras, scene, options.localization, options.refinement
    )
    if not refined:
        return LocalizationResult(("NO_VALID_LOCAL_BA",))
    check = check_geometry(
        refined, cameras, scene, options.quality, options.localization
    )
    if check.reasons:
        return LocalizationResult(check.reasons, check.primary)
    views = verification_views(check, matching)
    independent = verifier.match(query, {view: drones[view] for view in views})
    return verify_pose(check, independent, cameras, scene, options)
