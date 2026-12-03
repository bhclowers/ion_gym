"""Pixel quantization of a field-first board map (physics.slab_field):
the copper shapes come from the map, not from a tile grid.

Every pixel of a fine grid in the board plane (x lateral, z transport)
gets a net by one rule (assign_nets under an AssignPlan): layers in
precedence order claim pixels; in the matching layer each channel of
the net (an RF phase, a TW group, a DC level, ...) picks the option
whose vector best matches the channel's target vector at the pixel,
and the net is the product of the picks. A target vector can be a set
of maps (the cos and sin maps of a wave) or a voltage per drive state
(slab_field.DriveModel), so the rule is not tied to a straight board,
a TW or any one device. raster_quantize's keywords are one
configuration of it (legacy_plan): guard by threshold, RF phase by the
sign of the RF map, the TW group from the two TW maps, rails as
connected regions. Because the phase is read from the maps, a map whose
wave has a lateral wavenumber produces tilted phase fronts, and the
copper follows them. Same-net pixels form islands; the regions of
different nets interlock wherever the picks change over a
neighbourhood, which is the interleaving a tile grid cannot make.

Fabrication is enforced on the raster with these rules:
  * minimum feature: every island must contain a min_feature square
    (a morphological opening removes pixels that fail; they join the
    nearest surviving region; a second opening leaves whatever that
    made thin as bare board, reported as a fraction and refused above
    a stated limit);
  * clearance: a bare strip of gap_mm separates nets (each region is
    eroded by half the gap at every inter-net boundary);
  * after both, islands smaller than the feature rule are refused.

The result is a NetRaster: an integer map of net ids plus the net table.
raster_polygons traces its islands to exact pixel-edge outlines, and
raster_to_simspec writes them as polygon electrodes, so a raster board
is flown through the 3-D shapes route like any drawn deck (one copper
convention: a node on a copper edge is metal). The tile route
(physics.mosaic) remains for layouts drawn by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy import ndimage

__all__ = ["NetRaster", "Component", "Option", "MatchChannel", "KeepOutLayer",
           "ThresholdLayer",
           "ProductLayer", "RegionLayer", "AssignPlan", "default_compose",
           "assign_nets", "raster_from_plan", "face_maps", "effective_potential_plane",
           "raster_polygons",
           "optimise_cell_choices",
           "legacy_plan",
           "raster_quantize",
           "raster_to_simspec"]

BARE = 0          # net id of bare board


@dataclass
class NetRaster:
    """ids[x, z] per board (0 = bare), the net table and the pixel size."""
    px_mm: float
    width_mm: float
    depth_mm: float
    ids: Dict[str, np.ndarray]                # 'bottom' / 'top' -> (nx, nz) int
    names: List[str] = field(default_factory=list)   # names[id - 1]
    nets: dict = field(default_factory=dict)         # name -> rf_groups, dc, color
    n_tw: int = 0
    note: str = ""
    report: dict = field(default_factory=dict)
    dropped: List[str] = field(default_factory=list)   # nets the fab rules emptied

    def counts(self, board) -> dict:
        ids = self.ids[board]
        return {nm: int((ids == i + 1).sum()) for i, nm in enumerate(self.names)
                if (ids == i + 1).any()}


def _square(n):
    return np.ones((n, n), bool)


def _nearest_index(bare, mirror_x):
    """(ix, iz): for every pixel, the indices of the nearest non-bare pixel
    (scipy's exact distance transform). Its tie order is not symmetric, so
    with mirror_x the half of the grid above the x centre takes its answer
    from the transform of the x-flipped grid, mapped back: on a board whose
    copper is symmetric about that line the result is then the mirror
    image of the lower half's."""
    _, (ix, iz) = ndimage.distance_transform_edt(bare, return_indices=True)
    if mirror_x:
        nx = bare.shape[0]
        _, (fx, fz) = ndimage.distance_transform_edt(bare[::-1, :], return_indices=True)
        hi = np.arange(nx) >= nx - nx // 2
        ix[hi] = (nx - 1 - fx[::-1, :])[hi]
        iz[hi] = fz[::-1, :][hi]
    return ix, iz


def _wide_bare(arr, mask, e):
    """Pixels of `mask` that are bare in arr and lie more than half a gap
    (e pixels) plus a quarter pixel from the copper's EDGE: bare area wider
    than an inter-net gap. The distance is measured on a grid twice as fine
    (each pixel split in four), to the nearest copper sub-pixel centre less
    a quarter pixel, so it runs to the copper squares' edges within a
    quarter pixel in any direction; a pixel counts if any of its four
    sub-pixels is that far. Measuring to copper pixel CENTRES instead would
    flag every legal gap across a diagonal edge (its middle lies about
    gap / 2 + 0.71 px from the nearest centre)."""
    bare = arr == BARE
    up = np.kron(bare, np.ones((2, 2), bool))
    d = ndimage.distance_transform_edt(up) / 2.0 - 0.25          # pixels, to the copper edge
    nx, nz = arr.shape
    far = d.reshape(nx, 2, nz, 2).max(axis=(1, 3))
    return mask & bare & (far > e + 0.25)


def _cut_gaps(arr, n_ids, e, shape):
    """The inter-net gap: every net gives up its pixels near another net.
    shape 'square' (the historical rule): pixels within e pixels of another
    net in the Chebyshev sense (a (2e + 1) square), exact on edges along x
    or z but up to sqrt(2) times wider across a diagonal edge. shape
    'disk': pixels whose centre lies less than e + 1 pixels (Euclidean)
    from the centre of another net's pixel, so the copper-to-copper gap is
    2e pixels across an edge along x or z and between 2e and about
    2.24e pixels across a diagonal or curved edge."""
    if shape not in ("square", "disk"):
        raise ValueError(f"gap shape must be 'square' or 'disk', got {shape!r}")
    out = arr.copy()
    if e == 0:
        return out
    for i in range(1, n_ids + 1):
        m = arr == i
        if not m.any():
            continue
        other = (arr != BARE) & ~m
        if not other.any():
            continue                     # a lone net has nothing to keep its distance from
        if shape == "square":
            near_other = ndimage.binary_dilation(other, structure=_square(2 * e + 1))
        else:
            near_other = ndimage.distance_transform_edt(~other) < e + 1
        out[m & near_other] = BARE
    return out


def _enforce_fab(ids, *, px_mm, min_feature_mm, gap_mm, max_bare_frac=0.10,
                 fill_mask=None, mirror_x=False, fill_region=None, gap_shape="square"):
    """Opening per net, a nearest-region refill of the removed pixels, a
    second opening whose failures stay bare, then the inter-net gap and
    the island rule. Bare pixels inside the copper area are reported as
    a fraction and refused above max_bare_frac.
    fill_mask (None = no fill): pixels where no bare area wider than an
    inter-net gap may remain. Each such wide bare area, grown by half a gap
    plus a pixel, joins its nearest net (nearest copper pixel), then the
    inter-net gap and the island rule are applied again. The report gives
    pixels_filled and wide_bare_after_fill (what is still too wide, e.g.
    where a filled piece failed the island rule); it is reported, not
    hidden, and the caller decides whether it is acceptable.
    fill_region (None = one region): int map; a filled pixel joins the
    nearest copper of its own region only (e.g. the layout band, so a pad
    never grows across a neighbouring stripe). A pixel to fill whose region
    holds no copper stays bare and is counted in wide_bare_after_fill.
    gap_shape: 'square' (historical) or 'disk', the stencil of the gap
    cut (_cut_gaps): 'disk' keeps diagonal and curved gaps near gap_mm.
    mirror_x: the refill and the fill pick nearest regions with a tie order
    mirrored about the raster's x centre (_nearest_index), so a board drawn
    symmetric about that line stays symmetric through the fab rules
    (default False: the historical tie order).
    Returns (ids, report)."""
    k = int(round(min_feature_mm / px_mm))
    if abs(k * px_mm - min_feature_mm) > 1e-9 or k < 1:
        raise ValueError(f"min_feature_mm {min_feature_mm} must be a whole "
                         f"number of pixels at {px_mm} mm")
    half_gap = gap_mm / 2.0
    e = int(round(half_gap / px_mm))
    if abs(e * px_mm - half_gap) > 1e-9:
        raise ValueError(f"gap_mm {gap_mm} must be a whole number of pixels "
                         f"on each side at {px_mm} mm (gap/2 = {half_gap})")
    n_ids = int(ids.max())
    copper = ids != BARE

    def opened_all(arr):
        out = arr.copy()
        removed = 0
        for i in range(1, n_ids + 1):
            m = arr == i
            if not m.any():
                continue
            keep = ndimage.binary_opening(m, structure=_square(k))
            removed += int((m & ~keep).sum())
            out[m & ~keep] = BARE
        return out, removed

    out, removed1 = opened_all(ids)
    # refill: every removed pixel joins the nearest surviving region
    orphan = (out == BARE) & copper
    if orphan.any():
        ix, iz = _nearest_index(out == BARE, mirror_x)
        out[orphan] = out[ix[orphan], iz[orphan]]
    out, removed2 = opened_all(out)          # what the refill made thin stays bare
    # inter-net gap: erode every net by e pixels where it touches another net
    gapped = _cut_gaps(out, n_ids, e, gap_shape)
    # island rule: an island that no longer holds a feature square goes bare
    islands, dropped = 0, 0
    for i in range(1, n_ids + 1):
        m = gapped == i
        if not m.any():
            continue
        lab, n = ndimage.label(m)
        for j in range(1, n + 1):
            isl = lab == j
            if ndimage.binary_opening(isl, structure=_square(k)).any():
                islands += 1
            else:
                gapped[isl] = BARE
                dropped += 1
    filled, wide_after = 0, 0
    if fill_mask is not None:
        fm = np.asarray(fill_mask, bool)
        if fm.shape != ids.shape:
            raise ValueError(f"fill_mask shape {fm.shape} is not the raster's {ids.shape}")
        wide = _wide_bare(gapped, fm, e)
        if wide.any():
            grow = ndimage.binary_dilation(wide, structure=_square(2 * (e + 1) + 1))
            target = grow & fm & (gapped == BARE)
            if not (gapped != BARE).any():
                raise ValueError("fill_mask: the board has no copper to fill from")
            reg = (np.zeros(ids.shape, int) if fill_region is None
                   else np.asarray(fill_region, int))
            if reg.shape != ids.shape:
                raise ValueError(f"fill_region shape {reg.shape} is not the raster's {ids.shape}")
            src = gapped.copy()
            for r in np.unique(reg[target]):
                own = target & (reg == r)
                has = (src != BARE) & (reg == r)
                if not has.any():
                    continue          # reported below as wide bare (no copper in this region)
                ix, iz = _nearest_index(~has, mirror_x)
                gapped[own] = src[ix[own], iz[own]]
            filled = int((target & (gapped != BARE)).sum())
            # the fill adds copper and never takes it away: the gap cut runs on the
            # filled board, then every pixel that was copper before the fill is put
            # back. The cut is symmetric in distance, so a filled pixel within the
            # stencil of another net's existing copper is cut with it, and every
            # filled pixel that survives already clears the restored copper. (A
            # symmetric cut alone thinned existing pads where a different net was
            # filled beside them, and the island rule then dropped those pads,
            # opening holes wider than the gap on the wide U-turn boards.)
            gapped = np.where(src != BARE, src, _cut_gaps(gapped, n_ids, e, gap_shape))
            for i in range(1, n_ids + 1):
                m = gapped == i
                if not m.any():
                    continue
                lab, n = ndimage.label(m)
                for j in range(1, n + 1):
                    isl = lab == j
                    if not ndimage.binary_opening(isl, structure=_square(k)).any():
                        gapped[isl] = BARE
                        dropped += 1
            wide_after = int(_wide_bare(gapped, fm, e).sum())
    bare_in_copper = int(((gapped == BARE) & copper).sum())
    gap_pixels = int(((gapped == BARE) & (out != BARE)).sum())
    frac = (bare_in_copper - gap_pixels) / max(int(copper.sum()), 1)
    if frac > max_bare_frac:
        raise ValueError(f"fab enforcement: {100 * frac:.1f} % of the copper "
                         f"area is bare after the {min_feature_mm} mm feature "
                         f"rule (limit {100 * max_bare_frac:.0f} %); the map "
                         f"asks for finer structure than the rule allows")
    report = dict(pixels_opened=removed1, pixels_bare_after_refill=removed2,
                  islands=islands, islands_dropped=dropped,
                  bare_frac_excl_gap=float(frac),
                  min_feature_mm=min_feature_mm, gap_mm=gap_mm)
    if fill_mask is not None:                # fill keys only when a fill was asked for
        report.update(pixels_filled=filled, wide_bare_after_fill=wide_after)
    return gapped, report


# ---------------------------------------------------------------- assigner
# The one net-assignment rule. A plan is a list of layers in precedence
# order; each layer claims pixels nobody claimed before it:
#   KeepOutLayer    pixels kept bare where one map passes a threshold;
#   ThresholdLayer  a fixed net where one map passes a threshold (a guard);
#   ProductLayer    the matching layer: every channel picks the option whose
#                   vector best matches the channel's target vector at the
#                   pixel, and the net is the product of the picks;
#   RegionLayer     connected regions of a map, one net per region at the
#                   region's mean value (DC rails).
# Today's raster roles (RF sign, TW phase, guard, rails, DC and amplitude
# levels) are one configuration of this rule: legacy_plan.

# Constants of the legacy configuration (legacy_plan), named once.
LEGACY_TW_OFFSET_BINS = 0.5   # TW matching vector half a bin past the drive
#                               phase: correlation then equals the old
#                               floor(n phase / 2 pi) rule (a half-segment
#                               translation of the drawn wave, a time offset)
LEGACY_RF_NODE_FLOOR = 1e-9   # |RF map| under this is a node pixel, which
#                               joins the A side (only when rf_threshold is 0)
LEGACY_COLORS = dict(A=[60, 120, 200], B=[40, 160, 80], dc=[200, 60, 60])

_NORMALISE = (None, "peak", "range")
_METRICS = ("nearest", "correlation")
_TIES = ("lower", "upper")


@dataclass
class Component:
    """One component of a channel's target vector: a pattern's surface map
    on the board being assigned, optionally normalised per board ('peak':
    map / max, the map must be >= 0 with a positive max; 'range':
    (map - min) / (max - min)), then multiplied by gain."""
    pattern: str
    normalise: Optional[str] = None
    gain: float = 1.0


@dataclass
class Option:
    """One choice a channel offers: its vector in the channel's target
    space and what it contributes to the net (drive groups, DC level,
    colour, RF amplitude ratio)."""
    name: str
    vector: tuple
    rf_groups: tuple = ()
    dc: float = 0.0
    color: Optional[tuple] = None
    amp_ratio: float = 1.0


@dataclass
class MatchChannel:
    """A channel of the net: its target vector (components) and its
    options. The pick at a pixel:
      * options None: continuous, the value is target x volts (one
        component), rounded to round_decimals when given;
      * edges given (one component only): a 1-D quantizer with explicit
        decision edges, ascending, len(options) - 1; a target exactly on
        an edge goes to the lower option (edge_tie 'lower') or the upper;
      * metric 'nearest': the option with the least squared distance;
      * metric 'correlation': the option with the largest t.v / |v|
        (gain free: the drive sets the amplitude, the map sets the shape).
    Ties go to the lowest option index. Components smaller in magnitude
    than noise_floor count as zero first. null_below applies to the
    carrier channel of a ProductLayer: where |target| < null_below the
    pixel gets no copper from that layer."""
    name: str
    components: list
    options: Optional[list] = None
    metric: str = "nearest"
    edges: Optional[tuple] = None
    edge_tie: str = "lower"
    null_below: Optional[float] = None
    noise_floor: float = 0.0
    volts: float = 1.0
    round_decimals: Optional[int] = None

    def validate(self):
        if not self.components:
            raise ValueError(f"channel {self.name!r} has no components")
        for c in self.components:
            if c.normalise not in _NORMALISE:
                raise ValueError(f"channel {self.name!r}: normalise {c.normalise!r} "
                                 f"is not one of {_NORMALISE}")
        if self.metric not in _METRICS:
            raise ValueError(f"channel {self.name!r}: metric {self.metric!r} is "
                             f"not one of {_METRICS}")
        if self.edge_tie not in _TIES:
            raise ValueError(f"channel {self.name!r}: edge_tie {self.edge_tie!r} "
                             f"is not one of {_TIES}")
        if self.null_below is not None and self.null_below < 0:
            raise ValueError(f"channel {self.name!r}: null_below must be >= 0, "
                             f"got {self.null_below}")
        if self.noise_floor < 0:
            raise ValueError(f"channel {self.name!r}: noise_floor must be >= 0, "
                             f"got {self.noise_floor}")
        m = len(self.components)
        if self.options is None:
            if m != 1:
                raise ValueError(f"continuous channel {self.name!r} needs one "
                                 f"component, has {m}")
            if self.edges is not None:
                raise ValueError(f"continuous channel {self.name!r} cannot have edges")
            return
        if not self.options:
            raise ValueError(f"channel {self.name!r} has an empty option list")
        for o in self.options:
            if len(o.vector) != m:
                raise ValueError(f"channel {self.name!r} option {o.name!r}: vector "
                                 f"length {len(o.vector)} != {m} components")
        if self.metric == "correlation":
            for o in self.options:
                if not np.any(np.asarray(o.vector, float)):
                    raise ValueError(f"channel {self.name!r} option {o.name!r} has a "
                                     f"zero vector, which correlates with nothing")
        if self.edges is not None:
            if m != 1:
                raise ValueError(f"channel {self.name!r}: edges need one component")
            e = np.asarray(self.edges, float)
            if len(e) != len(self.options) - 1 or np.any(np.diff(e) <= 0):
                raise ValueError(f"channel {self.name!r}: edges {list(self.edges)} must "
                                 f"be ascending and number len(options) - 1 = "
                                 f"{len(self.options) - 1}")


@dataclass
class KeepOutLayer:
    """Unclaimed pixels where the pattern's map is >= threshold stay
    bare: no layer after it may put copper there (slits, cuts in a rail,
    the half gap at a board end)."""
    pattern: str
    threshold: float


@dataclass
class ThresholdLayer:
    """A fixed net (a guard) on every unclaimed pixel where the pattern's
    map is >= threshold."""
    net: str
    pattern: str
    threshold: float
    info: dict


@dataclass
class ProductLayer:
    """The matching layer. Each unclaimed pixel that the carrier channel
    does not null takes one pick from every channel; the net is built from
    the picks by compose(choice) -> (name, info), where choice maps each
    channel name to its Option (or its float value for a continuous
    channel). Nets are enumerated with the channels in order, the first
    outermost, options in their listed order and continuous values
    ascending, which fixes the net order of the raster and of the deck."""
    channels: list
    carrier: str
    compose: Optional[Callable] = None

    def validate(self):
        names = [c.name for c in self.channels]
        if len(set(names)) != len(names):
            raise ValueError(f"ProductLayer: duplicate channel names {names}")
        if self.carrier not in names:
            raise ValueError(f"ProductLayer: carrier {self.carrier!r} is not one "
                             f"of the channels {names}")
        for c in self.channels:
            c.validate()


@dataclass
class RegionLayer:
    """Unclaimed pixels where the pattern's map is > 0 form 4-connected
    regions; each region is one net at volts x the region's mean map value
    (levels 0), or snapped to the centre of one of `levels` equal steps
    between the board's lowest and highest region mean. Regions are ranked
    by mean x and named name_fmt.format(rank=1.., mv=millivolts)."""
    pattern: str
    volts: float = 1.0
    levels: int = 0
    name_fmt: str = "DCrail_{rank}_{mv:.0f}mV"
    color: tuple = tuple(LEGACY_COLORS["dc"])


@dataclass
class AssignPlan:
    """layers in precedence order (earlier layers claim first);
    register_order lists layer indices in the order their nets are
    registered on each board (the net order of the raster and the deck);
    None means precedence order. maps: name -> pattern (SlabPattern or
    SampledPattern) for maps the layers read that are NOT electrodes of
    the SlabFieldSpec, such as the per-state targets of
    slab_field.TargetSet.surface_patterns; a name may not repeat one of
    the spec's patterns."""
    layers: list
    register_order: Optional[list] = None
    maps: dict = field(default_factory=dict)

    def validate(self, pattern_names):
        if not self.layers:
            raise ValueError("AssignPlan has no layers")
        order = self.register_order
        if order is not None and sorted(order) != list(range(len(self.layers))):
            raise ValueError(f"register_order {order} must be a permutation of "
                             f"0..{len(self.layers) - 1}")
        known = set(pattern_names)
        for i, lay in enumerate(self.layers):
            if isinstance(lay, ProductLayer):
                lay.validate()
                pats = [c.pattern for ch in lay.channels for c in ch.components]
            elif isinstance(lay, (ThresholdLayer, RegionLayer, KeepOutLayer)):
                pats = [lay.pattern]
            else:
                raise ValueError(f"layer {i} is a {type(lay).__name__}, not a "
                                 f"KeepOutLayer, ThresholdLayer, ProductLayer or "
                                 f"RegionLayer")
            unknown = sorted(set(pats) - known)
            if unknown:
                raise ValueError(f"layer {i} names pattern(s) {unknown}, not among "
                                 f"{sorted(known)}")
            if isinstance(lay, RegionLayer) and lay.levels < 0:
                raise ValueError(f"layer {i}: levels must be >= 0, got {lay.levels}")


def default_compose(choice):
    """The plain product net: option names joined by '_' (a continuous
    channel adds '<channel><mV>mV'), drive groups concatenated, DC summed,
    the first option colour, amplitude ratios multiplied."""
    parts, groups, dc, color, ratio = [], [], 0.0, None, 1.0
    for ch_name, c in choice.items():
        if isinstance(c, Option):
            parts.append(c.name)
            groups.extend(c.rf_groups)
            dc += float(c.dc)
            color = color if color is not None else c.color
            ratio *= float(c.amp_ratio)
        else:
            parts.append(f"{ch_name}{1000 * float(c):.0f}mV")
            dc += float(c)
    return "_".join(parts), dict(rf_groups=list(groups), dc=float(dc),
                                 color=list(color) if color is not None else [128, 128, 128],
                                 rf_amp_ratio=float(ratio))


def _pixel_axes(sf, px_mm):
    from ion_gym.physics.slab_field import pixel_centres
    x, z = pixel_centres(sf, px_mm)
    return len(x), len(z), x, z


def _component_map(sf, pats, comp, x, z, board):
    m = sf.surface_map(pats[comp.pattern], x, z, board)
    if comp.normalise == "peak":
        if m.min() < 0 or m.max() <= 0:
            raise ValueError(f"pattern {comp.pattern!r}: 'peak' normalization needs "
                             f"a map >= 0 with a positive peak on the {board} board "
                             f"(min {m.min():.3g}, max {m.max():.3g})")
        m = m / m.max()
    elif comp.normalise == "range":
        lo, hi = float(m.min()), float(m.max())
        if hi <= lo:
            raise ValueError(f"pattern {comp.pattern!r} is flat on the {board} "
                             f"board; 'range' normalization is undefined")
        m = (m - lo) / (hi - lo)
    if comp.gain != 1.0:
        m = m * comp.gain
    return m


def _decide(ch, t):
    """t: (m, nx, nz) target. Returns option indices (int) or, for a
    continuous channel, values (float)."""
    if ch.noise_floor > 0:
        t = np.where(np.abs(t) < ch.noise_floor, 0.0, t)
    if ch.options is None:
        v = t[0] * ch.volts
        return v if ch.round_decimals is None else np.round(v, ch.round_decimals)
    if ch.edges is not None:
        side = "left" if ch.edge_tie == "lower" else "right"
        return np.searchsorted(np.asarray(ch.edges, float), t[0], side=side)
    V = np.asarray([o.vector for o in ch.options], float)        # (J, m)
    if ch.metric == "nearest":
        d = ((t[None, :, :, :] - V[:, :, None, None]) ** 2).sum(axis=1)
        return np.argmin(d, axis=0)
    score = np.tensordot(V / np.linalg.norm(V, axis=1)[:, None], t, axes=(1, 0))
    return np.argmax(score, axis=0)


def _carrier_live(ch, t):
    if ch.null_below is None:
        return np.ones(t.shape[1:], bool)
    mag = np.abs(t[0]) if t.shape[0] == 1 else np.sqrt((t ** 2).sum(axis=0))
    return ~(mag < ch.null_below)


def _product_nets(sf, pats, lay, x, z, board, free):
    """[(name, info, mask)] of a ProductLayer on one board."""
    compose = lay.compose or default_compose
    targets = {ch.name: np.stack([_component_map(sf, pats, c, x, z, board)
                                  for c in ch.components]) for ch in lay.channels}
    carrier = next(ch for ch in lay.channels if ch.name == lay.carrier)
    claim = free & _carrier_live(carrier, targets[carrier.name])
    picks = {ch.name: _decide(ch, targets[ch.name]) for ch in lay.channels}
    out = []

    def walk(k, mask, choice):
        if not mask.any():
            return
        if k == len(lay.channels):
            name, info = compose(dict(choice))
            out.append((name, info, mask))
            return
        ch = lay.channels[k]
        p = picks[ch.name]
        if ch.options is None:
            for v in np.unique(p[mask]):
                choice[ch.name] = float(v)
                walk(k + 1, mask & (p == v), choice)
        else:
            for j, opt in enumerate(ch.options):
                choice[ch.name] = opt
                walk(k + 1, mask & (p == j), choice)
        choice.pop(ch.name, None)

    walk(0, claim, {})
    return out, claim


def _region_nets(sf, pats, lay, x, z, board, free):
    rmap = sf.surface_map(pats[lay.pattern], x, z, board)
    region = free & (rmap > 0)
    out = []
    if not region.any():
        return out, region
    lab, n = ndimage.label(region)
    means = np.array([rmap[lab == j].mean() for j in range(1, n + 1)])
    centre_x = np.array([np.nonzero(lab == j)[0].mean() for j in range(1, n + 1)])
    order = np.argsort(centre_x)                 # number regions across x
    lo_r, hi_r = float(means.min()), float(means.max())
    span = hi_r - lo_r
    for rank, jj in enumerate(order):
        m = float(means[jj])
        if lay.levels == 0 or span <= 0:
            v = lay.volts * m
        else:
            lv = int(np.clip(np.floor((m - lo_r) / span * lay.levels), 0, lay.levels - 1))
            v = lay.volts * (lo_r + (lv + 0.5) * span / lay.levels)
        out.append((lay.name_fmt.format(rank=rank + 1, mv=1000 * v),
                    dict(rf_groups=[], dc=float(v), color=list(lay.color)),
                    lab == jj + 1))
    return out, region


def assign_nets(sf, plan: AssignPlan, board: str, px_mm: float, names: list,
                nets: dict) -> np.ndarray:
    """ids[x, z] (0 = bare) for one board under the plan. names and nets
    are the raster's net list and table, shared across boards (a net of
    the same name on both boards is one net)."""
    if board not in ("bottom", "top"):
        raise ValueError(f"board must be 'bottom' or 'top', got {board!r}")
    pats = {p.name: p for p in sf.patterns}
    clash = sorted(set(pats) & set(plan.maps))
    if clash:
        raise ValueError(f"plan maps {clash} repeat pattern names of the SlabFieldSpec")
    pats.update(plan.maps)
    plan.validate(pats)
    nx, nz, x, z = _pixel_axes(sf, px_mm)
    free = np.ones((nx, nz), bool)
    per_layer = []
    for lay in plan.layers:
        if isinstance(lay, KeepOutLayer):
            g = sf.surface_map(pats[lay.pattern], x, z, board)
            claim = free & (g >= lay.threshold)
            got = []
        elif isinstance(lay, ThresholdLayer):
            g = sf.surface_map(pats[lay.pattern], x, z, board)
            claim = free & (g >= lay.threshold)
            got = [(lay.net, dict(lay.info), claim)] if claim.any() else []
        elif isinstance(lay, ProductLayer):
            got, claim = _product_nets(sf, pats, lay, x, z, board, free)
        else:
            got, claim = _region_nets(sf, pats, lay, x, z, board, free)
        per_layer.append(got)
        free &= ~claim
    ids = np.zeros((nx, nz), int)
    order = plan.register_order if plan.register_order is not None \
        else list(range(len(plan.layers)))
    for li in order:
        for name, info, mask in per_layer[li]:
            if name in nets:
                if nets[name] != info:
                    raise ValueError(f"net {name!r} is defined twice with different "
                                     f"drives: {nets[name]} and {info}")
            else:
                nets[name] = info
                names.append(name)
            ids[mask] = names.index(name) + 1
    return ids


def raster_from_plan(sf, plan: AssignPlan, *, px_mm, min_feature_mm=0.5,
                     gap_mm=0.2, max_bare_frac=0.10, n_tw=0, fill_mask=None,
                     mirror_x=False, fill_region=None, gap_shape="square") -> NetRaster:
    """Assign both boards under the plan and enforce the fabrication rules.
    n_tw is the number of stepped TW groups raster_to_simspec emits for the
    legacy drive (0 when no stepped TW groups are wanted). fill_mask: None
    (no fill, the historical rules), one bool array for both boards or
    {'bottom': ..., 'top': ...}: where bare area wider than a gap is filled
    from the nearest net (_enforce_fab). mirror_x: nearest-region ties in
    the fab rules are mirrored about the x centre; fill_region: the fill
    stays within each region of this map; gap_shape: the gap stencil,
    'square' (historical) or 'disk' (_cut_gaps)."""
    names, nets = [], {}
    ids, reports = {}, {}
    for board in ("bottom", "top"):
        raw = assign_nets(sf, plan, board, px_mm, names, nets)
        fm = fill_mask[board] if isinstance(fill_mask, dict) else fill_mask
        ids[board], reports[board] = _enforce_fab(raw, px_mm=px_mm,
                                                  min_feature_mm=min_feature_mm,
                                                  gap_mm=gap_mm,
                                                  max_bare_frac=max_bare_frac,
                                                  fill_mask=fm, mirror_x=mirror_x,
                                                  fill_region=fill_region,
                                                  gap_shape=gap_shape)
    # a net the fab rules left with no copper on either board is not an
    # electrode: drop it, renumber, and name it in NetRaster.dropped
    alive = [k for k in range(1, len(names) + 1)
             if any((ids[b] == k).any() for b in ids)]
    dropped = [names[k - 1] for k in range(1, len(names) + 1) if k not in alive]
    if dropped:
        lut = np.zeros(len(names) + 1, int)
        for new_id, k in enumerate(alive, start=1):
            lut[k] = new_id
        ids = {b: lut[a] for b, a in ids.items()}
        names = [names[k - 1] for k in alive]
        nets = {nm: nets[nm] for nm in names}
    note = f"{px_mm:g} mm pixels, {min_feature_mm:g} mm minimum feature, {gap_mm:g} mm gap"
    return NetRaster(px_mm=px_mm, width_mm=sf.width_mm, depth_mm=sf.depth_mm,
                     ids=ids, names=names, nets=nets, n_tw=n_tw, note=note,
                     report=reports, dropped=dropped)


def face_maps(nr: NetRaster, sf, drive, *, n_parallel: int = 2) -> dict:
    """{state name: {'bottom': V, 'top': V}}: each board's face potential
    (nx, nz) on the raster's pixels in every state of the drive model,
    for the SLOW drive (DriveModel.state_vector: dc plus the slow groups;
    fast groups such as RF average out and are not stated).

    Copper pixels hold their net's state voltage. Bare pixels (the gaps
    and any bare board) are relaxed by Laplace's equation in the face
    plane (solver2d.laplace_factor with the copper as the fixed nodes):
    the copper pattern is the same in every state, so each board is
    factored once and back-substituted per state, and the two boards'
    factorisations run concurrently (candidate_pool.pooled_map). The
    board's x edges are held at 0 V when sf.x_pad_mm > 0 and its z ends
    when sf.z_pad_mm > 0 (the grounded margins plane_from_faces assumes);
    an edge without a margin is open (mirror Neumann), as the periodic
    extension has it.
    Every net's groups must be in the drive model (state_vector refuses
    an unknown group)."""
    from ion_gym.physics.solver2d import laplace_factor
    from ion_gym.physics.candidate_pool import pooled_map
    drive.validate()
    if not drive.states:
        raise ValueError("face_maps: the drive model has no states")
    vec = {nm: drive.state_vector(nr.nets[nm]["rf_groups"], nr.nets[nm]["dc"])
           for nm in nr.names}
    gx, gz = int(sf.x_pad_mm > 0), int(sf.z_pad_mm > 0)

    def board_faces(board):
        ids = nr.ids[board]
        copper = ids != BARE
        if not copper.any():
            raise ValueError(f"face_maps: the {board} board has no copper")
        fixed = np.pad(copper, ((gx, gx), (gz, gz)), constant_values=True)
        out = []
        solve = None
        if (~copper).any():
            solve = laplace_factor(fixed, nr.px_mm, symmetry="planar",
                                   neumann_edges=("z0", "z1", "u0", "u1"))
        for s in range(len(drive.states)):
            v = np.zeros(ids.shape)
            for i, nm in enumerate(nr.names, start=1):
                v[ids == i] = vec[nm][s]
            if solve is None:
                out.append(v)
                continue
            phi = solve(np.pad(v, ((gx, gx), (gz, gz))))
            out.append(phi[gx:phi.shape[0] - gx, gz:phi.shape[1] - gz])
        return out

    per_board = pooled_map(board_faces, ["bottom", "top"], n_parallel=n_parallel)
    return {st.name: {"bottom": per_board[0][s], "top": per_board[1][s]}
            for s, st in enumerate(drive.states)}


def effective_potential_plane(nr: NetRaster, sf, groups, *, fast, mz: float,
                              charge: int, y_mm: float, n_parallel: int = 2) -> dict:
    """The time-averaged potential energy divided by |q| (V) that an ion
    of MASS mz (Da; the package convention, so not m/z: for charge 2 a
    mass-1000 ion is mz=1000) and charge state `charge` feels on the plane
    y_mm (from the midline) of drawn copper:
        U = |E1|^2 / (4 (m / |q|) Omega^2) + sign(q) V_dc,
    the Dehmelt pseudopotential of the fast groups (physics.pseudopotential
    .dehmelt_ev, divided by |q|) plus the static
    potential of the nets' DC levels with every slow group at zero.
    groups: the deck's group dicts (RFGroupSpec); fast: the names of the
    fast groups, which must share one frequency Omega / 2 pi. E1 is the
    complex field amplitude, from two face solves per board (each fast
    group at amplitude cos(phase) and at amplitude sin(phase)) through
    face_maps (bare gaps relaxed exactly) and plane_from_faces; the
    gradient across the plane is a centred difference over one pixel in
    y, in the plane by numpy.gradient. Returns dict(u_v, dc_v,
    pseudo_v, e1_v_mm, omega_rad_s, operating_point)."""
    from ion_gym.physics.pseudopotential import dehmelt_ev
    from ion_gym.physics.slab_field import DriveModel, DriveState
    by = {g["name"]: g for g in groups}
    unknown = sorted(set(fast) - set(by))
    if not fast or unknown:
        raise ValueError(f"fast groups {list(fast)} must be non-empty and among {sorted(by)}")
    freqs = sorted({float(by[n]["frequency_hz"]) for n in fast})
    if len(freqs) != 1 or not freqs[0] > 0:
        raise ValueError(f"fast groups must share one positive frequency, got {freqs} Hz")
    if not mz > 0 or charge == 0:
        raise ValueError(f"mz must be > 0 and charge non-zero, got {mz}, {charge}")
    names = [g["name"] for g in groups]
    zero = {n: 0.0 for n in names}

    def state(nm, part):
        gv = dict(zero)
        for n in fast:
            ph = np.radians(float(by[n].get("phase_deg", 0.0)))
            gv[n] = float(by[n]["amplitude_v"]) * (np.cos(ph) if part == "c" else np.sin(ph))
        return DriveState(nm, gv)
    dm = DriveModel(groups=[dict(g) for g in groups], slow=names,
                    states=[state("cos", "c"), state("sin", "s"), DriveState("dc", dict(zero))])
    faces = face_maps(nr, sf, dm, n_parallel=n_parallel)
    px = nr.px_mm
    # face_maps puts each net's DC level into every state; the fast field
    # is the cos and sin states less the dc state (the face solve and
    # plane_from_faces are linear, so the difference is exact)
    for st in ("cos", "sin"):
        faces[st] = {b: faces[st][b] - faces["dc"][b]
                     for b in ("top", "bottom")}

    def plane(st, y):
        return sf.plane_from_faces(faces[st]["top"], faces[st]["bottom"], px, y)
    e2 = 0.0
    for st in ("cos", "sin"):
        gx, gz = np.gradient(plane(st, y_mm), px)
        gy = (plane(st, y_mm + px) - plane(st, y_mm - px)) / (2 * px)
        e2 = e2 + gx ** 2 + gy ** 2 + gz ** 2          # (V/mm)^2
    omega = 2 * np.pi * freqs[0]
    # eV divided by |charge| gives volts per unit charge
    pseudo = dehmelt_ev(e2 * 1e6, mz, charge, omega) / abs(charge)   # V
    dc = plane("dc", y_mm)
    return dict(u_v=pseudo + np.sign(charge) * dc, dc_v=dc, pseudo_v=pseudo,
                e1_v_mm=np.sqrt(e2), omega_rad_s=omega,
                operating_point=(f"mass {mz:g} Da, charge {charge:+d}; fast groups {list(fast)} at "
                                 f"{freqs[0] / 1e6:g} MHz; plane y {y_mm:g} mm"))


def _island_loops(m):
    """Closed loops of pixel-edge vertices (i, j) around the pixels of a
    4-connected island m (bool (nx, nz)); pixel (i, j) spans vertices
    i..i+1, j..j+1. Edges run with the copper on their left (outer loop
    anticlockwise in (x, z), holes clockwise). Where two island pixels
    touch only at a corner the walk takes the sharpest left turn, so it
    follows its own pixel and the two pixels stay unjoined there, as the
    4-connected island rule has them."""
    p = np.pad(m, 1)
    inside = p[1:-1, 1:-1]
    edges = {}

    def add(sel, a, b):
        ii, jj = np.nonzero(sel)
        for i, j in zip(ii.tolist(), jj.tolist()):
            s = (i + a[0], j + a[1])
            edges.setdefault(s, []).append((i + b[0], j + b[1]))

    add(inside & ~p[1:-1, :-2], (0, 0), (1, 0))      # bottom (z = j)
    add(inside & ~p[2:, 1:-1], (1, 0), (1, 1))       # right  (x = i + 1)
    add(inside & ~p[1:-1, 2:], (1, 1), (0, 1))       # top    (z = j + 1)
    add(inside & ~p[:-2, 1:-1], (0, 1), (0, 0))      # left   (x = i)
    n_edges = sum(len(v) for v in edges.values())
    loops = []
    # every step consumes one edge, so n_edges bounds both loops
    for _ in range(n_edges):
        if not edges:
            break
        start = next(iter(edges))
        loop, v, d = [start], start, None
        for _ in range(n_edges):
            outs = edges.get(v)
            if not outs:
                raise RuntimeError(f"island trace stranded at vertex {v}: the "
                                   f"boundary does not close")
            if d is None or len(outs) == 1:
                w = outs[0]
            else:
                # sharpest left turn first: left, straight, right
                rank = {(-d[1], d[0]): 0, d: 1, (d[1], -d[0]): 2}
                w = min(outs, key=lambda q: rank.get((q[0] - v[0], q[1] - v[1]), 3))
            outs.remove(w)
            if not outs:
                del edges[v]
            d = (w[0] - v[0], w[1] - v[1])
            v = w
            if v == start:
                break
            loop.append(v)
        else:
            raise RuntimeError(f"island trace from {start} did not close within "
                               f"{n_edges} edges")
        # merge collinear runs
        k = len(loop)
        keep = [loop[i] for i in range(k)
                if (loop[i][0] - loop[i - 1][0]) * (loop[(i + 1) % k][1] - loop[i][1])
                != (loop[i][1] - loop[i - 1][1]) * (loop[(i + 1) % k][0] - loop[i][0])]
        loops.append(keep)
    if edges:
        raise RuntimeError(f"island trace left {sum(len(v) for v in edges.values())} "
                           f"boundary edges unvisited")
    return loops


def _signed_area(loop):
    a = np.asarray(loop, float)
    return 0.5 * float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))


def raster_polygons(nr: NetRaster, board: str) -> list:
    """The copper of one board as polygons: one entry per 4-connected
    island, dict(net, outer, holes, area_mm2), with outer an anticlockwise
    list of (x, z) vertices in mm (x from the board centre line, z from
    0) and holes a list of clockwise vertex lists. Outlines follow the
    pixel edges exactly (rectilinear, collinear vertices merged), so a
    polygon is the drawn copper, not an approximation of it. Islands are
    listed net by net in the raster's net order, larger islands first
    (so a hole is declared before any island that sits inside it)."""
    if board not in nr.ids:
        raise ValueError(f"board {board!r} is not one of {sorted(nr.ids)}")
    ids = nr.ids[board]
    px = nr.px_mm
    out = []
    for k, name in enumerate(nr.names, start=1):
        lab, n = ndimage.label(ids == k)
        islands = []
        for j in range(1, n + 1):
            loops = _island_loops(lab == j)
            areas = [_signed_area(lp) for lp in loops]
            outer = [lp for lp, a in zip(loops, areas) if a > 0]
            if len(outer) != 1:
                raise RuntimeError(f"net {name!r} island {j} on the {board} board traced "
                                   f"to {len(outer)} outer outlines (expected 1)")

            def mm(lp):
                return [(i * px - 0.5 * nr.width_mm, jz * px) for i, jz in lp]
            islands.append(dict(net=name, outer=mm(outer[0]),
                                holes=[mm(lp) for lp, a in zip(loops, areas) if a < 0],
                                area_mm2=float((lab == j).sum()) * px * px))
        islands.sort(key=lambda d: -d["area_mm2"])
        out.extend(islands)
    return out


def _chain_runs(chain, opts):
    """Run lengths along one chain for options opts: (lengths, touches_end)
    with the fixed left end joining the first run when it carries the same
    option."""
    lens = chain["length_mm"]
    left = chain.get("left")
    runs, cur = [], None
    for k, (o, ln) in enumerate(zip(opts, lens)):
        if k == 0:
            cur = ln + (left[1] if left is not None and left[0] == o else 0.0)
            if left is not None and left[0] != o:
                runs.append(left[1])
        elif o == opts[k - 1]:
            cur += ln
        else:
            runs.append(cur)
            cur = ln
    runs.append(cur)
    return runs


def _chain_runs_ok(chain, opts, lo, hi, tol):
    return all(lo - tol <= r <= hi + tol for r in _chain_runs(chain, list(opts)))


def _chain_dp(chain, cost, lo, hi, tol):
    """(options, total cost): the options along one chain (cost (J, n), per
    cell and option) of least summed cost whose every run lies in [lo, hi]
    (the fixed left end of the chain counted in its run). Dynamic
    programme over (option, start of the current run). Refuses when no
    assignment keeps the limits."""
    J, n = cost.shape
    lens = np.asarray(chain["length_mm"], float)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    left = chain.get("left")
    lf = left[1] if left is not None else 0.0

    def run_len(j, s, i):
        base = lf if s < 0 else 0.0
        return base + cum[i + 1] - cum[max(s, 0)]
    if left is not None and not (lo - tol <= lf):
        raise ValueError(f"chain left end of {lf} mm is shorter than the minimum run {lo} mm")
    states = {}
    for j in range(J):
        s = -1 if left is not None and left[0] == j else 0
        if run_len(j, s, 0) <= hi + tol:
            states[(j, s)] = (float(cost[j, 0]), None)
    hist = [states]
    for i in range(1, n):
        nxt = {}
        for (j, s), (cst, _) in states.items():
            L = run_len(j, s, i - 1)
            for j2 in range(J):
                if j2 == j:
                    key = (j, s)
                    if run_len(j, s, i) > hi + tol:
                        continue
                else:
                    if L < lo - tol:
                        continue
                    key = (j2, i)
                c2 = cst + float(cost[j2, i])
                if key not in nxt or c2 < nxt[key][0]:
                    nxt[key] = (c2, (j, s))
        states = nxt
        hist.append(states)
    finals = [(cst, key) for key, (cst, _) in states.items()
              if run_len(key[0], key[1], n - 1) >= lo - tol]
    if not finals:
        raise ValueError(f"no options keep every run of this chain within [{lo}, {hi}] mm "
                         f"(cell lengths {np.round(lens, 2).tolist()})")
    total, key = min(finals)
    opts = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        opts[i] = key[0]
        key = hist[i][key][1]
    return opts, total


def optimise_cell_choices(sf, cells, option_v, init, *, fixed_face, target, weight,
                          px_mm, y_mm, relation="mirror", max_sweeps=200,
                          accept_frac=0.02, pixel_perm=None, perms=None,
                          boundary_weight=0.0, region=None, fixed_option=None,
                          chains=None, max_run_mm=None, min_run_mm=None):
    """Choose one option per copper cell so that the potential on the
    plane y_mm best matches a target in every drive state.

    cells     (nx, nz) int on the px_mm pixel grid: 0 = not a free cell,
              k = cell k (1..C).
    option_v  (J, S) voltage of option j in state s (DriveModel.state_vector
              of each candidate net).
    init      (C,) starting option per cell.
    fixed_face (S, nx, nz) face potential of everything that is not a free
              cell (fixed copper), state by state.
    target    (S, nx, nz) wanted plane potential; weight (nx, nz) >= 0 says
              where it counts.
    relation  'mirror': both boards carry the same face (the only relation
              implemented; others are refused).
    pixel_perm, perms  (both or neither): tied choices. A pixel with
              pixel_perm q (0..Q-1) of a cell that chooses j carries option
              perms[q][j]; perms (Q, J) holds permutations of 0..J-1. One
              cell may then span two mirror-image parts that carry related
              options (e.g. q = 1 the mirror half, perms[1] the group each
              group maps to under the mirror). Neither: every pixel of a
              cell carries the cell's option.
    boundary_weight  mu >= 0 (V^2 per mm): the error gains mu times the
              length (mm) of pixel edges between free pixels of the same
              region whose options differ, and, with fixed_option, between
              a free pixel and a fixed pixel of the same region carrying a
              different option. This favours fewer, smoother-edged pads.
    region    (nx, nz) int: which pixels a boundary can join (e.g. the
              layout band; None = all one region).
    fixed_option (nx, nz) int: the option fixed copper carries (-1 where
              none or not comparable); used only by the boundary term.
    chains, max_run_mm, min_run_mm (chains with max_run_mm; min_run_mm
              optional, default 0): run-length limits. Each chain is
              a dict(cells=[ids in order], length_mm=[length of each],
              left=(option, length) or None, right=...): neighbouring cells
              of a chain choosing the same option form one run (with a
              fixed left end of that option), and every run must be at
              least min_run_mm and at most max_run_mm long (e.g. cells along
              a stripe: no pad longer than a length, none shorter than the
              fab rules can draw). Options are compared as chosen; with tied
              parts this is the same as comparing either part, since perms
              are permutations. A chain is re-chosen whole by a dynamic
              programme (_chain_dp) on the predicted single-cell changes,
              which ignores the interaction of cells within one chain; the
              exact error decides. A start that breaks the limits is
              repaired the same way first. Each sweep tries the best
              accept_frac of the improving units (cells outside chains and
              whole chains) together, halving on failure; at one unit it
              tries the units one at a time in order of predicted gain and
              stops when none lowers E.

    The error is E = sum_s sum w (plane - target)^2 + mu L. The plane is
    linear in the face (plane_from_faces is self-adjoint for a mirrored
    pair), so switching cell c changes the field part by about
    sum_s [2 sum_q d_qs b_qsc + sum_qr d_qs d_rs G_cqr], with d_q the
    change of the voltage its part q carries, b_qsc the back-projected
    weighted residual summed over that part and G_cqr the weighted overlap
    of the plane footprints of parts q and r of cell c (one plane solve
    per cell part, computed once). This is exact for one switch, as is the
    boundary change. E is
    recomputed exactly every sweep. Each sweep accepts the accept_frac most
    improving switches (at least one), keeps them if E falls and otherwise
    halves accept_frac and retries; it stops when no switch improves E,
    when a single best switch does not lower E, or after max_sweeps.
    The face here is the cells' voltage on every cell pixel: the gaps the
    fab rules later cut and their relaxed potential are not modelled, so
    the drawn board must be re-evaluated (face_maps, evaluate_states).
    Returns (choice, report)."""
    if relation != "mirror":
        raise ValueError(f"relation {relation!r}: only 'mirror' is implemented")
    cells = np.asarray(cells, int)
    V = np.asarray(option_v, float)
    J, S = V.shape
    C = int(cells.max())
    choice = np.asarray(init, int).copy()
    if choice.shape != (C,) or choice.min() < 0 or choice.max() >= J:
        raise ValueError(f"init must be ({C},) option indices in 0..{J - 1}")
    for nm, a in (("fixed_face", fixed_face), ("target", target)):
        if np.shape(a) != (S,) + cells.shape:
            raise ValueError(f"{nm} must have shape {(S,) + cells.shape}, got {np.shape(a)}")
    w = np.asarray(weight, float)
    if w.shape != cells.shape or w.min() < 0 or not w.any():
        raise ValueError("weight must be a non-negative, non-zero map on the cell grid")
    if (pixel_perm is None) != (perms is None):
        raise ValueError("pixel_perm and perms are given together or not at all")
    if perms is None:
        P = np.arange(J)[None, :]
        q_of = np.zeros(cells.shape, int)
    else:
        P = np.asarray(perms, int)
        q_of = np.asarray(pixel_perm, int)
        if P.ndim != 2 or P.shape[1] != J or q_of.shape != cells.shape:
            raise ValueError(f"perms must be (Q, {J}) and pixel_perm {cells.shape}, got "
                             f"{P.shape} and {q_of.shape}")
        for q, row in enumerate(P):
            if sorted(row.tolist()) != list(range(J)):
                raise ValueError(f"perms[{q}] {row.tolist()} is not a permutation of 0..{J - 1}")
        if q_of[cells > 0].min() < 0 or q_of[cells > 0].max() >= len(P):
            raise ValueError(f"pixel_perm on cell pixels must lie in 0..{len(P) - 1}")
    Q = len(P)
    mu = float(boundary_weight)
    if not mu >= 0:
        raise ValueError(f"boundary_weight must be >= 0, got {boundary_weight!r}")
    reg = np.zeros(cells.shape, int) if region is None else np.asarray(region, int)
    if reg.shape != cells.shape:
        raise ValueError(f"region must have shape {cells.shape}")
    fo = None if fixed_option is None else np.asarray(fixed_option, int)
    if fo is not None and fo.shape != cells.shape:
        raise ValueError(f"fixed_option must have shape {cells.shape}")
    free = cells > 0
    flat = cells.ravel()
    n_qc = np.stack([np.bincount(flat, weights=(q_of.ravel() == q) & (flat > 0),
                                 minlength=C + 1)[1:] for q in range(Q)])       # (Q, C)
    if np.any(n_qc.sum(axis=0) == 0):
        raise ValueError("every cell id 1..C must own at least one pixel")
    # pixel edges the boundary term counts: (cell1, q1, cell2 or 0, q2, fixed option)
    e1c, e1q, e2c, e2q, e2f = [], [], [], [], []
    if mu > 0:
        for ax in (0, 1):
            sl_a = [slice(None), slice(None)]
            sl_b = [slice(None), slice(None)]
            sl_a[ax], sl_b[ax] = slice(0, -1), slice(1, None)
            a_, b_ = tuple(sl_a), tuple(sl_b)
            same = reg[a_] == reg[b_]
            for (u, v) in ((a_, b_), (b_, a_)):
                both = same & free[u] & free[v]
                if u == a_:                      # each free-free edge once
                    e1c.append(cells[u][both])
                    e1q.append(q_of[u][both])
                    e2c.append(cells[v][both])
                    e2q.append(q_of[v][both])
                    e2f.append(np.full(int(both.sum()), -1))
                if fo is not None:
                    fx = same & free[u] & ~free[v] & (fo[v] >= 0)
                    e1c.append(cells[u][fx])
                    e1q.append(q_of[u][fx])
                    e2c.append(np.zeros(int(fx.sum()), int))
                    e2q.append(np.zeros(int(fx.sum()), int))
                    e2f.append(fo[v][fx])
        e1c, e1q, e2c, e2q, e2f = map(np.concatenate, (e1c, e1q, e2c, e2q, e2f))
    else:
        e1c = e1q = e2c = e2q = e2f = np.zeros(0, int)

    def other_opt(ch):
        """option on side 2 of every edge."""
        return np.where(e2c > 0, P[e2q, ch[np.maximum(e2c, 1) - 1]], e2f)

    def boundary_len(ch):
        if mu == 0:
            return 0.0
        return float(np.sum(P[e1q, ch[e1c - 1]] != other_opt(ch))) * px_mm

    def plane(f):
        return sf.plane_from_faces(f, f, px_mm, y_mm)

    # exact plane footprints of every cell part, and their weighted overlaps
    G = np.zeros((C, Q, Q))
    for c in range(C):
        parts = [q for q in range(Q) if n_qc[q, c] > 0]
        pl = {}
        for q in parts:
            pl[q] = plane(((cells == c + 1) & (q_of == q)).astype(float))
        for q in parts:
            for q2 in parts:
                G[c, q, q2] = float(np.sum(w * pl[q] * pl[q2]))
    cc = cells[free] - 1
    qq = q_of[free]

    def evaluate(ch):
        opt = P[qq, ch[cc]]
        res = []
        for s in range(S):
            f = fixed_face[s].copy()
            f[free] += V[opt, s]
            res.append(plane(f) - target[s])
        res = np.stack(res)
        return res, float(np.sum(w * res ** 2)) + mu * boundary_len(ch)

    def predict(ch, res):
        """(J, C): the change of E if cell c alone took option j (exact)."""
        bp = [plane(w * res[s]).ravel() for s in range(S)]
        dE = np.zeros((J, C))
        D = np.zeros((Q, J, S, C))
        for q in range(Q):
            wq = (q_of.ravel() == q) & (flat > 0)
            b = np.stack([np.bincount(flat, weights=bp[s] * wq, minlength=C + 1)[1:]
                          for s in range(S)])                                  # (S, C)
            D[q] = V[P[q]][:, :, None] - V[P[q, ch]].T[None, :, :]            # (J, S, C)
            dE += 2 * np.einsum("jsc,sc->jc", D[q], b)
        dE += np.einsum("qjsc,cqr,rjsc->jc", D, G, D)
        if mu > 0:
            o2 = other_opt(ch)
            cur1 = P[e1q, ch[e1c - 1]]
            # side 1 switches: cell e1c to j (side 2 as it is, or the same cell)
            for j in range(J):
                new1 = P[e1q, j]
                new2 = np.where(e2c == e1c, P[e2q, j], o2)
                delta = (new1 != new2).astype(float) - (cur1 != o2)
                np.add.at(dE[j], e1c - 1, mu * px_mm * delta)
                ff = (e2c > 0) & (e2c != e1c)
                new2b = P[e2q[ff], j]
                delta2 = (cur1[ff] != new2b).astype(float) - (cur1[ff] != o2[ff])
                np.add.at(dE[j], e2c[ff] - 1, mu * px_mm * delta2)
        return dE

    # run-length limits along chains of cells
    tol = 1e-9
    if chains is not None:
        if not (max_run_mm is not None and max_run_mm > 0):
            raise ValueError(f"chains need max_run_mm > 0, got {max_run_mm!r}")
        lo_run = 0.0 if min_run_mm is None else float(min_run_mm)
        if lo_run > max_run_mm:
            raise ValueError(f"min_run_mm {min_run_mm} exceeds max_run_mm {max_run_mm}")
        seen = set()
        for ci, ch_ in enumerate(chains):
            ids_ = list(ch_["cells"])
            if len(ch_["length_mm"]) != len(ids_) or not ids_:
                raise ValueError(f"chain {ci}: {len(ids_)} cells, {len(ch_['length_mm'])} lengths")
            for cid in ids_:
                if not 1 <= cid <= C or cid in seen:
                    raise ValueError(f"chain {ci}: cell id {cid} out of 1..{C} or in two chains")
                seen.add(cid)
    elif max_run_mm is not None or min_run_mm is not None:
        raise ValueError("max_run_mm / min_run_mm need chains")
    chains = [] if chains is None else chains
    in_chain = np.zeros(C, bool)
    for ch_ in chains:
        in_chain[np.asarray(ch_["cells"]) - 1] = True

    def chain_ok(ch_, opts):
        return _chain_runs_ok(ch_, opts, lo_run, max_run_mm, tol)

    def feasible(ch):
        return all(chain_ok(c_, ch[np.asarray(c_["cells"]) - 1]) for c_ in chains)

    res, E = evaluate(choice)
    repaired = 0
    if chains and not feasible(choice):
        dE0 = predict(choice, res)
        for c_ in chains:
            idx = np.asarray(c_["cells"]) - 1
            if chain_ok(c_, choice[idx]):
                continue
            new_opts, _ = _chain_dp(c_, dE0[:, idx], lo_run, max_run_mm, tol)
            repaired += int(np.sum(new_opts != choice[idx]))
            choice[idx] = new_opts
        if not feasible(choice):
            raise RuntimeError("run-limit repair left a run outside the limits")
        res, E = evaluate(choice)
    history, accepted = [E], []
    frac = float(accept_frac)
    stop = "max_sweeps"
    for _ in range(int(max_sweeps)):
        dE = predict(choice, res)
        # units: single free cells outside chains, and whole chains (re-chosen by _chain_dp)
        units = []
        free_cells = np.nonzero(~in_chain)[0]
        if len(free_cells):
            best = np.argmin(dE[:, free_cells], axis=0)
            for c, j in zip(free_cells, best):
                g = dE[j, c]
                if g < -1e-12:
                    units.append((g, [(c, j)]))
        for c_ in chains:
            idx = np.asarray(c_["cells"]) - 1
            opts, g = _chain_dp(c_, dE[:, idx] - dE[choice[idx], idx][None, :], lo_run,
                                max_run_mm, tol)
            if g < -1e-12:
                units.append((g, [(c, j) for c, j in zip(idx, opts) if j != choice[c]]))
        if not units:
            stop = "no improving switch"
            break
        units.sort(key=lambda u: u[0])
        k = max(1, int(round(frac * len(units))))
        tries = [units[:k]] if k > 1 else [[u] for u in units]
        moved = False
        for batch in tries:
            trial = choice.copy()
            for _, sw in batch:
                for c, j in sw:
                    trial[c] = j
            ok = feasible(trial)
            res_t, E_t = evaluate(trial) if ok else (None, np.inf)
            if E_t < E:
                choice, res, E = trial, res_t, E_t
                history.append(E)
                accepted.append(len(batch))
                moved = True
                break
        if not moved:
            if k > 1:
                frac *= 0.5
                continue
            stop = "no unit lowers E"
            break
    return choice, dict(E_start=history[0], E_end=E, sweeps=len(history) - 1,
                        accepted=accepted, stop=stop, repaired=repaired,
                        min_run_mm=None if not chains else lo_run, max_run_mm=max_run_mm,
                        field_E_end=float(np.sum(w * res ** 2)),
                        boundary_mm_end=boundary_len(choice), boundary_weight=mu)


def legacy_plan(sf, *, n_tw, rf_pattern, guard_pattern, tw_pattern_cos,
                tw_pattern_sin, guard_threshold=0.5, superposed=True,
                rf_threshold=0.0, dc_pattern=None, dc_levels=0, dc_volts=0.0,
                rf_env_pattern=None, rf_levels=0, rail_pattern=None,
                rail_levels=0, rail_volts=1.0, stripe_dc_pattern=None) -> AssignPlan:
    """raster_quantize's keywords as an AssignPlan (the roles the raster
    route has always used, written as one configuration of the rule):
      guard_pattern, guard_threshold -> ThresholdLayer 'Guard' (none when
          guard_pattern is None);
      rf_pattern, rf_threshold -> carrier channel 'RF': options A (+1) and
          B (-1), nearest, null below rf_threshold, node floor
          LEGACY_RF_NODE_FLOOR when rf_threshold is 0 (a node joins A);
      tw_pattern_cos/sin, n_tw -> channel 'TW': correlation against unit
          vectors at (p + LEGACY_TW_OFFSET_BINS) 2 pi / n_tw;
      dc_pattern, dc_levels, dc_volts -> channel 'DClevel': range-normalised
          x dc_levels, edges 1..L-1 (floor), level l at dc_volts l/(L-1);
      rf_env_pattern, rf_levels -> channel 'RFamp': peak-normalised x
          rf_levels, edges 1..L-1 tied low (ceil), ratio (l+1)/L;
      stripe_dc_pattern -> continuous channel 'StripeDC', 1 mV rounding;
      rail_pattern, rail_levels, rail_volts -> RegionLayer, nets registered
          before the channel nets as before."""
    pats = {p.name: p for p in sf.patterns}
    extra = tuple(n for n in (guard_pattern, dc_pattern, rf_env_pattern, rail_pattern,
                              stripe_dc_pattern) if n)
    for nm in (rf_pattern, tw_pattern_cos, tw_pattern_sin) + extra:
        if nm not in pats:
            raise ValueError(f"pattern {nm!r} is not one of {sorted(pats)}")
    rf_groups_of = pats[rf_pattern].rf_groups
    if len(rf_groups_of) != 1:
        raise ValueError(f"RF pattern {rf_pattern!r} must belong to one drive "
                         f"group, has {rf_groups_of}")
    if not superposed:
        raise ValueError("raster_quantize: only superposed RF + TW is "
                         "implemented on the raster route")
    if n_tw < 2:
        raise ValueError(f"n_tw must be >= 2, got {n_tw}")
    if rf_threshold < 0:
        raise ValueError(f"rf_threshold must be >= 0, got {rf_threshold}")
    if rail_pattern is not None and rail_levels < 0:
        raise ValueError(f"rail_levels must be >= 0, got {rail_levels}")
    if dc_pattern is not None and dc_levels < 2:
        raise ValueError(f"dc_levels must be >= 2 with a dc_pattern, got {dc_levels}")
    if rf_env_pattern is not None and rf_levels < 2:
        raise ValueError(f"rf_levels must be >= 2 with an envelope, got {rf_levels}")
    if stripe_dc_pattern is not None and dc_pattern is not None:
        raise ValueError("stripe_dc_pattern and dc_pattern both set: give one DC "
                         "rule for the stripes")
    rf_group = rf_groups_of[0]

    channels = [MatchChannel(
        "RF", [Component(rf_pattern)],
        options=[Option("A", (1.0,), color=tuple(LEGACY_COLORS["A"])),
                 Option("B", (-1.0,), color=tuple(LEGACY_COLORS["B"]))],
        metric="nearest", null_below=rf_threshold,
        noise_floor=LEGACY_RF_NODE_FLOOR if rf_threshold == 0.0 else 0.0)]
    step = 2 * np.pi / n_tw
    channels.append(MatchChannel(
        "TW", [Component(tw_pattern_cos), Component(tw_pattern_sin)],
        options=[Option(f"tw{p + 1}", (float(np.cos((p + LEGACY_TW_OFFSET_BINS) * step)),
                                       float(np.sin((p + LEGACY_TW_OFFSET_BINS) * step))),
                        rf_groups=(f"TW{p + 1}",)) for p in range(n_tw)],
        metric="correlation"))
    if dc_pattern is not None:
        channels.append(MatchChannel(
            "DClevel", [Component(dc_pattern, normalise="range", gain=float(dc_levels))],
            options=[Option(f"dc{lv + 1}", (float(lv),), dc=dc_volts * lv / (dc_levels - 1))
                     for lv in range(dc_levels)],
            edges=tuple(float(j) for j in range(1, dc_levels)), edge_tie="upper"))
    if rf_env_pattern is not None:
        channels.append(MatchChannel(
            "RFamp", [Component(rf_env_pattern, normalise="peak", gain=float(rf_levels))],
            options=[Option(f"a{av + 1}", (float(av + 1),), amp_ratio=(av + 1) / rf_levels)
                     for av in range(rf_levels)],
            edges=tuple(float(j) for j in range(1, rf_levels)), edge_tie="lower"))
    if stripe_dc_pattern is not None:
        channels.append(MatchChannel("StripeDC", [Component(stripe_dc_pattern)],
                                     options=None, round_decimals=3))

    def compose(choice):
        rf, tw = choice["RF"], choice["TW"]
        asuf = "" if "RFamp" not in choice else f"_{choice['RFamp'].name}"
        ratio = 1.0 if "RFamp" not in choice else choice["RFamp"].amp_ratio
        groups = [f"{rf_group}_{rf.name}{asuf}", tw.rf_groups[0]]
        color = list(rf.color)
        if "StripeDC" in choice:
            v = choice["StripeDC"]
            return (f"RF_{rf.name}{asuf}_{tw.name}_dc{1000 * v:.0f}mV",
                    dict(rf_groups=groups, dc=float(v), color=color, rf_amp_ratio=ratio))
        suffix = "" if "DClevel" not in choice else f"_{choice['DClevel'].name}"
        dc = 0.0 if "DClevel" not in choice else choice["DClevel"].dc
        return (f"RF_{rf.name}{asuf}_{tw.name}{suffix}",
                dict(rf_groups=groups, dc=dc, color=color, rf_amp_ratio=ratio))

    layers, register = [], []
    if guard_pattern is not None:
        layers.append(ThresholdLayer("Guard", guard_pattern, guard_threshold,
                                     dict(rf_groups=[], dc=float(pats[guard_pattern].dc),
                                          color=list(LEGACY_COLORS["dc"]))))
        register.append(len(layers) - 1)
    layers.append(ProductLayer(channels, carrier="RF", compose=compose))
    i_product = len(layers) - 1
    if rail_pattern is not None:
        layers.append(RegionLayer(rail_pattern, volts=rail_volts, levels=rail_levels))
        register.append(len(layers) - 1)
    register.append(i_product)
    return AssignPlan(layers=layers, register_order=register)


def raster_quantize(sf, *, px_mm, n_tw, rf_pattern, guard_pattern,
                    tw_pattern_cos, tw_pattern_sin, min_feature_mm=0.5,
                    gap_mm=0.2, guard_threshold=0.5, superposed=True,
                    rf_threshold=0.0, dc_pattern=None, dc_levels=0,
                    dc_volts=0.0, rf_env_pattern=None, rf_levels=0,
                    rail_pattern=None, rail_levels=0, rail_volts=1.0,
                    stripe_dc_pattern=None) -> NetRaster:
    """Quantize the map on a px_mm pixel grid, both boards, and enforce
    the fabrication rules. The TW phase is read from the two TW maps,
    so any lateral wavenumber in the map tilts the fronts. rf_threshold
    turns the RF map's amplitude into stripe width (copper where
    |map| >= threshold); dc_pattern / dc_levels / dc_volts fold a
    quantized DC map (an axial ramp) into the channel nets; rail_pattern /
    rail_levels / rail_volts put DC rails (their own nets, value = the
    rail map quantized) wherever the rail map is positive and no RF
    copper or guard is; stripe_dc_pattern gives every RF/TW stripe the DC
    offset its map holds there (exact, one net per distinct value).
    The keywords are a configuration of the general rule: legacy_plan
    builds the AssignPlan and raster_from_plan applies it. A Guard net is
    made only where a guard pattern claims pixels."""
    plan = legacy_plan(sf, n_tw=n_tw, rf_pattern=rf_pattern, guard_pattern=guard_pattern,
                       tw_pattern_cos=tw_pattern_cos, tw_pattern_sin=tw_pattern_sin,
                       guard_threshold=guard_threshold, superposed=superposed,
                       rf_threshold=rf_threshold, dc_pattern=dc_pattern,
                       dc_levels=dc_levels, dc_volts=dc_volts,
                       rf_env_pattern=rf_env_pattern, rf_levels=rf_levels,
                       rail_pattern=rail_pattern, rail_levels=rail_levels,
                       rail_volts=rail_volts, stripe_dc_pattern=stripe_dc_pattern)
    return raster_from_plan(sf, plan, px_mm=px_mm, min_feature_mm=min_feature_mm,
                            gap_mm=gap_mm, n_tw=n_tw)


def _inset_rectilinear(loop, d):
    """A closed loop of axis-aligned edges (a raster hole outline) with
    every edge moved by d toward the loop's interior; None when the loop
    has no area left (d at least half its narrowest width)."""
    p = np.asarray(loop, float)
    if _signed_area(p) < 0:
        p = p[::-1]
    e_in = p - np.roll(p, 1, axis=0)
    e_out = np.roll(p, -1, axis=0) - p
    e_in /= np.hypot(*e_in.T)[:, None]
    e_out /= np.hypot(*e_out.T)[:, None]
    n_in = np.stack([-e_in[:, 1], e_in[:, 0]], axis=1)      # left normal: the interior side
    n_out = np.stack([-e_out[:, 1], e_out[:, 0]], axis=1)
    dot = np.sum(n_in * n_out, axis=1)
    if np.any(dot < -0.5):
        raise ValueError("hole outline has a spike (an edge doubling back); it is not a "
                         "simple rectilinear loop")
    q = p + d * (n_in + n_out) / (1.0 + dot)[:, None]
    if _signed_area(q) <= 1e-12 or np.any(np.sum((q - np.roll(q, 1, axis=0)) * e_in, axis=1)
                                          < -1e-12):
        return None
    return q


def raster_to_simspec(sf, nr: NetRaster, *, h_mm, drive=None,
                      rf_group_name=None, rf_amplitude_v=None, rf_frequency_hz=None,
                      tw_amplitude_v=None, tw_frequency_hz=None,
                      tw_waveform="square", tw_direction=+1, name=None,
                      x_margin_mm=0.0, z_margin_mm=0.0):
    """SimSpec whose electrodes are the raster's nets, each declared as
    its copper polygons (raster_polygons) extruded through its board,
    holes as cutouts, so the saved deck alone reproduces the board
    through the 3-D shapes route and its closed-solid rule (a node on a
    copper edge is metal). This is the only route from a raster to a
    deck: one copper convention for every flown board.

    Holes: a hole's outline lies on pixel edges, which are node lines,
    and its rim nodes are copper edge (metal), while a cutout removes its
    closed region. Each hole is therefore written inset by h_mm / 2, so
    the cutout removes exactly the nodes strictly inside the hole. A hole
    with no node strictly inside (one pixel wide at px = h) has nothing to
    remove and is not written; the count is stated in the deck notes.
    The deck itself is written by polygons_to_simspec.

    Drive groups, from ONE of two sources:
      drive: a slab_field.DriveModel; its groups are the deck's groups,
          and every net's groups must be among them;
      the rf_* / tw_* keywords: RF_A / RF_B pairs (with the nets'
          amplitude ratios) and n_tw stepped TW groups, as
          mosaic.tiling_to_simspec builds them.

    x_margin_mm, z_margin_mm (default 0.0, no margin): empty space added
    on each x side and at each z end of the board, so the deck is
    nr.width_mm + 2 x_margin_mm wide and nr.depth_mm + 2 z_margin_mm deep
    with the copper centred in x and starting at z = z_margin_mm. Nothing
    is placed in a margin; whatever the 3-D route does at the domain walls
    (its boundary condition) applies there. A margin is a property of the
    deck frame, not of any board layout, so it holds for every raster.
    Each must be a whole number of cells at h_mm. sf.source is copied as
    given: its coordinates are deck coordinates, so a caller adding a
    margin states the source in the widened frame."""
    from ion_gym.io.lattice import cover_extent_mm
    W = cover_extent_mm(sf.width_mm, h_mm)
    D = cover_extent_mm(sf.depth_mm, h_mm)
    if abs(W - nr.width_mm) > 1e-9 or abs(D - nr.depth_mm) > 1e-9:
        raise ValueError(f"the raster ({nr.width_mm} x {nr.depth_mm} mm) must be whole "
                         f"cells at h {h_mm} mm (cover: {W} x {D})")
    if abs(nr.px_mm / h_mm - round(nr.px_mm / h_mm)) > 1e-9:
        raise ValueError(f"raster pixel {nr.px_mm} mm is not a whole number of cells at h "
                         f"{h_mm} mm, so pixel edges are not node lines")
    polys, unwritten = {}, 0
    for board in ("bottom", "top"):
        for isl in raster_polygons(nr, board):
            holes = []
            for hole in isl["holes"]:
                q = _inset_rectilinear(hole, 0.5 * h_mm)
                if q is None:
                    unwritten += 1            # no node strictly inside: nothing to remove
                else:
                    holes.append([tuple(v) for v in q.tolist()])
            polys.setdefault(isl["net"], []).append((board, isl["outer"], holes))
    nets = {nm: nr.nets[nm] for nm in nr.names}
    spec = polygons_to_simspec(sf, polys, nr.names, nets, h_mm=h_mm, width_mm=nr.width_mm,
                               depth_mm=nr.depth_mm, n_tw=nr.n_tw, drive=drive,
                               rf_group_name=rf_group_name, rf_amplitude_v=rf_amplitude_v,
                               rf_frequency_hz=rf_frequency_hz, tw_amplitude_v=tw_amplitude_v,
                               tw_frequency_hz=tw_frequency_hz, tw_waveform=tw_waveform,
                               tw_direction=tw_direction, name=name,
                               x_margin_mm=x_margin_mm, z_margin_mm=z_margin_mm)
    if unwritten:
        spec.notes = ((spec.notes + " ") if spec.notes else "") + (
            f"{unwritten} raster hole(s) one cell wide hold no node strictly inside and were "
            f"not written as cutouts (the closed-solid rule makes their nodes metal either way).")
    return spec


def polygons_to_simspec(sf, polys, names, nets, *, h_mm, width_mm, depth_mm, n_tw=0,
                        drive=None, rf_group_name=None, rf_amplitude_v=None,
                        rf_frequency_hz=None, tw_amplitude_v=None, tw_frequency_hz=None,
                        tw_waveform="square", tw_direction=+1, name=None,
                        x_margin_mm=0.0, z_margin_mm=0.0):
    """SimSpec of planar board copper given as polygons in the slab frame
    (x from the board centre line, z from the board inlet, mm):
    polys {net: [(board, outer points, [hole points, ...]), ...]}, board
    'bottom' or 'top'; names: the nets in deck order; nets {name:
    dict(rf_groups, dc, color)}. Each polygon is extruded through its
    board's copper, each hole written as a cutout of exactly the points
    given (a caller drawing holes on node lines insets them first, as
    raster_to_simspec does). width_mm x depth_mm is the board, whole
    cells at h_mm. Drive groups and margins as raster_to_simspec states
    them. Both the pixel route (raster_to_simspec) and exact geometric
    copper (fab_copper) write decks through this one function."""
    from ion_gym.io.sim_spec import (SimSpec, GeometrySpec, ElectrodeSpec,
                                     ShapeSpec, SourceSpec, CollisionSpec,
                                     IntegrationSpec, RFGroupSpec)
    from ion_gym.io.lattice import cover_extent_mm
    legacy = dict(rf_group_name=rf_group_name, rf_amplitude_v=rf_amplitude_v,
                  rf_frequency_hz=rf_frequency_hz, tw_amplitude_v=tw_amplitude_v,
                  tw_frequency_hz=tw_frequency_hz)
    if drive is not None:
        given = sorted(k for k, v in legacy.items() if v is not None)
        if given:
            raise ValueError(f"give the drive as a DriveModel OR as keywords, not both "
                             f"(keywords given: {given})")
    else:
        missing = sorted(k for k, v in legacy.items() if v is None)
        if missing:
            raise ValueError(f"no drive model and keyword drive incomplete: {missing}")
        if tw_direction not in (+1, -1):
            raise ValueError(f"tw_direction must be +1 or -1, got {tw_direction!r}")
    W = cover_extent_mm(width_mm, h_mm)
    D = cover_extent_mm(depth_mm, h_mm)
    if abs(W - width_mm) > 1e-9 or abs(D - depth_mm) > 1e-9:
        raise ValueError(f"the board ({width_mm} x {depth_mm} mm) must be whole cells at h "
                         f"{h_mm} mm (cover: {W} x {D})")
    n_margin = {}
    for ax, m in (("x", x_margin_mm), ("z", z_margin_mm)):
        m = float(m)
        n_margin[ax] = int(round(m / h_mm))
        if m < 0 or abs(n_margin[ax] * h_mm - m) > 1e-9:
            raise ValueError(f"{ax}_margin_mm {m} must be >= 0 and a whole number "
                             f"of cells at h {h_mm} mm")
    W_deck = W + 2 * n_margin["x"] * h_mm
    D_deck = D + 2 * n_margin["z"] * h_mm
    x_shift = 0.5 * width_mm + n_margin["x"] * h_mm
    z_shift = n_margin["z"] * h_mm
    raw = sf.gap_mm + 2 * sf.board_t_mm + 2 * sf.clearance_mm
    H = cover_extent_mm(raw, h_mm)
    y_mid = 0.5 * (H - raw) + sf.clearance_mm + sf.board_t_mm + 0.5 * sf.gap_mm
    b_lo = y_mid - sf.gap_mm / 2 - sf.board_t_mm
    t_lo = y_mid + sf.gap_mm / 2
    y_of = dict(bottom=(b_lo, b_lo + sf.board_t_mm), top=(t_lo, t_lo + sf.board_t_mm))
    def poly_shape(pts, board):
        lo, hi = y_of[board]
        # a y extrusion takes in-plane points as (z, x) (EXTRUDE_INPLANE_AXES)
        return dict(type="polygon",
                    points_mm=[[float(zz + z_shift), float(xx + x_shift)] for xx, zz in pts],
                    extrude=dict(axis="y", lo_mm=lo, hi_mm=hi))

    els = []
    extra = sorted(set(polys) - set(names))
    if extra:
        raise ValueError(f"polygons on net(s) {extra} that the net list {list(names)} lacks")
    for nm in names:
        info = nets[nm]
        if nm not in polys:
            raise ValueError(f"net {nm!r} has no copper on either board; it would be an "
                             f"empty electrode")
        shp = []
        for board, outer, holes in polys[nm]:
            if board not in y_of:
                raise ValueError(f"net {nm!r}: board {board!r} is not 'bottom' or 'top'")
            shp.append(ShapeSpec.from_dict(poly_shape(outer, board)))
            for hole in holes:
                shp.append(ShapeSpec.from_dict(dict(type="cutout",
                                                    children=[poly_shape(hole, board)])))
        els.append(ElectrodeSpec(name=nm, dc=float(info["dc"]),
                                 rf_groups=list(info["rf_groups"]),
                                 color=list(info["color"]), shapes=shp))
    if drive is not None:
        drive.validate()
        groups = [RFGroupSpec.from_dict(dict(g)) for g in drive.groups]
        known = {g.name for g in groups}
        for nm in names:
            unknown = sorted(set(nets[nm]["rf_groups"]) - known)
            if unknown:
                raise ValueError(f"net {nm!r} uses group(s) {unknown} that the drive "
                                 f"model does not define ({sorted(known)})")
    else:
        groups = []
        seen = {}
        for nm in names:
            for gname in nets[nm]["rf_groups"]:
                if gname.startswith(rf_group_name + "_"):
                    seen[gname] = float(nets[nm].get("rf_amp_ratio", 1.0))
        for gname, ratio in sorted(seen.items()):
            phase = 0.0 if gname.startswith(rf_group_name + "_A") else 180.0
            groups.append(RFGroupSpec.from_dict(dict(
                name=gname, frequency_hz=rf_frequency_hz,
                amplitude_v=rf_amplitude_v * ratio, phase_deg=phase)))
        for p in range(1, n_tw + 1):
            groups.append(RFGroupSpec.from_dict(dict(
                name=f"TW{p}", frequency_hz=tw_frequency_hz, amplitude_v=tw_amplitude_v,
                phase_deg=float((-tw_direction * (p - 1) * 360.0 / n_tw) % 360.0),
                waveform=tw_waveform, pe_mode="instant")))
    geom = GeometrySpec(width_mm=W_deck, height_mm=H, depth_mm=D_deck, mm_per_gu=h_mm,
                        electrodes=els, rf_groups=groups)
    spec = SimSpec(name=name or f"raster board: {sf.name}", geometry=geom,
                   source=SourceSpec.from_dict(dict(sf.source or {})),
                   collisions=CollisionSpec.from_dict(dict(sf.collisions or {})),
                   integration=IntegrationSpec.from_dict(dict(sf.integration or {})))
    spec.validate()
    return spec
