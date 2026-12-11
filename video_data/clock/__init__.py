"""Piecewise game clock from bounded PTS evidence."""
from bisect import bisect_right
from dataclasses import dataclass, field
from math import ceil, floor, isfinite
from statistics import median

from .references import get_reference

US_PER_CS = 10_000


@dataclass(frozen=True)
class Window:
    lo: int
    hi: int

    def __post_init__(self):
        if not isinstance(self.lo, int) or not isinstance(self.hi, int) or self.lo > self.hi:
            raise ValueError("Expected ordered integer window endpoints")

    @property
    def mid(self):
        return (self.lo + self.hi) / 2

    @classmethod
    def read(cls, row, key="window_us"):
        return cls(*row[key])


@dataclass(frozen=True)
class Duration:
    id: str
    family: str
    start: Window
    end: Window
    lo: float
    hi: float

    @property
    def ratio(self):
        return (self.lo + self.hi) / 2

    @classmethod
    def create(cls, row, profile):
        reference = get_reference(profile, row["reference"])
        start, end = Window.read(row, "start_us"), Window.read(row, "end_us")
        if not reference or end.lo <= start.hi:
            return None
        lo, hi = reference.duration_cs
        return cls(row["id"], reference.family, start, end,
                   lo * US_PER_CS / (end.hi - start.lo),
                   hi * US_PER_CS / (end.lo - start.hi))


def consensus(votes):
    """Require intersecting intervals from independent mechanics and reject ties."""
    if len(votes) < 2:
        return None
    best = []
    strength = (0, 0)
    for candidate in sorted({v.lo for v in votes} | {v.hi for v in votes}):
        matching = [vote for vote in votes if vote.lo <= candidate <= vote.hi]
        score = len({vote.family for vote in matching}), len(matching)
        if score[0] < 2 or score < strength:
            continue
        if score > strength:
            best.clear()
            strength = score
        best.append(matching)
    if not best:
        return None
    lo = min(max(v.lo for v in x) for x in best)
    hi = max(min(v.hi for v in x) for x in best)
    # Equal support at incompatible rates is inconclusive.
    if max(max(v.lo for v in x) for x in best) > min(min(v.hi for v in x) for x in best):
        return None
    chosen = best[0]
    center = median(median(v.ratio for v in chosen if v.family == family)
                    for family in {v.family for v in chosen})
    return min(hi, max(lo, center)), lo, hi, chosen


@dataclass
class Segment:
    id: int
    start_us: int
    end_us: int
    kind: str
    source: str
    evidence: list[str] = field(default_factory=list)
    ratio: float | None = None
    ratio_lo: float | None = None
    ratio_hi: float | None = None
    component: int | None = None
    support: Window | None = None
    rejected: list[str] = field(default_factory=list)


def fit_segment(segment, votes):
    fitted = consensus(votes)
    if fitted:
        segment.ratio, segment.ratio_lo, segment.ratio_hi, accepted = fitted
        segment.source = "mechanism_consensus"
        segment.support = Window(min(v.start.lo for v in accepted), max(v.end.hi for v in accepted))
        segment.evidence.extend(v.id for v in accepted)
    segment.rejected = [v.id for v in votes if v.id not in segment.evidence]


def fit_anchors(segment, rows):
    first, last = rows[0], rows[-1]
    start, end = Window.read(first), Window.read(last)
    start_game, end_game = Window.read(first, "game_time_cs"), Window.read(last, "game_time_cs")
    if start.hi >= end.lo or start_game.hi >= end_game.lo:
        return
    low = (end_game.lo-start_game.hi) * US_PER_CS / (end.hi-start.lo)
    high = (end_game.hi-start_game.lo) * US_PER_CS / (end.lo-start.hi)
    for left, right in zip(rows, rows[1:]):
        a, b = Window.read(left), Window.read(right)
        x, y = Window.read(left, "game_time_cs"), Window.read(right, "game_time_cs")
        if a.hi >= b.lo or x.lo > y.hi:
            return
        low = max(low, (y.lo-x.hi) * US_PER_CS / (b.hi-a.lo))
        high = min(high, (y.hi-x.lo) * US_PER_CS / (b.lo-a.hi))
    if 0 < low <= high:
        segment.ratio = (low+high)/2
        segment.ratio_lo, segment.ratio_hi = low, high
        segment.support = Window(start.lo, end.hi)
        segment.source = "anchor_pair"
        segment.evidence.extend(row["id"] for row in rows)


def rate_islands(votes):
    """Separate chronologically disjoint, independently calibrated speed regimes."""
    if len(votes) < 4:
        return []
    votes = sorted(votes, key=lambda v: v.start.lo)
    for index in range(2, len(votes) - 1):
        left, right = votes[:index], votes[index:]
        if max(v.end.hi for v in left) >= right[0].start.lo:
            continue
        a, b = consensus(left), consensus(right)
        if a and b and (a[2] < b[1] or b[2] < a[1]):
            return (rate_islands(left) or [left]) + (rate_islands(right) or [right])
    return []


class Clock:
    def __init__(self, start, end, evidence, profile=None):
        self.profile = profile
        self.evidence = {row["id"]: row for row in evidence}
        if len(self.evidence) != len(evidence):
            raise ValueError("Clock evidence IDs must be unique")
        self.segments = self.partition(start, end, evidence, profile)
        self.starts = [s.start_us for s in self.segments]
        self.anchors = []
        self.waves = []
        self.origins = []
        self.durations = []
        for row in evidence:
            kind = row["kind"]
            if kind in {"anchor", "wave", "episode_start", "round_start", "flags"}:
                window = Window.read(row)
                segment = self.at(window.lo)
                if segment is None or segment is not self.at(window.hi):
                    continue
                if kind == "anchor":
                    self.anchors.append((window, Window.read(row, "game_time_cs"), row["id"]))
                elif kind in {"wave", "flags"}:
                    self.waves.append((window, row))
                else:
                    self.origins.append((window, row))
        self.waves.sort(key=lambda item: item[0].hi)
        self.origins.sort(key=lambda item: item[0].hi)
        self.anchor_index = {}
        for window, tick, identifier in self.anchors:
            component = self.at(window.lo).component
            if component is not None:
                self.anchor_index.setdefault(component, []).append((window, tick, identifier))

    def partition(self, start, end, evidence, profile):
        points = {start, end}
        intervals, breaks, votes = [], {}, []
        dismissed = {row["at_us"] for row in evidence if row["kind"] == "dismiss_cut"}
        for row in evidence:
            kind = row["kind"]
            if kind in {"pause", "gap", "speed"}:
                window = Window.read(row)
                if window.lo >= end or window.hi <= start:
                    continue
                if window.lo == window.hi:
                    raise ValueError(f"Empty clock segment: {row['id']}")
                points.update((max(start, window.lo), min(end, window.hi)))
                intervals.append((window, row))
            elif kind in {"cut", "rollback", "speed_change"}:
                stamp = row["at_us"]
                if kind == "cut" and stamp in dismissed and row.get("provenance") in {
                        "visual_cut", "visual_cut_candidate"}:
                    continue
                if start <= stamp < end:
                    points.add(stamp)
                    breaks.setdefault(stamp, []).append(row)
            elif kind == "duration":
                vote = Duration.create(row, profile)
                if vote:
                    votes.append(vote)
        segments = []
        bounds = sorted(points)
        for lo, hi in zip(bounds, bounds[1:]):
            active = [r for w, r in intervals if w.lo <= lo < w.hi]
            boundary = breaks.get(lo, [])
            local = [v for v in votes if lo <= v.start.lo and v.end.hi < hi]
            reasons = [r["id"] for r in boundary + active]
            segment = Segment(0, lo, hi, "running", "unknown", reasons)
            if any(r["kind"] == "gap" for r in active):
                segment.kind = "gap"
            elif any(r["kind"] == "pause" for r in active):
                segment.kind, segment.source = "pause", "pause_evidence"
                segment.ratio = segment.ratio_lo = segment.ratio_hi = 0.
                segment.support = Window(lo, hi)
            elif active:
                ratios = {(float(r["ratio"]), float(r.get("ratio_error", 0))) for r in active}
                for rate, error in ratios:
                    if not isfinite(rate) or not isfinite(error) or not 0 <= error < rate:
                        raise ValueError("Clock speed and its lower bound must be positive and finite")
                if len(ratios) == 1:
                    rate, error = ratios.pop()
                    segment.ratio, segment.ratio_lo, segment.ratio_hi = rate, rate-error, rate+error
                    segment.source = "speed_override"
                    segment.support = Window(lo, hi)
            else:
                islands = rate_islands(local)
                if islands:
                    first_start = lo
                    for index, island in enumerate(islands):
                        last_end = hi if index == len(islands)-1 else max(v.end.hi for v in island)+1
                        piece = Segment(0, first_start, last_end, "running", "unknown", list(reasons))
                        fit_segment(piece, island)
                        segments.append(piece)
                        if last_end < hi:
                            first_start = min(v.start.lo for v in islands[index+1])
                            segments.append(Segment(0, last_end, first_start, "gap", "unlocated_speed_change"))
                    continue
                fit_segment(segment, local)
                anchors = sorted((row for row in evidence if row["kind"] == "anchor" and
                                  lo <= row["window_us"][0] <= row["window_us"][1] < hi),
                                 key=lambda row: row["window_us"])
                if segment.ratio is None and len(anchors) >= 2:
                    fit_anchors(segment, anchors)
            segments.append(segment)
        component = None
        for index, segment in enumerate(segments):
            segment.id = index
            if any(row["kind"] != "speed_change" for row in breaks.get(segment.start_us, [])):
                component = None
            if segment.ratio is None:
                component = None
            else:
                if component is None:
                    component = index
                segment.component = component
        return segments

    def at(self, time_us):
        i = bisect_right(self.starts, time_us)-1
        return self.segments[i] if i >= 0 and time_us < self.segments[i].end_us else None

    def delta(self, before, after):
        """Return estimate, bounds and evidence for elapsed game time."""
        def integrate(left, right, bound):
            if left > right:
                opposite = {"ratio_lo": "ratio_hi", "ratio_hi": "ratio_lo"}.get(bound, bound)
                return -integrate(right, left, opposite)
            start, end = self.at(left).id, self.at(right).id
            return sum((min(right, s.end_us)-max(left, s.start_us)) * getattr(s, bound) / US_PER_CS
                       for s in self.segments[start:end+1])

        points = [self.at(t) for t in (before.lo, before.hi, after.lo, after.hi)]
        if any(s is None or s.component is None for s in points) or len({s.component for s in points}) != 1:
            return None
        basis = {identifier for part in self.segments[min(s.id for s in points):max(s.id for s in points)+1]
                 for identifier in part.evidence}
        return (integrate(before.mid, after.mid, "ratio"),
                integrate(before.hi, after.lo, "ratio_lo"),
                integrate(before.lo, after.hi, "ratio_hi"), basis)

    def absolute(self, window):
        segment = self.at(window.lo)
        if segment is None:
            return None
        candidates = []
        for origin, tick, identifier in self.anchor_index.get(segment.component, []):
            difference = self.delta(origin, window)
            if difference is not None:
                value, lo, hi, basis = difference
                candidates.append((tick.mid + value, tick.lo + lo, tick.hi + hi, basis | {identifier}))
        # A directly confirmed instant survives even with no known speed.
        if not candidates:
            candidates = [(tick.mid, tick.lo, tick.hi, {identifier}) for origin, tick, identifier in self.anchors
                          if window == origin and origin.lo == origin.hi]
        if not candidates:
            return None
        lo, hi = max(x[1] for x in candidates), min(x[2] for x in candidates)
        if lo > hi:
            return None
        value = min(hi, max(lo, median(x[0] for x in candidates)))
        return value, lo, hi, set().union(*(x[3] for x in candidates))

    def latest(self, window, rows, kind=None):
        segment = self.at(window.lo)
        if segment is None:
            return None
        for stamp, row in reversed(rows):
            if kind is not None and row["kind"] != kind:
                continue
            origin = self.at(stamp.lo)
            if origin is None or not (origin is segment or origin.component is not None and
                                      origin.component == segment.component):
                continue
            if stamp.lo > window.hi:
                continue
            if stamp.hi > window.lo:
                return None
            return stamp, row
        return None

    def fields(self, window):
        segment = self.at(window.lo)
        result = dict(time_source="unknown", time_status="unknown", time_evidence=[])
        if segment is None or self.at(window.hi) is not segment:
            return result
        result.update(clock_segment_id=segment.id, clock_component_id=segment.component,
                      game_speed_ratio=segment.ratio, game_speed_ratio_min=segment.ratio_lo,
                      game_speed_ratio_max=segment.ratio_hi, time_source=segment.source)
        basis = set(segment.evidence)

        def save(name, interval):
            if interval is None:
                return
            value, lo, hi, ids = interval
            tick = round(value)
            result.update({name + "_cs": tick, name + "_min_cs": floor(lo), name + "_max_cs": ceil(hi)})
            basis.update(ids)

        absolute = self.absolute(window)
        save("game_time", absolute)
        if absolute is not None and segment.ratio is None:
            result.update(time_source="absolute_anchor", time_status="confirmed_anchor")
        if segment.component is not None:
            origin = self.segments[segment.component].start_us
            save("segment_elapsed", self.delta(Window(origin, origin), window))
            bounded = segment.support and segment.support.lo <= window.lo <= window.hi <= segment.support.hi
            result["time_status"] = "bounded" if bounded else "extrapolated"
        for kind, name in (("episode_start", "episode_elapsed"), ("round_start", "round_elapsed")):
            item = self.latest(window, self.origins, kind)
            if item:
                stamp, row = item
                save(name, self.delta(stamp, window))
                basis.add(row["id"])
                if kind == "round_start":
                    result["round_id"] = row.get("round_id")
        wave = self.latest(window, self.waves, "wave")
        flags = self.latest(window, self.waves, "flags")
        if flags:
            result["flag_count"] = flags[1]["flag_count"]
            basis.add(flags[1]["id"])
        if wave:
            start, row = wave
            result.update(wave_id=row["wave_id"], wave_start_min_us=start.lo, wave_start_max_us=start.hi)
            if row.get("flag_count") is not None and (flags is None or flags[0].hi <= start.hi):
                result["flag_count"] = row["flag_count"]
            basis.add(row["id"])
            save("wave_start", self.absolute(start))
            save("wave_elapsed", self.delta(start, window))
        for name in ("game_time", "episode_elapsed", "segment_elapsed"):
            if name + "_cs" in result:
                value = result[name + "_cs"]
                result["time_uncertainty_cs"] = max(value-result[name+"_min_cs"], result[name+"_max_cs"]-value)
                break
        result["time_evidence"] = sorted(basis)
        return result
