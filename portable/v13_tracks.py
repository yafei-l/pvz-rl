"""Source-relative operation tables for the V13 experts."""

from dataclasses import dataclass

from .pool import Seed as S


@dataclass(frozen=True)
class Move:
    kind: str
    source_time: int
    source_delay: int
    local_delay: int
    target: tuple | None = None
    seed: S | None = None

    @property
    def relative(self):
        return self.source_time + self.source_delay - self.local_delay


def shot(time, row, col):
    return Move("fire", time, 373, 377 if row in (3, 4) else 375, (row, col))


def pair(time, col, rows=(2, 5)):
    return [shot(time, row, col) for row in rows]


def cherry(time, row=2, col=9):
    return Move("plant", time, 100, 99, (row, col), S.CHERRYBOMB)


def ice(time):
    return Move("ice", time, 298, 298, seed=S.ICESHROOM)


def twelve(wave):
    start = -30 if wave in (10, 20) else -95
    moves = [shot(-150, 4, 7)] if wave == 20 else []
    moves += pair(start, 9)
    if wave == 10:
        moves.append(cherry(243))
    if wave in (9, 19, 20):
        moves += pair(start + 601, 9) + pair(start + 1202, 9)
    return moves


def four(wave):
    if wave in (1, 5, 9, 10, 14, 18):
        moves = pair(28, 9) + [ice(323)]
        if wave == 10:
            moves.append(cherry(301))
        if wave == 9:
            moves += pair(1828, 8.3)
        return moves
    if wave in (2, 6, 11, 15, 19):
        return pair(1227, 8.3) + (pair(3027, 8.3) if wave == 19 else [ice(1522)])
    if wave in (3, 7, 12, 16):
        return pair(1227, 8.3) + [ice(1552)]
    if wave == 20:
        return pair(-60, 9) + [ice(300)]
    target = {4: (3, 8), 8: (3, 9), 13: (4, 8), 17: (4, 9)}[wave]
    return [Move("doom", 652, 298, 298, target, S.DOOMSHROOM)]


def god(wave, ice_track):
    # Wiki specifies the rhythm and special targets. These click times adapt
    # V11's P-series impact timing to each source wave length.
    if wave in (10, 20):
        moves = pair(-30, 7)
        return [shot(-150, 4, 7), *moves] if wave == 20 else moves
    if ice_track and wave % 3 == 0:
        return pair(1800 - 200 - 373, 8.3)
    time = (900 if ice_track else 1200) - 200 - 373
    moves = pair(time, 8.3)
    if ice_track and (wave + 1) % 3 == 0:
        moves.append(ice(900 + 20 - 298))
    return moves


TRACKS = {
    "classic-twelve": ("P6", twelve),
    "classic-four": ("PP | I-PP | I-PP | I-N", four),
    "god-six": ("P3", lambda wave: god(wave, False)),
    "god-six-s4": ("S4", lambda wave: god(wave, True)),
    "zoysia-no-cob": ("C4-IO · 部分实现", lambda wave: ()),
}
