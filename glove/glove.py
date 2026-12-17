"""Tube tree -> sizes, needles, KnitScript program -> knitout for a fingerless glove.
Each loop k sits on f(2k) / b(2k - 1), so it always faces an empty needle for transfers."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from knit_script.interpret_knit_script import knit_script_to_knitout

MIN_DIGIT_LOOPS = 5   # the smallest finger tube: 5 loops per side (10 needles)


@dataclass
class GloveSize:
    ease: float = 0.10               # fraction taken off every circumference
    sleeve_cm: float = 3.0           # finger and thumb sleeves
    cuff_rib_cm: float = 4.0
    narrow_every: int = 2            # at most one narrowing every this many rounds
    loops_per_cm: float = 60 / 15.5  # gauge of the relaxed fabric on every other needle
    rows_per_cm: float = 82 / 12.25
    finger_rib_cm: float = 0.6       # rib at the open end of every finger and thumb sleeve

    def loops(self, girth_mm: float) -> float:
        """Loops per side of a tube for a girth of the hand."""
        return girth_mm / 10 * (1 - self.ease) / 2 * self.loops_per_cm

    def rows(self, cm: float) -> int:
        return int(round(cm * self.rows_per_cm))


@dataclass
class Tube:
    name: str
    loops: int               # per side
    rounds: int
    children: list["Tube"] = field(default_factory=list)
    lo: int = 0              # first and last loop number on the bed (1-based)
    hi: int = 0
    narrow_after: list[int] = field(default_factory=list)   # rounds after which the tube narrows
    folds: str = "both"      # narrows at "both" folds (the palm) or the "right" one (finger joins)

    @property
    def is_digit(self) -> bool:
        return not self.children

    @property
    def step(self) -> int:   # loops per side lost per narrowing
        return 2 if self.folds == "both" else 1

    @property
    def final_lo(self) -> int:
        return self.lo + (len(self.narrow_after) if self.folds == "both" else 0)

    @property
    def final_hi(self) -> int:
        return self.hi - len(self.narrow_after)

    @property
    def final_loops(self) -> int:
        return self.loops - self.step * len(self.narrow_after)


def tree(t: Tube) -> str:
    return t.name if t.is_digit else "(" + " ".join(tree(c) for c in t.children) + ")"


def _odd(x: float, least: int = MIN_DIGIT_LOOPS) -> int:
    return max(least, 2 * int(round((x - 1) / 2)) + 1)


def _digit_circumference(arc) -> float:
    t = arc.h_hi - arc.heights[::-1]
    c = arc.circumference[::-1]
    mid = (t >= 0.2 * arc.length) & (t <= 0.75 * arc.length)
    return float(np.median(c[mid] if mid.any() else c)) if len(c) else 0.0


def narrowing_schedule(arc, loops: int, rounds: int, s: GloveSize, step: int = 2) -> list[int]:
    """Rounds after which a tube narrows by `step` loops per side to follow the eased scan girth."""
    if len(arc.circumference) == 0:
        return []
    h = np.asarray(arc.heights, float)
    c = np.asarray(arc.circumference, float)
    # tubes are knitted toward the wrist: round r is at height h_hi - (r + 0.5) / rounds * length
    girth_at = lambda r: float(np.interp(arc.h_hi - (r + 0.5) / rounds * arc.length, h, c))
    target = [s.loops(girth_at(r)) for r in range(rounds)]
    for r in range(1, rounds):
        target[r] = min(target[r], target[r - 1])
    out, current, last = [], loops, -s.narrow_every
    for r in range(rounds - 1):
        too_wide = current - target[r] >= step
        rested = r - last >= s.narrow_every
        if too_wide and rested and current - step >= 2 * MIN_DIGIT_LOOPS:
            out.append(r + 1)
            current -= step
            last = r
    return out


def tubes_from_analysis(an, s: GloveSize) -> Tube:
    """Loops, rounds, narrowing and needles for every tube (digits get an odd number of loops)."""
    def build(nid: int, is_root: bool) -> Tube:
        node, arc = an.nodes[nid], an.arcs[nid]
        parts = [build(c, False) for c in node.children]
        full_length = max(2, s.rows(arc.length / 10))
        if not parts:                                   # a digit: a sleeve, not its full length
            loops = _odd(s.loops(_digit_circumference(arc)))
            rounds = full_length if is_root else min(full_length, max(2, s.rows(s.sleeve_cm)))
            return Tube(f"T{node.order}", loops, rounds)
        name = "J(" + ",".join(part.name for part in parts) + ")"
        t = Tube(name, sum(part.final_loops for part in parts), full_length, parts)
        # finger joins narrow at the right fold only, so the next tube can sit against it
        t.folds = "both" if is_root else "right"
        t.narrow_after = narrowing_schedule(arc, t.loops, t.rounds, s, t.step)
        return t

    if len(an.root.children) != 1:
        raise ValueError("scan does not reduce to a single cuff tube")
    root = build(an.root.children[0], True)

    def depth(t):
        return t.rounds + max((depth(c) for c in t.children), default=0)

    # the scan orders thumb first, but the thumb is knitted last: mirror the tree
    def mirror(t):
        t.children.reverse()
        for c in t.children:
            mirror(c)

    if len(root.children) >= 2 and depth(root.children[0]) < depth(root.children[-1]):
        mirror(root)
    place(root)
    return root


def place(root: Tube) -> None:
    """Needles, left to right in knitting order."""
    nxt = [1]

    def go(t):
        if t.is_digit:
            t.lo, t.hi = nxt[0], nxt[0] + t.loops - 1
        else:
            for c in t.children:
                go(c)
            t.lo, t.hi = t.children[0].final_lo, t.children[-1].final_hi
            assert t.hi - t.lo + 1 == t.loops, t.name
        nxt[0] = t.final_hi + 1
    go(root)


LIBRARY = '''// Fingerless glove, generated by glove.py. Front side of a tube on even front needles,
// back side on odd back needles.

// START, for one tube: tuck around twice, one plain round, the yarn hook lets go
def cast_on(fs, bs):{
	in Leftward direction:{ tuck fs[0::2]; }
	in Rightward direction:{ tuck bs[1::2]; }
	in Leftward direction:{ tuck fs[1::2]; }
	in Rightward direction:{ tuck bs[0::2]; }
	in Leftward direction:{ knit fs; }
	releasehook;
	in Rightward direction:{ knit bs; }
}

// ROUNDS of one tube: front side right to left, back side left to right
def rounds_on(fs, bs, count):{
	for _ in range(count):{
		in Leftward direction:{ knit fs; }
		in Rightward direction:{ knit bs; }
	}
}

// RIB 1x1: each side's purl loops move to the facing needle just before that side knits and
// back right after, so a moved loop never waits while the other side knits
def rib_rounds(count, fk, fp, fpm, bk, bp, bpm):{
	for _ in range(count):{
		xfer fp across to Back bed;
		in Leftward direction:{
			knit fk;
			knit fpm;
		}
		xfer fpm across to Front bed;
		xfer bp across to Front bed;
		in Rightward direction:{
			knit bk;
			knit bpm;
		}
		xfer bpm across to Back bed;
	}
}

// TEXTURE: one round in which some loops are purls, made the way the rib makes them.
// fp, bp: the front and back loops to purl; fpm, bpm: the needles facing them; fs, bs: the loops
// that stay plain; fe, be: the loop at each fold, always plain.
def purl_round(fp, fpm, fs, fe, bp, bpm, bs, be):{
	xfer fp across to Back bed;
	in Leftward direction:{
		knit fe;
		knit fs;
		knit fpm;
	}
	xfer fpm across to Front bed;
	xfer bp across to Front bed;
	in Rightward direction:{
		knit be;
		knit bs;
		knit bpm;
	}
	xfer bpm across to Back bed;
}

// BIND-OFF: knit a loop, hang a spare tuck on the facing needle, move the loop onto its neighbour
def bind_off_front(first, last):{
	for n in range(first, last - 1, -2):{
		in Leftward direction:{ knit Front_Needles[n]; }
		in Rightward direction:{ tuck Back_Needles[n]; }
		xfer Front_Needles[n] 2 to Left to Back bed;
		xfer Back_Needles[n - 2] across to Front bed;
	}
}

def bind_off_back(first, last):{
	for n in range(first, last + 1, 2):{
		in Rightward direction:{ knit Back_Needles[n]; }
		in Leftward direction:{ tuck Front_Needles[n]; }
		xfer Back_Needles[n] 2 to Right to Front bed;
		xfer Front_Needles[n + 2] across to Back bed;
	}
}

// NARROWING: one loop off each fold of each side (2 loops per side), with the bind-off's two
// moves: to the facing needle (rack 0) and on to the neighbour (rack 2), or the other way round.
// The neighbour then holds 2 loops; the next round knits through both.
// fl, fr: the front side's first and last needle; bl, br: the back side's.
def narrow(fl, fr, bl, br):{
	xfer Front_Needles[fr] 2 to Left to Back bed;
	xfer Back_Needles[fr - 2] across to Front bed;
	xfer Front_Needles[fl] across to Back bed;
	xfer Back_Needles[fl] 2 to Right to Front bed;
	xfer Back_Needles[bl] 2 to Right to Front bed;
	xfer Front_Needles[bl + 2] across to Back bed;
	xfer Back_Needles[br] across to Front bed;
	xfer Front_Needles[br] 2 to Left to Back bed;
}

// the same moves at the right fold only (fr: the front side's last needle, br: the back side's)
def narrow_right(fr, br):{
	xfer Front_Needles[fr] 2 to Left to Back bed;
	xfer Back_Needles[fr - 2] across to Front bed;
	xfer Back_Needles[br] across to Front bed;
	xfer Front_Needles[br] 2 to Left to Back bed;
}

// LET GO of what is left, in two rows
def let_go(back_loops, front_loops):{
	drop back_loops;
	with Racking as 1:{ drop front_loops; }
}
'''


def _needles(lo: int, hi: int) -> str:
    """The KnitScript needle lists of loops lo..hi: front side, back side."""
    return f"Front_Needles[{2 * lo} : {2 * hi + 1} : 2], Back_Needles[{2 * lo - 1} : {2 * hi} : 2]"


def _rib_needles(lo: int, hi: int) -> str:
    """The six needle lists of a 1x1 rib on loops lo..hi (knits, purls, purl targets per side)."""
    left, right = 2 * lo, 2 * hi
    return (f"Front_Needles[{left} : {right + 1} : 4], Front_Needles[{left + 2} : {right + 1} : 4], "
            f"Back_Needles[{left + 2} : {right + 1} : 4],\n\t           "
            f"Back_Needles[{left + 1} : {right} : 4], Back_Needles[{left - 1} : {right} : 4], "
            f"Front_Needles[{left - 1} : {right} : 4]")


def _diamond(col: float, row: float, w: float, h: float) -> float:
    """0 at the centre of the nearest w x h diamond, 1 on its edge."""
    return abs((col + w / 2) % w - w / 2) / (w / 2) + abs((row + h / 2) % h - h / 2) / (h / 2)


def _bands(root: Tube):
    """Knuckles to wrist: seed, purl ridge, basket blocks, purl ridge, lattice diamonds."""
    top = _pattern_row(root)                              # the round the thumb joins on
    half_loop = (root.lo + root.hi) % 2 == 1              # the middle of the palm is between two loops
    bw, bh = (6, 10) if half_loop else (5, 8)             # a block that is centred on the middle
    room = root.rounds - 9                                # rounds for blocks and diamonds
    block_rows = max(1, round((room - 20) / bh))
    while block_rows > 1 and room - bh * block_rows < 12:
        block_rows -= 1
    basket_end = 4 + bh * block_rows                      # rounds counted from the thumb join
    h = room - bh * block_rows                            # the height of a diamond

    def chart(col: float, row: int) -> bool:
        y = row - top
        if y < 0:
            return (col // 1 + row) % 2 == 0           # seed
        if y < 4:
            return y in (1, 2)
        if y < basket_end:
            return ((col + bw / 2) // bw + (y - 4) // bh) % 2 == 0
        if y < basket_end + 4:
            return y - basket_end in (1, 2)
        if y >= basket_end + 4 + h:
            return False
        v = y - (basket_end + 4) - (h - 1) / 2            # 0 in the middle of the diamonds
        return abs(_diamond(col, v, 12, h) - 1) < 0.2 or _diamond(col, v, 12, h) < 0.17
    return chart


def _runs(loops: list[int]) -> list[tuple[int, int]]:
    """[3, 4, 5, 9] -> [(3, 5), (9, 9)]"""
    runs = []
    for k in loops:
        if runs and k == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], k)
        else:
            runs.append((k, k))
    return runs


def _chart_round(lo: int, hi: int, purls: list[int]) -> str:
    """A purl_round call on loops lo..hi with these loops purled on both sides."""
    def needles(bed: str, loops: list[int], shift: int) -> str:
        return " + ".join(f"{bed}_Needles[{2 * a + shift} : {2 * b + shift + 1} : 2]"
                          for a, b in _runs(loops)) or "[]"
    stay = [k for k in range(lo + 1, hi) if k not in purls]
    return (f"purl_round({needles('Front', purls, 0)}, {needles('Back', purls, 0)},\n\t\t"
            f"{needles('Front', stay, 0)}, {needles('Front', [lo], 0)} + {needles('Front', [hi], 0)},\n\t\t"
            f"{needles('Back', purls, -1)}, {needles('Front', purls, -1)},\n\t\t"
            f"{needles('Back', stay, -1)}, {needles('Back', [lo], -1)} + {needles('Back', [hi], -1)});")


def _chart_lines(lo: int, hi: int, count: int, start: int, chart, row0: int, col0: float) -> list[str]:
    """KnitScript for `count` charted rounds of a join on loops lo..hi, from its round `start`."""
    lines, plain = [], 0
    for r in range(start, start + count):
        purls = [k for k in range(lo + 1, hi) if r > 0 and chart(k - col0, row0 + r)]
        if purls and plain:
            lines.append(f"\trounds_on({_needles(lo, hi)}, {plain});")
            plain = 0
        if purls:
            lines.append("\t" + _chart_round(lo, hi, purls))
        else:
            plain += 1
    if plain:
        lines.append(f"\trounds_on({_needles(lo, hi)}, {plain});")
    return lines


def _pattern_row(t: Tube) -> int:
    """The chart row a join starts on: rows count from the first finger join."""
    return max((_pattern_row(c) + c.rounds for c in t.children if not c.is_digit), default=0)


def _round_lines(lo: int, hi: int, count: int, start: int, row0: int, col0: float, chart) -> list[str]:
    """KnitScript for `count` rounds of a join on loops lo..hi, from the join's round `start`."""
    if hi - lo + 1 >= 5:
        return _chart_lines(lo, hi, count, start, chart, row0, col0)
    return [f"\trounds_on({_needles(lo, hi)}, {count});"] if count else []


def _tube_lines(t: Tube, s: GloveSize, col0: float, chart) -> list[str]:
    """KnitScript for a tube and its parts, in knitting order."""
    if t.is_digit:
        lines = ["with Carrier as c1:{",                       # every digit starts with new yarn
                 f"\t// {t.name}: {t.loops} loops per side, needles {2 * t.lo - 1} to {2 * t.hi}, "
                 f"{t.rounds} rounds",
                 f"\tcast_on({_needles(t.lo, t.hi)});"]        # the cast-on ends with one plain round
        rib = min(s.rows(s.finger_rib_cm), t.rounds - 1)
        if rib:
            lines.append(f"\trib_rounds({rib}, {_rib_needles(t.lo, t.hi)});")
        if t.rounds - 1 - rib > 0:
            lines.append(f"\trounds_on({_needles(t.lo, t.hi)}, {t.rounds - 1 - rib});")
        return lines
    lines = []
    for part in t.children:
        lines += _tube_lines(part, s, col0, chart)
        if part is not t.children[-1]:                         # the last part's yarn knits the join
            lines += [f"\t// {part.name} waits; its yarn is cut", "\tcut c1;\n}"]
    lines.append(f"\t// {t.name}: joined by knitting straight across, {t.loops} loops per side, {t.rounds} rounds")
    if t.narrow_after:
        folds = "both folds" if t.folds == "both" else "right fold"
        lines.append(f"\t//   narrowing by {t.step} loop(s) per side ({folds}) after rounds {t.narrow_after}")
    lo, hi, done = t.lo, t.hi, 0
    for r in t.narrow_after + [t.rounds]:
        if r > done:
            lines += _round_lines(lo, hi, r - done, done, _pattern_row(t), col0, chart)
            done = r
        if r == t.rounds:
            break
        if t.folds == "both":
            lines.append(f"\tnarrow({2 * lo}, {2 * hi}, {2 * lo - 1}, {2 * hi - 1});"
                         f"   // now {hi - lo - 1} loops per side")
            lo, hi = lo + 1, hi - 1
        else:
            lines.append(f"\tnarrow_right({2 * hi}, {2 * hi - 1});   // now {hi - lo} loops per side")
            hi -= 1
    assert (lo, hi) == (t.final_lo, t.final_hi), t.name
    return lines


def _wrist_lines(left: int, right: int, rib_rounds: int) -> str:
    """KnitScript for the wrist; left, right: the first and last front needle the palm ends on."""
    return f"""
	// WRIST RIB: every second loop of each side is a purl
	front_knits = Front_Needles[{left} : {right + 1} : 4];
	front_purls = Front_Needles[{left + 2} : {right + 1} : 4];
	front_purls_moved = Back_Needles[{left + 2} : {right + 1} : 4];
	back_knits = Back_Needles[{left + 1} : {right} : 4];
	back_purls = Back_Needles[{left - 1} : {right} : 4];
	back_purls_moved = Front_Needles[{left - 1} : {right} : 4];
	rib_rounds({rib_rounds}, front_knits, front_purls, front_purls_moved, back_knits, back_purls, back_purls_moved);

	// CLOSE THE WRIST EDGE all the way around
	bind_off_front({right}, {left + 2});
	in Leftward direction:{{ knit Front_Needles[{left}]; }}
	xfer Front_Needles[{left}] 1 to Left to Back bed;
	bind_off_back({left - 1}, {right - 3});
	in Rightward direction:{{ knit Back_Needles[{right - 1}]; }}

	// FLAG: a small strip that holds the last loop until the yarn tail is knotted through it
	flag = Front_Needles[{right - 1} : {right + 4} : 2];
	xfer Back_Needles[{right - 1}] across to Front bed;
	in Leftward direction:{{
		tuck flag[1];
		knit flag[0];
	}}
	in Rightward direction:{{
		knit flag[0];
		knit flag[1];
	}}
	in Leftward direction:{{
		tuck flag[2];
		knit flag[1];
		knit flag[0];
	}}
	in Rightward direction:{{ knit flag; }}
	for _ in range(5):{{
		in Leftward direction:{{ knit flag; }}
		in Rightward direction:{{ knit flag; }}
	}}

	// FINISH
	cut c1;
	let_go(Back_Loops, Front_Loops);
}}"""


def program(root: Tube, s: GloveSize) -> str:
    """The whole KnitScript program."""
    wrist = _wrist_lines(2 * root.final_lo, 2 * root.final_hi, max(2, s.rows(s.cuff_rib_cm)))
    return "\n".join([LIBRARY, f"// tube tree: {tree(root)}", *_tube_lines(root, s, (root.lo + root.hi) / 2, _bands(root)), wrist]) + "\n"


def compile_ks(ks_path: Path, out_k: Path) -> None:
    """KnitScript -> knitout, with ;!knitout-2 first and Position Center."""
    for name in ("KnitScript Console", "KnitScript Warnings", "KnitScript Errors"):
        logging.getLogger(name).disabled = True
    knit_script_to_knitout(str(ks_path), str(out_k), pattern_is_filename=True)
    lines = [";;Position: Center" if line.startswith(";;Position:") else line
             for line in out_k.read_text().splitlines() if line != ";!knitout-2"]
    out_k.write_text("\n".join([";!knitout-2"] + lines) + "\n")


def write_glove(root: Tube, s: GloveSize, out_k: str | Path) -> None:
    """Write the KnitScript program (.ks) and its knitout (.k)."""
    out_k = Path(out_k)
    ks_path = out_k.with_suffix(".ks")
    ks_path.write_text(program(root, s))
    compile_ks(ks_path, out_k)
