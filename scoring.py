"""The only points a game can earn.

Each round survived is +1. A round with no lives lost is +1.1 instead.
Winning is +50. Losing is -20.
Each life lost is -0.1. Each life gained is +0.1.

Nothing else adds or removes points. A tower that never pops, and a startup
that changes the life total on the first round, are remembered as constraints
in the knowledge file. They are not fines.
"""


ROUND = 1.0
PERFECT_ROUND = 1.1
WIN = 50.0
LOSS = -20.0
PER_LIFE_LOST = -0.1
PER_LIFE_GAINED = 0.1


def _num(value):
    value = float(value)
    if abs(value) < 5e-4:
        return "0"
    sign = "-" if value < 0 else ""
    text = ("%.2f" % abs(value)).rstrip("0").rstrip(".")
    return sign + text


class Ledger:
    """Running total for one game. `add` returns the points for that step, and
    the sum of those returns is `total`."""

    def __init__(self):
        self.rounds = 0
        self.perfect = 0
        self.lives_lost = 0
        self.lives_gained = 0
        self.won = False
        self.lost = False

    def add(self, rounds, lives_lost=0, lives_gained=0, won=False, lost=False):
        """Points for `rounds` that were survived in this step.

        A life lost anywhere in the step means those rounds score +1 each.
        The life counter is one number per step, so a leak cannot be pinned to
        one round of a multi-round step. No lives lost means each of them is +1.1.
        """
        n = max(0, int(rounds))
        lost_n = max(0, int(lives_lost))
        gained_n = max(0, int(lives_gained))
        perfect = n if lost_n == 0 else 0
        self.rounds += n
        self.perfect += perfect
        self.lives_lost += lost_n
        self.lives_gained += gained_n
        if won:
            self.won = True
        if lost:
            self.lost = True
        points = perfect * PERFECT_ROUND + (n - perfect) * ROUND
        points += lost_n * PER_LIFE_LOST + gained_n * PER_LIFE_GAINED
        if won:
            points += WIN
        if lost:
            points += LOSS
        return float(points)

    def total(self):
        ordinary = self.rounds - self.perfect
        total = self.perfect * PERFECT_ROUND + ordinary * ROUND
        total += self.lives_lost * PER_LIFE_LOST + self.lives_gained * PER_LIFE_GAINED
        if self.won:
            total += WIN
        if self.lost:
            total += LOSS
        return float(total)

    def as_dict(self):
        return {
            "rounds": int(self.rounds),
            "perfect": int(self.perfect),
            "lives_lost": int(self.lives_lost),
            "lives_gained": int(self.lives_gained),
            "won": bool(self.won),
            "lost": bool(self.lost),
            "total": round(self.total(), 4),
            "text": self.one_line(),
        }

    def one_line(self):
        tag = "win" if self.won else ("loss" if self.lost else "unfinished")
        return "%s  %s rounds (%s perfect)  lives -%s +%s  total %s" % (
            tag, self.rounds, self.perfect, self.lives_lost, self.lives_gained, _num(self.total()))

    def explain(self):
        """Plain-language breakdown a person can check by hand."""
        ordinary = self.rounds - self.perfect
        perfect_pts = self.perfect * PERFECT_ROUND
        ordinary_pts = ordinary * ROUND
        lost_pts = self.lives_lost * PER_LIFE_LOST
        gained_pts = self.lives_gained * PER_LIFE_GAINED
        lines = [
            "Last game",
            "%d perfect %s (no lives lost that round) at +1.1 = %s" % (
                self.perfect, "round" if self.perfect == 1 else "rounds", _signed(perfect_pts)),
            "%d %s survived at +1 = %s" % (
                ordinary, "round" if ordinary == 1 else "rounds", _signed(ordinary_pts)),
        ]
        if self.won:
            lines.append("Win +50")
        elif self.lost:
            lines.append("Loss -20")
        else:
            lines.append("The game had not ended")
        lines.append("%d %s lost at -0.1 = %s" % (
            self.lives_lost, "life" if self.lives_lost == 1 else "lives", _signed(lost_pts)))
        lines.append("%d %s gained at +0.1 = %s" % (
            self.lives_gained, "life" if self.lives_gained == 1 else "lives", _signed(gained_pts)))
        parts = [_num(perfect_pts), _num(ordinary_pts)]
        if self.won:
            parts.append("50")
        elif self.lost:
            parts.append("-20")
        parts.append(_num(lost_pts))
        parts.append(_num(gained_pts))
        lines.append("Total = %s = %s" % (" + ".join(parts).replace("+ -", "- "), _num(self.total())))
        return "\n".join(lines)


def _signed(value):
    value = float(value)
    if value < 0:
        return "-" + _num(abs(value))
    return "+" + _num(value)
