import argparse
import functools
import json
import math
from datetime import datetime
from pathlib import Path

import pygame

WINDOW = 800
PANEL = 200
MARGIN = 20
SQRT3 = math.sqrt(3)
STONE_FRAC = 0.8  # stone radius as fraction of hex radius
EPS = 1e-9
DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
LINE_COLOR = {"black": (220, 0, 0), "white": (0, 60, 230)}
FILL_COLOR = {"black": (255, 200, 200), "white": (200, 215, 255)}
NAME = {"black": "Red", "white": "Blue"}


def parse_args():
    parser = argparse.ArgumentParser(description="Hex grid stone game")
    parser.add_argument("--size", type=int, default=9, help="cells per board side")
    parser.add_argument("--dev", action="store_true", help="enable move history browsing")
    parser.add_argument("--load", type=Path, help="load a saved game (JSON); overrides --size")
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be >= 1")
    return args


def make_cells(n):
    return {
        (q, r): None
        for q in range(-n + 1, n)
        for r in range(-n + 1, n)
        if abs(q + r) <= n - 1
    }


def hex_to_pixel(q, r, radius, center):
    x = radius * SQRT3 * (q + r / 2)
    y = radius * 1.5 * r
    return center[0] + x, center[1] + y


def pixel_to_hex(x, y, radius, center):
    x -= center[0]
    y -= center[1]
    qf = (SQRT3 / 3 * x - y / 3) / radius
    rf = (2 / 3 * y) / radius
    sf = -qf - rf
    q, r, s = round(qf), round(rf), round(sf)
    dq, dr, ds = abs(q - qf), abs(r - rf), abs(s - sf)
    if dq > dr and dq > ds:
        q = -r - s
    elif dr > ds:
        r = -q - s
    return q, r


def hex_corners(cx, cy, radius):
    return [
        (cx + radius * math.cos(math.radians(60 * i - 30)),
         cy + radius * math.sin(math.radians(60 * i - 30)))
        for i in range(6)
    ]


def other(color):
    return "white" if color == "black" else "black"


def hex_dist(a, b):
    dq, dr = a[0] - b[0], a[1] - b[1]
    return max(abs(dq), abs(dr), abs(dq + dr))


def unit(cell):
    """Cell center in unit-radius coordinates (used for all game geometry)."""
    return hex_to_pixel(cell[0], cell[1], 1.0, (0.0, 0.0))


def orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(p1, p2, p3, p4):
    """Proper intersection (interiors cross, not just touching)."""
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < -EPS) and (d3 * d4 < -EPS)


def point_seg_dist(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay)
    t = max(0.0, min(1.0, t))
    return math.hypot(p[0] - a[0] - t * ax, p[1] - a[1] - t * ay)


def stone_links(cells, stone):
    color = cells[stone]
    return [
        (stone, c) for c, s in cells.items()
        if s == color and c != stone and hex_dist(c, stone) <= 2
    ]


def all_links(cells, color):
    stones = [c for c, s in cells.items() if s == color]
    return [
        (a, b) for i, a in enumerate(stones) for b in stones[i + 1:]
        if hex_dist(a, b) <= 2
    ]


def under_link(cell, links):
    p = unit(cell)
    return any(
        cell not in (a, b) and point_seg_dist(p, unit(a), unit(b)) < STONE_FRAC
        for a, b in links
    )


NEAR = [(dq, dr) for dq in range(-2, 3) for dr in range(-2, 3) if abs(dq + dr) <= 2]


@functools.cache
def single_link_geometry(a, b):
    """Cells under link a-b and neighbour steps it blocks (pure geometry)."""
    under, blocked = set(), set()
    pa, pb = unit(a), unit(b)
    near = {(e[0] + dq, e[1] + dr) for e in (a, b) for dq, dr in NEAR}
    for c in near:
        pc = unit(c)
        if c not in (a, b) and point_seg_dist(pc, pa, pb) < STONE_FRAC:
            under.add(c)
        for dq, dr in DIRS:
            nb = (c[0] + dq, c[1] + dr)
            if nb in near and segments_cross(pc, unit(nb), pa, pb):
                blocked.add((c, nb))
    return frozenset(under), frozenset(blocked)


def link_geometry(links):
    """Return (cells under a link, set of blocked neighbour steps).

    A link spans at most 2 hexes, so only cells within hex distance 2 of
    its endpoints can be under it or have a neighbour edge crossing it.
    """
    under, blocked = set(), set()
    for a, b in links:
        u, bl = single_link_geometry(a, b)
        under |= u
        blocked |= bl
    return under, blocked


def territory(cells, n, colors=("black", "white"), allow_enemy=False, protected=()):
    """Return {cell: color} for cells enclosed by one color.

    With allow_enemy=True, regions containing enemy stones still count
    (used to find enemy stones that a move has enclosed). Regions that
    contain any `protected` cell (enemy territory) never count.
    """
    owner = {}
    edge = {c for c in cells if hex_dist(c, (0, 0)) == n - 1}
    for color in colors:
        links = all_links(cells, color)
        under, blocked = link_geometry(links)
        open_cells = {
            c for c, s in cells.items()
            if s != color and c not in under
        }
        seen, regions = set(), []
        for start in open_cells:
            if start in seen:
                continue
            seen.add(start)
            region, stack = [], [start]
            while stack:
                cur = stack.pop()
                region.append(cur)
                for dq, dr in DIRS:
                    nb = (cur[0] + dq, cur[1] + dr)
                    if nb in seen or nb not in open_cells or (cur, nb) in blocked:
                        continue
                    seen.add(nb)
                    stack.append(nb)
            regions.append(region)

        edge_counts = [sum(c in edge for c in reg) for reg in regions]
        max_edge = max(edge_counts, default=0)
        for reg, ec in zip(regions, edge_counts):
            if not allow_enemy and any(cells[c] is not None for c in reg):
                continue  # contains enemy stones
            if any(c in protected for c in reg):
                continue  # contains enemy territory
            if ec > 0 and ec == max_edge:
                continue  # outside (or tie) side
            for c in reg:
                owner[c] = None if c in owner else color
        # Empty cells under own lines: territory if every open neighbour is.
        for c, s in cells.items():
            if s is None and c not in open_cells and c in under:
                nbs = [(c[0] + dq, c[1] + dr) for dq, dr in DIRS]
                if all(nb not in open_cells or owner.get(nb) == color for nb in nbs):
                    owner[c] = None if c in owner else color
    return {c: col for c, col in owner.items() if col}


def edge_sides(cells, owner):
    """(cell, side index, color) for board-edge hex sides bounding territory."""
    result = []
    for c, color in owner.items():
        for dq, dr in DIRS:
            if (c[0] + dq, c[1] + dr) not in cells:
                x, y = hex_to_pixel(dq, dr, 1.0, (0.0, 0.0))
                side = round(math.degrees(math.atan2(y, x)) / 60) % 6
                result.append((c, side, color))
    return result


def board_key(cells):
    return frozenset((c, s) for c, s in cells.items() if s)


def play(cells, cell, color, owner, seen=()):
    """Try to place a stone. Returns True if the move was made.

    `seen` holds board_key()s of earlier positions; recreating one is illegal.
    """
    if cells[cell] is not None:
        return False
    enemy = other(color)
    n = max(hex_dist(c, (0, 0)) for c in cells) + 1
    cells[cell] = color
    captured = set()
    for a, b in stone_links(cells, cell):
        pa, pb = unit(a), unit(b)
        for c, s in cells.items():
            if s == enemy and point_seg_dist(unit(c), pa, pb) < STONE_FRAC:
                captured.add(c)
    for c in captured:
        cells[c] = None
    # Enemy territory left after line hits (ignoring our new stone) is
    # protected: a wall around it does not capture it.
    cells[cell] = None
    enemy_terr = territory(cells, n, colors=(enemy,))
    cells[cell] = color
    # Enemy stones now enclosed by our walls are captured.
    enclosed = territory(cells, n, colors=(color,), allow_enemy=True,
                         protected=enemy_terr)
    for c, col in enclosed.items():
        if cells[c] == enemy:
            captured.add(c)
            cells[c] = None
    if captured:
        cells[cell] = None
        enemy_terr = territory(cells, n, colors=(enemy,))
        cells[cell] = color
    illegal = (
        (owner.get(cell) == enemy and not captured)
        or cell in enemy_terr
        or under_link(cell, all_links(cells, enemy))
        or board_key(cells) in seen
    )
    if illegal:
        for c in captured:
            cells[c] = enemy
        cells[cell] = None
        return False
    return True


def update_territory(cells, n, prev_owner, mover):
    """Recompute territory after `mover` played.

    The mover's own move never shrinks its territory (e.g. by shifting which
    side of a board-edge split counts as 'outside'); only enemy captures can.
    """
    owner = territory(cells, n)
    for c, col in prev_owner.items():
        if col == mover and cells[c] is None and c not in owner:
            owner[c] = mover
    return owner


def legal_moves(cells, color, owner, seen=()):
    """Empty cells where `color` may legally play."""
    result = set()
    for c, s in cells.items():
        if s is None and play(dict(cells), c, color, owner, seen):
            result.add(c)
    return result


def save_game(n, history, pos):
    """Write board size, full history and current position to saves/*.json."""
    folder = Path("saves")
    folder.mkdir(exist_ok=True)
    path = folder / f"game-{datetime.now():%Y%m%d-%H%M%S}.json"
    data = {
        "size": n,
        "pos": pos,
        "history": [
            {
                "turn": turn,
                "passes": passes,
                "stones": [[q, r, s] for (q, r), s in snap.items() if s],
            }
            for snap, turn, _, _, passes in history
        ],
    }
    path.write_text(json.dumps(data, indent=1))
    return path


def load_game(path):
    """Return (size, history, pos); territory is recomputed from stones."""
    data = json.loads(Path(path).read_text())
    n = int(data["size"])
    history = []
    owner = {}
    for entry in data["history"]:
        cells = make_cells(n)
        for q, r, s in entry["stones"]:
            if (q, r) in cells and s in LINE_COLOR:
                cells[(q, r)] = s
        passes = int(entry.get("passes", 0))
        if not (history and passes):  # a pass leaves territory unchanged
            owner = update_territory(cells, n, owner, other(entry["turn"]))
        history.append((cells, entry["turn"], owner, edge_sides(cells, owner), passes))
    pos = max(0, min(len(history) - 1, int(data.get("pos", len(history) - 1))))
    return n, history, pos


def main():
    args = parse_args()
    n, dev = args.size, args.dev
    loaded = load_game(args.load) if args.load else None
    if loaded:
        n = loaded[0]
    cells = make_cells(n)
    # Board spans (2n-1) hexes across: width = sqrt3*R*(2n-1), height = R*(3n-1)
    usable = WINDOW - 2 * MARGIN
    radius = min(usable / (SQRT3 * (2 * n - 1)), usable / (3 * n - 1))
    center = (WINDOW / 2, WINDOW / 2)

    pygame.init()
    screen = pygame.display.set_mode((WINDOW + PANEL, WINDOW))
    pygame.display.set_caption("baduk-tg")
    font = pygame.font.SysFont(None, 40)
    clock = pygame.time.Clock()
    current = "black"
    owner = {}
    sides = []
    passes = 0
    history = [(dict(cells), current, owner, sides, passes)]
    pos = 0
    prev_btn = pygame.Rect(WINDOW + 20, 290, 70, 50)
    next_btn = pygame.Rect(WINDOW + 110, 290, 70, 50)
    pass_btn = pygame.Rect(WINDOW + 20, 370, 160, 50)
    legal_btn = pygame.Rect(WINDOW + 20, 440, 160, 50)
    show_legal = False
    legal_cache = None  # (pos, set of cells)
    status = ""
    running = True

    def show(i):
        nonlocal pos, cells, current, owner, sides, passes
        pos = max(0, min(len(history) - 1, i))
        snap_cells, current, owner, sides, passes = history[pos]
        cells = dict(snap_cells)

    def record():
        nonlocal pos
        del history[pos + 1:]  # playing from the past drops the future
        history.append((dict(cells), current, owner, sides, passes))
        pos += 1

    def seen_boards():
        """Board positions up to the current one (positional superko)."""
        return {board_key(h[0]) for h in history[:pos + 1]}

    if loaded:
        history = loaded[1]
        show(loaded[2])

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif (event.type == pygame.KEYDOWN and event.key == pygame.K_s
                  and event.mod & pygame.KMOD_CTRL):
                status = f"Saved {save_game(n, history, pos).name}"
                print(status)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif dev and event.type == pygame.KEYDOWN and event.key == pygame.K_LEFT:
                show(pos - 1)
            elif dev and event.type == pygame.KEYDOWN and event.key == pygame.K_RIGHT:
                show(pos + 1)
            elif dev and event.type == pygame.MOUSEBUTTONDOWN and prev_btn.collidepoint(event.pos):
                show(pos - 1)
            elif dev and event.type == pygame.MOUSEBUTTONDOWN and next_btn.collidepoint(event.pos):
                show(pos + 1)
            elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                  and legal_btn.collidepoint(event.pos)):
                show_legal = not show_legal
            elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                  and pass_btn.collidepoint(event.pos)):
                if passes < 2:
                    passes += 1
                    current = other(current)
                    record()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and passes < 2:
                cell = pixel_to_hex(*event.pos, radius, center)
                if cell in cells and play(cells, cell, current, owner, seen_boards()):
                    owner = update_territory(cells, n, owner, current)
                    sides = edge_sides(cells, owner)
                    current = other(current)
                    passes = 0
                    record()

        screen.fill("white")
        stone_r = radius * STONE_FRAC
        pix = {c: hex_to_pixel(*c, radius, center) for c in cells}
        for c, (cx, cy) in pix.items():
            corners = hex_corners(cx, cy, radius)
            if c in owner:
                pygame.draw.polygon(screen, FILL_COLOR[owner[c]], corners)
            pygame.draw.polygon(screen, "black", corners, 1)
        for c, side, color in sides:
            corners = hex_corners(*pix[c], radius)
            pygame.draw.line(screen, LINE_COLOR[color], corners[side], corners[(side + 1) % 6], 3)
        for color in ("black", "white"):
            for a, b in all_links(cells, color):
                pygame.draw.line(screen, LINE_COLOR[color], pix[a], pix[b], 3)
        for c, stone in cells.items():
            if stone:
                pygame.draw.circle(screen, stone, pix[c], stone_r)
                pygame.draw.circle(screen, LINE_COLOR[stone], pix[c], stone_r, 3)
        if show_legal and passes < 2:
            if legal_cache is None or legal_cache[0] != (pos, len(history)):
                legal_cache = ((pos, len(history)), legal_moves(cells, current, owner, seen_boards()))
            for c in legal_cache[1]:
                pygame.draw.circle(screen, LINE_COLOR[current], pix[c], radius * 0.2)

        counts = {col: sum(1 for v in owner.values() if v == col) for col in LINE_COLOR}
        if passes >= 2:
            if counts["black"] == counts["white"]:
                result, result_col = "Draw", "black"
            else:
                win = max(counts, key=counts.get)
                result, result_col = f"{NAME[win]} wins", LINE_COLOR[win]
            turn_line = ("Game over", "black")
        else:
            turn_line = (f"Turn: {NAME[current]}", LINE_COLOR[current])
        lines = [
            (f"Red: {counts['black']}", LINE_COLOR["black"]),
            (f"Blue: {counts['white']}", LINE_COLOR["white"]),
            turn_line,
        ]
        if passes >= 2:
            lines.append((result, result_col))
        elif passes == 1:
            lines.append(("Passed", "black"))
        for i, (text, col) in enumerate(lines):
            screen.blit(font.render(text, True, col), (WINDOW + 20, 40 + i * 50))
        buttons = [(pass_btn, "Pass"), (legal_btn, "Legal: on" if show_legal else "Legal: off")]
        for rect, label in buttons:
            pygame.draw.rect(screen, "black", rect, 2)
            img = font.render(label, True, "black")
            screen.blit(img, img.get_rect(center=rect.center))
        if dev:
            screen.blit(font.render(f"Move {pos}/{len(history) - 1}", True, "black"), (WINDOW + 20, 245))
            for rect, label in ((prev_btn, "<"), (next_btn, ">")):
                pygame.draw.rect(screen, "black", rect, 2)
                img = font.render(label, True, "black")
                screen.blit(img, img.get_rect(center=rect.center))
        if status:
            small = pygame.font.SysFont(None, 22)
            screen.blit(small.render(status, True, "black"), (WINDOW + 10, WINDOW - 40))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
