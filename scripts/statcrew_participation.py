"""Parse StatCrew (TAS) HTML game reports: starters, player participation and offensive stats per team.

Older official sites (2011-2019) publish these per-game "final book" exports instead of a season report.
Parsing never guesses: a report without a recognizable title, starters and participation block is None
or raises ValueError.
"""

import html as htmlmod
import re
from datetime import date, datetime

DATE = r"[A-Z][a-z]{2,8}\.? \d{1,2}, \d{4}|\d{1,2}/\d{1,2}/\d{2,4}"
TITLE = re.compile(rf"^[ \t]*(?P<visitor>\S[^\n]{{0,40}}?) (?:vs\.?|at) (?P<home>\S[^\n]{{0,40}}?) "
                   rf"\((?P<date>{DATE})(?: at [^)\n]*)?\)[ \t]*$", re.M)
RANK = re.compile(r"^(?:#\d+|No\. ?\d+)\s+")
ENTRY = re.compile(r"(\d{1,2}[A-Z]?)-")
STARTER = re.compile(r"^\s*[A-Z/]{1,5}\s+(\d{1,2}[A-Z]?)\s+(\S.*?)\s*$")
NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$|^\d+-\d+-\d+$")
ROW = re.compile(r"^(?P<name>.*?[A-Za-z].*?)\s+(?P<nums>(?:-?\d+(?:\.\d+)?|\d+-\d+-\d+)(?:\s+(?:-?\d+(?:\.\d+)?|\d+-\d+-\d+))*)$")
CATEGORIES = ("rushing", "passing", "receiving")
HEADER_WORDS = {"no", "no.", "gain", "loss", "net", "td", "lg", "avg", "avg.", "cmp-att-int", "yds", "long", "sack",
                "att", "int", "cmp"}


def text_of(html):
    """Tag-stripped, unescaped text (pages may also embed an escaped JSON copy, which stays unparsed)."""
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html or "")
    html = re.sub(r"(?i)<br\s*/?>", "\n", html)
    return htmlmod.unescape(re.sub(r"<[^>]+>", "", html)).replace("\r", "").replace("\xa0", " ")


def parse_date(text):
    if "/" in text:
        month, day, year = map(int, text.split("/"))
        return date(year + 2000 if year < 100 else year, month, day)
    text = text.replace(".", "").replace("Sept ", "Sep ")
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Unparseable StatCrew date {text!r}")


def team_name(raw):
    return RANK.sub("", raw.strip())


def _label(text, team):
    """Unique position of 'Team:' (case-insensitive) in flattened text."""
    found = [m.start() for m in re.finditer(r"(?<![A-Za-z])" + re.escape(team) + r":\s", text, re.I)]
    if len(found) != 1:
        raise ValueError(f"Participation list for {team!r} found {len(found)} times")
    return found[0]


def _participation(block, teams):
    """'Team: 1-Last, First, 2A-Last, F., ...' for each team -> {team: [(uniform, name)]}."""
    flat = " ".join(block.split())
    starts = sorted((_label(flat, team), team) for team in teams)
    out = {}
    for i, (pos, team) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(flat)
        body = flat[pos + len(team) + 1:end].strip()
        body = body[:-1] if body.endswith(".") else body  # list terminator; 'Brown, C..' keeps the initial's dot
        marks = [m for m in ENTRY.finditer(body) if m.start() == 0 or body[m.start() - 2:m.start()] == ", "]
        if not marks or marks[0].start() != 0:
            raise ValueError(f"Participation list for {team!r} does not start with a uniform entry")
        out[team] = [(m.group(1), body[m.end():(marks[j + 1].start() - 2 if j + 1 < len(marks) else len(body))].strip())
                     for j, m in enumerate(marks)]
        bad = [n for _, n in out[team] if len(n) > 40 or re.search(r"[<>!:\\]|\.\s", n)]
        if bad:
            raise ValueError(f"Participation list for {team!r} is not terminated cleanly: {bad[0][:60]!r}")
    return out


def _starters(block, teams):
    keys = {t.casefold(): t for t in teams}
    out, current = {team: [] for team in teams}, None
    for line in block.splitlines():
        if line.strip().casefold() in keys:
            current = keys[line.strip().casefold()]
        elif current and (m := STARTER.match(line)):
            out[current].append((m.group(1), m.group(2)))
    return out


def _cells(block):
    """One cell per table cell / text token run: '<name> <n> <n>...' lines expand to [name, n, n, ...]."""
    cells = []
    for line in block.splitlines():
        s = line.strip()
        if not s or set(s) <= set("-= "):
            continue
        words = s.split()
        if words[0].casefold().rstrip(".") in CATEGORIES:
            cells.append(words[0])
            continue
        m = ROW.match(s)
        cells.extend([m.group("name").strip(), *m.group("nums").split()] if m else [s])
    return cells


def _value(category, name, nums):
    """[count, yards]: rushing No/Net (4th column), passing Att/Yds, receiving No/Yds."""
    try:
        if category == "passing":
            return [int(nums[0].split("-")[1]), int(nums[1])]
        if category == "rushing":
            return [int(nums[0]), int(nums[3])]
        return [int(nums[0]), int(nums[1])]
    except (IndexError, ValueError):
        raise ValueError(f"Malformed {category} row for {name!r}: {nums}") from None


def _individual(block, teams):
    """Rushing/Passing/Receiving tables -> {team: {category: {raw name: [count, yards]}}}.

    Stacked (team, its tables, next team) and side-by-side layouts both list a category's tables in team
    order, so the k-th table of a category belongs to the k-th team named in the block.
    """
    cells = _cells(block)
    keys = {t.casefold(): t for t in teams}
    order = []
    for c in cells:
        if c.casefold() in keys and keys[c.casefold()] not in order:
            order.append(keys[c.casefold()])
    tables = {c: [] for c in CATEGORIES}
    i = 0
    while i < len(cells):
        category = cells[i].casefold().rstrip(".")
        if category not in CATEGORIES:
            i += 1
            continue
        i += 1
        while i < len(cells) and cells[i].casefold() in HEADER_WORDS:
            i += 1
        rows, closed = {}, False
        while i < len(cells) and not NUMBER.match(cells[i]):
            name, i = cells[i], i + 1
            nums = []
            while i < len(cells) and NUMBER.match(cells[i]):
                nums.append(cells[i])
                i += 1
            if name.startswith("Totals"):
                total = _value(category, name, nums)
                listed = [sum(v[k] for v in rows.values()) for k in (0, 1)]
                if total != listed:
                    raise ValueError(f"{category} rows sum to {listed}, Totals row {total}")
                closed = True
                break
            if name.casefold() in keys or name.casefold().rstrip(".") in CATEGORIES or not nums:
                i -= len(nums) + 1
                break
            value = _value(category, name, nums)
            if name in rows:
                raise ValueError(f"Duplicate {category} line for {name!r}")
            rows[name] = value
        if not closed:
            raise ValueError(f"{category} table ends without a Totals row (rows so far: {list(rows)[:3]})")
        tables[category].append(rows)
    if any(len(t) != 2 for t in tables.values()) or len(order) != 2:
        raise ValueError(f"Individual statistics: tables per category {[len(t) for t in tables.values()]}, "
                         f"teams named {order}")
    return {team: {c: tables[c][k] for c in CATEGORIES} for k, team in enumerate(order)}


def parse_game(html):
    """StatCrew game report -> {'date', 'visitor', 'home', 'teams': {team: {'players', 'stats'}}} or None."""
    text = text_of(html)
    p_at, s_at = text.find("Player participation:"), text.find("Game Starters:")
    if p_at < 0 or s_at < 0 or s_at > p_at:
        return None
    final = text.find("(Final)")
    title = TITLE.search(text, final if final >= 0 else 0)
    if not title:
        raise ValueError("StatCrew report lacks a 'Visitor vs Home (date ...)' title")
    teams = (team_name(title.group("visitor")), team_name(title.group("home")))
    if teams[0].casefold() == teams[1].casefold():
        raise ValueError("StatCrew title names the same team twice")
    ends = [i for i in (text.find(k, p_at) for k in ("Play-by-Play", "Drive Chart", "Scoring Summary")) if i > 0]
    participation = _participation(text[p_at + len("Player participation:"):min(ends or [len(text)])], teams)
    starters = _starters(text[s_at:p_at], teams)
    ind_at = text.find("Individual Statistics (Final)")
    if ind_at < 0:
        raise ValueError("StatCrew report lacks Individual Statistics")
    next_at = text.find("(Final)", ind_at + len("Individual Statistics (Final)"))
    stats = _individual(text[ind_at + len("Individual Statistics (Final)"):next_at if next_at > 0 else len(text)],
                        teams)
    out = {}
    for team in teams:
        players = {}
        for started, rows in (("1", starters[team]), ("0", participation[team])):
            for uniform, name in rows:
                players.setdefault((uniform, name), started)  # two-way starters appear twice
        out[team] = {"players": [{"name": n, "uniform": u, "game_played": "1", "game_started": s}
                                 for (u, n), s in players.items()],
                     "stats": stats[team], "starters": len(set(starters[team]))}
    return {"date": parse_date(title.group("date")).isoformat(), "visitor": teams[0], "home": teams[1],
            "teams": out}


# ---------------------------------------------------------------- Sidearm schedule pages

STATS_LINK = re.compile(r"(?i)\b(stats?|box ?score|game ?book|final ?book)\b")
NOT_REPORT = re.compile(r"(?i)\blive\b|\.pdf$|season stats")


def schedule_games(state, season):
    """Sidearm Nuxt schedule state -> [{'date', 'opponent', 'result', 'score', 'links'}] for one season.

    `links` are the game's file links titled like a stats/box score report (PDFs and live stats excluded).
    """
    schedules = (state or {}).get("pinia", {}).get("schedule", {}).get("schedules") or {}
    keys = [k for k in schedules if k.endswith(f",{season}") and k.split(",")[0].startswith("schedules-football")]
    if len(keys) != 1:
        return None
    games = []
    for g in schedules[keys[0]]["games"]:
        if g.get("type") in ("S", "E"):  # spring games, scrimmages and exhibitions are not season games
            continue
        result = g.get("result") if isinstance(g.get("result"), dict) else {}
        links = [f["gamefileLink"] for f in ((g.get("media") or {}).get("gamefiles") or [])
                 if f.get("gamefileLink") and STATS_LINK.search(f.get("gamefileTitle") or "")
                 and not NOT_REPORT.search(f.get("gamefileTitle") or "") and not NOT_REPORT.search(f["gamefileLink"])]
        score = f"{result.get('team_score')}-{result.get('opponent_score')}" if result.get("team_score") else ""
        games.append({"date": g["date"][:10], "opponent": (g.get("opponent") or {}).get("title"),
                      "result": result.get("status") or "", "score": score, "links": links})
    return games
