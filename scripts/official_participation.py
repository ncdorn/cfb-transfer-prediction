"""Fetch and parse official Sidearm football stats pages; parsing never guesses missing values."""

import gzip
import hashlib
import json
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

RAW_DIR = Path("data/raw/regular_season_participation/official_v2")  # labels-v3; official_v1 is the frozen labels-v2 cache
NUXT = re.compile(r'<script type="application/json"[^>]*id="__NUXT_DATA__"[^>]*>(.*?)</script>', re.S)
WRAPPERS = {"ShallowReactive", "Reactive", "Ref", "ShallowRef", "EmptyRef", "EmptyShallowRef"}
_locks, _last, _guard = {}, {}, threading.Lock()


def raw_paths(url, raw_dir=RAW_DIR):
    parts = urlsplit(url)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", (parts.path.strip("/") + "_" + parts.query).strip("_")) or "index"
    return raw_dir / parts.netloc / f"{slug}.html.gz", raw_dir / parts.netloc / f"{slug}.json"


def fetch(url, user_agent, min_interval, raw_dir=RAW_DIR, reuse=True):
    """Return (metadata, html). Cached responses are reused; every fetch is saved with its hash."""
    body_path, meta_path = raw_paths(url, raw_dir)
    if reuse and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["url"] != url:
            raise ValueError(f"Cached URL mismatch: {meta_path}")
        if not body_path.exists():
            return meta, None
        raw = gzip.decompress(body_path.read_bytes())
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"Cached body hash mismatch: {body_path}")
        return meta, raw.decode("utf-8", "replace")
    domain = urlsplit(url).netloc
    with _guard:
        lock = _locks.setdefault(domain, threading.Lock())
    with lock:
        wait = _last.get(domain, 0) + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        meta = {"url": url, "retrieved_at": datetime.now(timezone.utc).isoformat()}
        raw = None
        try:
            with urlopen(Request(url, headers={"User-Agent": user_agent}), timeout=60) as response:
                raw = response.read()
                meta.update(http_status=response.status, effective_url=response.geturl(),
                            content_type=response.headers.get("Content-Type"))
        except HTTPError as exc:
            meta.update(http_status=exc.code, effective_url=exc.geturl(), error=f"HTTP {exc.code}")
        except (URLError, TimeoutError, ConnectionError) as exc:
            meta.update(http_status=None, error=f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}")
        _last[domain] = time.monotonic()
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        meta.update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        body_path.write_bytes(gzip.compress(raw, 6))
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    return meta, None if raw is None else raw.decode("utf-8", "replace")


def nuxt_state(html):
    """Decode Nuxt's devalue-style __NUXT_DATA__ array into nested Python objects."""
    match = NUXT.search(html or "")
    if not match:
        return None
    table, memo = json.loads(match.group(1)), {}

    def hydrate(index):
        if index in memo:
            return memo[index]
        value = table[index]
        if isinstance(value, list):
            if value and isinstance(value[0], str) and value[0] in WRAPPERS:
                memo[index] = result = hydrate(value[1]) if len(value) > 1 else None
            elif value and isinstance(value[0], str) and value[0] in ("Set", "Date"):
                memo[index] = result = value[1] if value[0] == "Date" else [hydrate(x) for x in value[1:]]
            else:
                memo[index] = result = []
                result.extend(hydrate(x) for x in value)
            return result
        if isinstance(value, dict):
            memo[index] = result = {}
            for key, item in value.items():
                result[key] = hydrate(item)
            return result
        memo[index] = value
        return value

    return hydrate(0)


def only_value(mapping, what):
    if not isinstance(mapping, dict) or len(mapping) != 1:
        raise ValueError(f"Expected exactly one {what} entry")
    return next(iter(mapping.values()))


def integer(value):
    """Parse an integer stat string; anything else (blank, dict placeholder) is None."""
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value)
    return None


def parse_season(html):
    """Season page -> team, game list, per-player GP and offensive season totals."""
    state = nuxt_state(html)
    stats = (state or {}).get("pinia", {}).get("statsSeason", {}).get("cumulativeStats")
    if not stats:
        return None
    cume = only_value(stats, "cumulative stats")
    if not cume:
        return None  # archived season page without a cumulative report
    if not cume.get("gameByGameStats") or not cume.get("overallIndividualStats"):
        raise ValueError("Season stats payload lacks game-by-game or individual statistics")
    games = [{"date": g["date"], "opponent": g["opponent"], "is_at_home": g["isAtHome"],
              "result": g["result"], "score": g["score"], "boxscore_url": g["boxscoreUrl"]}
             for g in cume["gameByGameStats"]["ourOffensiveStats"] if not g["isAFooterStat"]]
    # Display names/roster IDs are Sidearm bio links (sometimes by jersey, to the wrong athlete);
    # identity uses the raw stat-file name whenever it is present.
    players = [{"name": p["nameFromStats"] or p["playerName"], "display_name": p["playerName"],
                "name_from_stats": p["nameFromStats"],
                "uniform": p["playerUniform"], "roster_id": p["playerRosterBioId"],
                "player_url": p["playerUrl"], "gp": integer(p["gamesPlayed"]),
                "gp_raw": p["gamesPlayed"]}
               for p in cume["gameByGameStats"]["playerGameByGameStats"] if not p["isAFooterStat"]]
    individual = cume["overallIndividualStats"]["individualStats"]
    fields = {"individualPassingStats": ("passing", "attempts", "yards"),
              "individualRushingStats": ("rushing", "attempts", "net"),
              "individualReceivingStats": ("receiving", "number", "yards")}
    totals, team = [], {}
    for key, (category, count, yards) in fields.items():
        for row in individual.get(key) or []:
            if row["isAFooterStat"] and row["playerName"] == "Total":
                team[category] = integer(row[count])
            if not row["isAFooterStat"]:
                totals.append({"category": category, "name": row["nameFromStats"] or row["playerName"],
                               "display_name": row["playerName"], "roster_id": row["playerRosterBioId"],
                               "uniform": row["playerUniform"], "gp": integer(row["gamesPlayed"]),
                               "count": integer(row[count]), "yards": integer(row[yards])})
    return {"team": cume["ourTeamName"], "team_code": cume["ourTeamId"], "record": cume["record"],
            "pdf": cume["pdfDoc"], "games": games, "players": players, "totals": totals,
            "team_totals": team, "platform": "sidearm_nuxt"}


class _Tables(HTMLParser):
    """Collect every <table>: caption, header texts and rows of (text, data-player-id, href) cells."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self.stack, self.cell, self.in_caption = [], [], None, False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table":
            self.stack.append({"caption": "", "headers": [], "rows": [], "row": None})
        elif not self.stack:
            return
        elif tag == "caption":
            self.in_caption = True
        elif tag == "tr":
            self.stack[-1]["row"] = []
        elif tag in ("td", "th") and self.stack[-1]["row"] is not None:
            self.cell = {"text": "", "player_id": None, "href": None, "header": tag == "th" and "scope" in attrs
                         and attrs["scope"] == "col"}
        elif tag == "a" and self.cell is not None:
            self.cell["player_id"] = self.cell["player_id"] or attrs.get("data-player-id")
            self.cell["href"] = self.cell["href"] or attrs.get("href")
        elif tag == "button" and self.cell is not None:
            self.cell["skip"] = True

    def handle_endtag(self, tag):
        if not self.stack:
            return
        table = self.stack[-1]
        if tag == "caption":
            self.in_caption = False
        elif tag == "button" and self.cell is not None:
            self.cell.pop("skip", None)
        elif tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = " ".join(self.cell["text"].split())
            table["row"].append(self.cell)
            self.cell = None
        elif tag == "tr" and table["row"] is not None:
            row, table["row"] = table["row"], None
            if row and all(c["header"] for c in row):
                table["headers"] = [c["text"] for c in row]
            elif row:
                table["rows"].append(row)
        elif tag == "table":
            table.pop("row")
            table["caption"] = " ".join(table["caption"].split())
            self.tables.append(self.stack.pop())

    def handle_data(self, data):
        if self.stack and self.in_caption:
            self.stack[-1]["caption"] += data
        elif self.cell is not None and not self.cell.get("skip"):
            self.cell["text"] += data


def html_tables(html):
    parser = _Tables()
    parser.feed(html)
    return parser.tables


def table(tables, caption):
    found = [t for t in tables if t["caption"] == caption]
    if len(found) != 1:
        raise ValueError(f"Expected one '{caption}' table, found {len(found)}")
    return found[0]


def column(t, name):
    if t["headers"].count(name) != 1:
        raise ValueError(f"Table '{t['caption']}' lacks a unique '{name}' column")
    return t["headers"].index(name)


def parse_classic_season(html):
    """Classic Sidearm cumulative page -> the same structure as parse_season."""
    if "Player Participation</caption>" not in (html or ""):
        return None
    tables = html_tables(html)
    results = table(tables, "Game By Game Results")
    games = []
    for row in results["rows"]:
        if not re.fullmatch(r"\d{1,2}/\d{1,2}(/\d{4})?", row[0]["text"]):
            continue
        games.append({"date": row[0]["text"], "opponent": re.sub(r"^(vs\.?|at)\s+", "", row[1]["text"]),
                      "is_at_home": None, "result": row[2]["text"], "score": row[3]["text"],
                      "boxscore_url": row[1]["href"]})
    part = table(tables, "Player Participation")
    players = [{"name": r[1]["text"], "display_name": r[1]["text"], "name_from_stats": None,
                "uniform": r[0]["text"], "roster_id": r[1]["player_id"],
                "player_url": None, "gp": integer(r[2]["text"]), "gp_raw": r[2]["text"]}
               for r in part["rows"] if r[1]["text"] not in ("Total", "Opponents")]
    totals, team = [], {}
    for caption, category, count in (("Individual Passing Statistics", "passing", "ATT"),
                                     ("Individual Rushing Statistics", "rushing", "ATT"),
                                     ("Individual Receiving Statistics", "receiving", "NO")):
        t = table(tables, caption)
        gp, n = column(t, "GP"), column(t, count)
        yds = column(t, "Net" if category == "rushing" else "YDS")
        for r in t["rows"]:
            if r[1]["text"] == "Total" and len(r) > n:
                team[category] = integer(r[n]["text"])
            if r[1]["text"] not in ("Total", "Opponents") and len(r) > yds:
                totals.append({"category": category, "name": r[1]["text"], "roster_id": r[1]["player_id"],
                               "uniform": r[0]["text"], "gp": integer(r[gp]["text"]),
                               "count": integer(r[n]["text"]), "yards": integer(r[yds]["text"])})
    headers = table(tables, "Overall Team Statistics")["headers"]
    if len(headers) != 3 or not headers[2].startswith("Opponents"):
        raise ValueError("Unexpected Overall Team Statistics header")
    name = headers[1]
    return {"team": name, "team_code": None, "record": None, "pdf": None, "games": games,
            "players": players, "totals": totals, "team_totals": team, "platform": "sidearm_classic"}


def parse_classic_box(html):
    """Classic Sidearm box score -> tenant starters + Player Participation list (no stats needed)."""
    if "Player Participation</h4>" not in (html or ""):
        return None
    graphic = html[html.index('class="box-score-graphic"'):html.index("</figure>")]
    tenant = re.findall(r'<img src="[^"]*/site/site\.png[^"]*" alt="([^"]*) logo"', graphic)
    if len(set(tenant)) != 1:
        raise ValueError("Classic box score must identify exactly one tenant team")
    section = html[html.index('id="starters"'):]
    reserves_at = section.index("Player Participation</h4>")
    starters, reserves = html_tables(section[:reserves_at]), html_tables(section[reserves_at:])
    # Starters appear as one table per team, or offense/defense tables per team, in the same team order.
    if len(starters) not in (2, 4) or len(reserves) != 2:
        raise ValueError("Classic box score needs 2 or 4 starter tables and two participation tables")
    side = [i for i, t in enumerate(reserves) if t["caption"] == tenant[0]]
    if len(side) != 1:
        raise ValueError(f"No unique participation table for tenant {tenant[0]}")
    half = len(starters) // 2
    mine = starters[side[0] * half:(side[0] + 1) * half]
    if half == 2 and len({t["caption"].split(" - ")[0] for t in mine}) != 1:
        raise ValueError("Offense/defense starter tables do not belong to one team")
    players = [{"name": r[1]["text"], "display_name": r[1]["text"], "uniform": r[0]["text"], "roster_id": None,
                "game_played": "1", "game_started": started, "stats": None}
               for started, tables in (("1", mine), ("0", [reserves[side[0]]])) for t in tables for r in t["rows"]]
    names = [name for name in (p["name"] for p in players)]
    if len(names) != len(set(names)):
        players = list({(p["name"], p["uniform"]): p for p in players}.values())  # two-way starters
    date = re.search(r"<title>[^<]* on (\d{1,2}/\d{1,2}/\d{4})", html)
    return {"date": date and date.group(1), "team": tenant[0], "team_code": None, "opponent": None,
            "players": players}


def parse_box(html):
    """Box score -> date, our team's complete gamePlayed list, and offensive stats per player."""
    state = nuxt_state(html)
    box = (state or {}).get("pinia", {}).get("boxscore", {}).get("boxscore")
    if not box:
        return None
    box = only_value(box, "box score")
    ours = [box[side] for side in ("homeTeam", "visitingTeam") if box[side]["isTenantTeam"]]
    if len(ours) != 1:
        raise ValueError("Box score must contain exactly one tenant team")
    team, players = ours[0], []
    plays = {"PassPlay": ("passing", "attempts", "yards"), "RushPlay": ("rushing", "attempts", "yards"),
             "ReceptionPlay": ("receiving", "number", "yards")}
    for p in team["players"]:
        stats = {}
        for play in p.get("plays") or []:
            if play["typeOf"] in plays:
                category, count, yards = plays[play["typeOf"]]
                if category in stats:
                    raise ValueError(f"Duplicate {category} line for {p['name']}")
                stats[category] = [integer(play[count]), integer(play[yards])]
        players.append({"name": p["checkName"] or p["name"], "display_name": p["name"], "uniform": p["uniform"],
                        "roster_id": p["rosterPlayerId"], "game_played": p["gamePlayed"],
                        "game_started": p["gameStarted"], "stats": stats})
    return {"date": box["gameDate"], "team": team["name"], "team_code": team["id"],
            "opponent": box["opponentTeam"] if isinstance(box["opponentTeam"], str) else None,
            "players": players}


# ---------------------------------------------------------------- WMT Games (wmt.games proxy API)

WMT_SEASON = re.compile(r"wmt\.games/([a-z0-9_-]+)/stats/season/(\d+)")


def wmt_season_id(html):
    """Season-specific WMT team ID embedded in a school's /stats/season/YYYY page (None unless unique)."""
    found = set(WMT_SEASON.findall(html or ""))
    return found.pop()[1] if len(found) == 1 else None


def wmt_json(text):
    import base64
    data = json.loads(text)
    if isinstance(data, dict) and set(data) == {"__gz"}:
        data = json.loads(gzip.decompress(base64.b64decode(data["__gz"])))
    return data


def _cells(row):
    return {cell["key"]: cell for cell in row if cell.get("key")}


def _wmt_tables(node):
    for table in node.get("tables") or []:
        yield table
    for child in node.get("children") or []:
        yield from _wmt_tables(child)


def _wmt_table(tabs, tab, title):
    node = [t for t in tabs if t["title"] == tab]
    found = [t for n in node for t in _wmt_tables(n) if t["title"] == title] if node else []
    if len(found) != 1:
        raise ValueError(f"Expected one WMT '{tab}/{title}' table, found {len(found)}")
    return found[0]


def _wmt_child_table(tabs, tab, child):
    node = [t for t in tabs if t["title"] == tab]
    found = [c for n in node for c in _wmt_children(n) if c["title"] == child]
    if len(found) != 1 or len(found[0].get("tables") or []) != 1:
        raise ValueError(f"Expected one WMT '{tab}/{child}' table")
    return found[0]["tables"][0]


def _wmt_children(node):
    for child in node.get("children") or []:
        yield child
        yield from _wmt_children(child)


def wmt_int(cell):
    value = cell["value"] if cell else None
    return value if isinstance(value, int) else integer(value) if isinstance(value, str) else None


def parse_wmt_season(text):
    """WMT season JSON -> the parse_season structure; games link to the full game JSON."""
    data = wmt_json(text)
    tabs = data["tabs"]
    results = _wmt_child_table(tabs, "Game by Game", "Results")
    games = []
    for row in results["body"]:
        c = _cells(row)
        game_id = c["gameDate"].get("meta", {}).get("gameId")
        games.append({"date": c["gameDate"]["value"], "opponent": re.sub(r"^(at|vs\.?)\s+|\*$", "",
                                                                         c["opponent"]["value"]).strip(),
                      "is_at_home": None, "result": c["result"]["value"], "score": c["score"]["value"],
                      "boxscore_url": f"https://wmt.games/proxy-api/games/{game_id}?view=full" if game_id else None})
    part = _wmt_table(tabs, "Miscellaneous", "Participation")
    players = []
    for row in part["body"]:
        c = _cells(row)
        players.append({"name": c["name"]["value"], "display_name": c["name"]["value"], "name_from_stats": None,
                        "uniform": c["jersey"]["value"], "roster_id": str(c["name"].get("meta", {}).get("personId")),
                        "player_url": None, "gp": wmt_int(c.get("sGames")), "gp_raw": c.get("sGames", {}).get("value")})
    totals, team = [], {}
    for child, category, count, yards in (("Passing", "passing", "sPassAttempts", "sPassYards"),
                                          ("Rushing", "rushing", "sRushes", "sRushingYards"),
                                          ("Receiving", "receiving", "sReceptions", "sReceivingYards")):
        table = _wmt_child_table(tabs, "Individual", child)
        keys = [h["key"] for h in table["head"]]
        for row in table["body"]:
            c = _cells(row)
            totals.append({"category": category, "name": c["name"]["value"], "display_name": c["name"]["value"],
                           "roster_id": str(c["name"].get("meta", {}).get("personId")),
                           "uniform": c.get("jersey", {}).get("value"), "gp": wmt_int(c.get("sGames")),
                           "count": wmt_int(c.get(count)), "yards": wmt_int(c.get(yards))})
        footer = [row for row in table.get("footer") or [] if row and row[0].get("value") == "Totals"]
        if len(footer) == 1 and count in keys and footer[0][0].get("colspan") == 2:
            # Footer cells are positional: 'Totals' spans the jersey and name columns.
            value = [cell["value"] for cell in footer[0]][keys.index(count) - 1]
            team[category] = value if isinstance(value, int) else None
    return {"team": data["team"]["name"], "team_code": str(data["team"]["id"]), "record": None, "pdf": None,
            "academic_year": data["team"]["academicYear"], "games": games, "players": players,
            "totals": totals, "team_totals": team, "platform": "wmt"}


def parse_wmt_box(text, team_name):
    """WMT full game JSON -> our team's Player Participation list plus offensive stats by name."""
    data = wmt_json(text)
    tabs = data["tabs"]
    part = _wmt_table(tabs, "Participation", f"{team_name} - Player Participation")
    stats = defaultdict(dict)
    for title, category, count, yards in (("Passing", "passing", "sPassAttempts", "sPassYards"),
                                          ("Rushing", "rushing", "sRushes", "sRushingYards"),
                                          ("Receiving", "receiving", "sReceptions", "sReceivingYards")):
        table = _wmt_table(tabs, "Individual", f"{team_name} - {title}")
        for row in table["body"]:
            c = _cells(row)
            if category in stats[c["name"]["value"]]:
                raise ValueError(f"Duplicate {category} line for {c['name']['value']}")
            stats[c["name"]["value"]][category] = [wmt_int(c.get(count)), wmt_int(c.get(yards))]
    players = []
    for row in part["body"]:
        c = _cells(row)
        players.append({"name": c["name"]["value"], "display_name": c["name"]["value"], "uniform": c["jersey"]["value"],
                        "roster_id": None, "game_played": "1", "game_started": str(wmt_int(c.get("gamesStarted"))),
                        "stats": dict(stats.get(c["name"]["value"], {}))})
    unknown = set(stats) - {p["name"] for p in players}
    if unknown:
        raise ValueError(f"Stat lines for players absent from participation: {sorted(unknown)[:3]}")
    details = {d["label"]: d["value"] for d in data["header"].get("details") or []}
    return {"date": details.get("Date"), "team": team_name, "team_code": None, "opponent": None, "players": players}
