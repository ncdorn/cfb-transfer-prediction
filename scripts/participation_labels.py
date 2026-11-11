"""R1: collect official participation reports and build regular-season GP labels.

`collect` fetches official season pages, then box scores for excluded (postseason) games and the frozen
validation sample. `build` is offline: it classifies games against cached CFBD schedules, matches
identities, derives labels by evidence tier, validates the sample and writes the versioned table.
"""

import argparse
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import official_participation as op
import statcrew_participation as sc

SOURCES = Path("config/participation_sources.json")
ACCEPTANCE = Path("config/participation_acceptance.json")
INVENTORY = Path("data/processed/regular_season_participation/inventory-v1")
CFBD = Path("data/raw/cfbd")
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.I)
CATEGORY = {"QB": "passing", "RB": "rushing", "WR": "receiving", "TE": "receiving"}
# Largest |team total - listed player sum| per category; team rushes (kneels, aborted snaps) are legitimate.
REPORT_GAP = {"passing": 2, "receiving": 0, "rushing": 50}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    with open(path, "w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def season_url(domain, season, wmt=False):
    return f"https://{domain}/sports/football/stats/{'season/' if wmt else ''}{season}"


def wmt_season_urls(school, season, cfg):
    """Candidate WMT season pages in order; the first is the labels-v2 URL."""
    domain = cfg["domains"][school]
    slugs = [cfg.get("wmt_sport_slugs", {}).get(school, "football")]
    return [f"https://{domain}/sports/{slug}/{template.format(season=season, next2=f'{(season + 1) % 100:02d}')}"
            for slug in slugs for template in cfg.get("wmt_season_paths", ["stats/season/{season}"])]


def schedule_url(domain, season):
    return f"https://{domain}/sports/football/schedule/{season}"


def wmt_data_url(team_id):
    return f"https://wmt.games/proxy-api/teams/{team_id}/season"


def wmt_academic_year(text):
    try:
        return op.wmt_json(text)["team"]["academicYear"]
    except (ValueError, KeyError, TypeError):
        return None


def season_report(school, season, cfg, raw_dir, get=None):
    """(source metadata list, raw text, parser kind) for a school/season, from cache or via `get`.

    WMT candidates are tried in order; one is used only when its page embeds a unique season team ID whose
    data reports academic year season + 1. Otherwise the first candidate's response is returned (unavailable).
    """
    domain, wmt = cfg["domains"][school], school in cfg.get("wmt_schools", [])
    load = get or (lambda url: load_page(url, cfg, raw_dir))
    if not wmt:
        meta, html = load(season_url(domain, season))
        return [meta], html, "sidearm"
    first = None
    for url in wmt_season_urls(school, season, cfg):
        meta, html = load(url)
        first = first or [meta]
        team_id = op.wmt_season_id(html) if html else None
        if team_id is None:
            continue
        data_meta, text = load(wmt_data_url(team_id))
        if text is not None and wmt_academic_year(text) == season + 1:
            return [meta, data_meta], text, "wmt"
    return first, None, "wmt"


def load_page(url, cfg, raw_dir, fetch=False):
    """Return (meta, parsed season or box) from cache; fetch only when asked."""
    meta, html = op.fetch(url, cfg["user_agent"], cfg["min_seconds_between_requests_per_domain"], raw_dir) \
        if fetch or op.raw_paths(url, raw_dir)[1].exists() else (None, None)
    return meta, html


def parse_any_season(html, kind="sidearm"):
    """Parsed season report, None if the page has no report, or {'error': ...} if it is malformed."""
    try:
        if kind == "wmt":
            return op.parse_wmt_season(html)
        return op.parse_season(html) or op.parse_classic_season(html)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def parse_any_box(html, team=None):
    try:
        if html.lstrip().startswith("{"):
            return op.parse_wmt_box(html, team)
        return op.parse_box(html) or op.parse_classic_box(html)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- names and games

def name_key(name, strip_suffix=False):
    """'Last, First' or 'First Last' -> casefolded alnum 'firstlast'."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    if "," in name:
        last, first = name.split(",", 1)
        name = f"{first} {last}"
    if strip_suffix:
        name = SUFFIX.sub(" ", name)
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def surname_initial(official_name, other_name):
    """'Last, F.' / 'Last, Nick' vs another name: same suffix-stripped surname; an initial-only first name
    must match the first letter, a longer one the first two letters."""
    if "," not in official_name:
        return False
    last, first = (name_key(part, True) for part in official_name.split(",", 1))
    full = name_key(other_name, True)
    given = full[:-len(last)] if last and full.endswith(last) else ""
    if not (last and first and given):
        return False
    return given[0] == first[0] if len(first) <= 2 else given[:2] == first[:2]


def compatible(a, b):
    """Two raw 'LAST,FIRST' names that could denote one athlete: same surname and first initial."""
    if "," not in a or "," not in b:
        return False
    (la, fa), (lb, fb) = ([name_key(x, True) for x in n.split(",", 1)] for n in (a, b))
    return bool(la and fa and fb) and la == lb and fa[0] == fb[0]


def uniform(row):
    return str(row.get("uniform") or "").strip()


def same_person(row, player):
    """Link an official stat/box row to a season participation row by raw stat-file name, or by a
    compatible surname/initial with the same uniform. Sidearm roster IDs are never used: they are bio
    links that can point to a different athlete."""
    return name_key(row["name"]) == name_key(player["name"]) or (
        bool(uniform(row)) and uniform(row) == uniform(player) and compatible(row["name"], player["name"]))


def cfbd_jerseys(season):
    records = json.loads((CFBD / f"roster_{season}.json").read_text())["records"]
    return {(str(r["id"]), r["team"]): r["jersey"] for r in records}


def cfbd_games(season):
    games = {}
    for kind in ("regular", "postseason"):
        path = CFBD / f"games_{season}_seasonType_{kind}_classification_fbs.json"
        for game in json.loads(path.read_text())["records"]:
            games[game["id"]] = {**game, "kind": kind}
    return games


def game_date(text, season):
    """Official MM/DD/YYYY, or MM/DD with the year implied by the football season (January -> season + 1)."""
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", text):
        return datetime.strptime(text, "%m/%d/%Y").date()
    if re.fullmatch(r"\d{1,2}/\d{1,2}", text):
        month, day = map(int, text.split("/"))
        return date(season + (month < 7), month, day)
    raise ValueError(f"Unparseable official game date: {text!r}")


def team_key(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().casefold()
    name = re.sub(r"\bst\.?(?=\s|$)", "state", name.replace("&", "and"))
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^(no\.\s*\d+|#\d+)\s*", "", name))


def team_aliases(season):
    aliases = defaultdict(set)
    for team in json.loads((CFBD / f"teams_fbs_{season}.json").read_text())["records"]:
        for name in [team["school"], team["abbreviation"], *(team.get("alternateNames") or [])]:
            if name:
                aliases[team["school"]].add(team_key(name))
    return aliases


def same_opponent(official_name, cfbd_name, aliases):
    official, keys = team_key(official_name), aliases.get(cfbd_name, set()) | {team_key(cfbd_name)}
    return official in keys or any(min(len(official), len(k)) >= 4 and (k.startswith(official) or
                                                                       official.startswith(k)) for k in keys)


def classify(school, season, official, schedule, aliases=None):
    """Match each official game to exactly one CFBD game for the school.

    Primary key: date (official local date is 0-1 days before the UTC start). If none matches, a unique
    game within 7 days against the same opponent is accepted and its date discrepancy recorded.
    """
    aliases = team_aliases(season) if aliases is None else aliases
    mine = [g for g in schedule.values() if school in (g["homeTeam"], g["awayTeam"])]
    rows, used, problems = [], set(), []
    for index, game in enumerate(official["games"]):
        if not game["result"] and not game["score"]:
            rows.append({"index": index, **game, "cfbd_id": None, "kind": "not_played", "match": None})
            continue
        local = game_date(game["date"], season)
        lag = {g["id"]: (date.fromisoformat(g["startDate"][:10]) - local).days for g in mine}
        hits, how = [g for g in mine if 0 <= lag[g["id"]] <= 1], "date"
        if not hits:
            opponent = lambda g: g["awayTeam"] if g["homeTeam"] == school else g["homeTeam"]
            hits = [g for g in mine if abs(lag[g["id"]]) <= 7 and same_opponent(game["opponent"], opponent(g), aliases)]
            how = "opponent_within_7_days_date_discrepancy"
        if len(hits) != 1:
            problems.append(f"official game {game['date']} {game['opponent']} matched {len(hits)} CFBD games")
            rows.append({"index": index, **game, "cfbd_id": None, "kind": "unmatched", "match": None})
            continue
        hit = hits[0]
        if hit["id"] in used:
            problems.append(f"CFBD game {hit['id']} matched twice")
        used.add(hit["id"])
        rows.append({"index": index, **game, "cfbd_id": hit["id"], "kind": hit["kind"],
                     "match": {"method": how, "cfbd_start": hit["startDate"]}})
    for g in mine:
        if g["id"] not in used and g["completed"] and g["kind"] == "regular":
            problems.append(f"completed CFBD regular game {g['id']} {g['startDate'][:10]} absent from official list")
    return rows, problems


# ---------------------------------------------------------------- collection

class Robots:
    def __init__(self, cfg, raw_dir):
        self.cfg, self.raw_dir, self.cache = cfg, raw_dir, {}

    def allowed(self, url):
        domain = url.split("/")[2]
        if domain not in self.cache:
            meta, text = op.fetch(f"https://{domain}/robots.txt", self.cfg["user_agent"],
                                  self.cfg["min_seconds_between_requests_per_domain"], self.raw_dir)
            parser = RobotFileParser()
            parser.parse((text or "").splitlines() if meta.get("http_status") == 200 else [])
            self.cache[domain] = parser
        return self.cache[domain].can_fetch(self.cfg["user_agent"], url)


def collect(args):
    cfg = json.loads(SOURCES.read_text())
    robots = Robots(cfg, args.raw_dir)
    groups = defaultdict(list)
    for row in read_jsonl(args.inventory_dir / "school_seasons.jsonl"):
        if row["school"] in cfg["domains"] and (not args.schools or row["school"] in args.schools) \
                and (not args.seasons or row["season"] in args.seasons):
            groups[cfg["domains"][row["school"]]].append(row)
    sample = set()
    if args.stage == "game_level":
        for name in ("validation_sample.jsonl", "game_level_requests.jsonl"):
            if (args.output_dir / name).exists():
                sample |= {(r["school"], r["season"]) for r in read_jsonl(args.output_dir / name)}
    log = Counter()

    def get(url):
        if not robots.allowed(url):
            log["robots_disallowed"] += 1
            return None, None
        cached = op.raw_paths(url, args.raw_dir)[1]
        retry = args.retry_errors and cached.exists() and json.loads(cached.read_text()).get("http_status") != 200
        meta, html = op.fetch(url, cfg["user_agent"], cfg["min_seconds_between_requests_per_domain"], args.raw_dir,
                              reuse=not retry)
        log[f"http_{meta.get('http_status')}"] += 1
        return meta, html

    def domain_job(domain):
        for row in sorted(groups[domain], key=lambda r: r["season"]):
            if args.stage == "statcrew":
                statcrew_job(domain, row)
                continue
            _, html, kind = season_report(row["school"], row["season"], cfg, args.raw_dir, get)
            if args.stage == "seasons" or not html:
                continue
            official = parse_any_season(html, kind)
            if not official or "error" in official:
                log["season_unparsed"] += 1
                continue
            games, _ = classify(row["school"], row["season"], official, cfbd_games(row["season"]))
            wanted = (lambda g: g["kind"] == "postseason") if args.stage == "postseason" else \
                (lambda g: (row["school"], row["season"]) in sample and g["kind"] in ("regular", "postseason"))
            for game in games:
                if wanted(game) and game["boxscore_url"]:
                    get(urljoin(f"https://{domain}/", game["boxscore_url"]))

    def statcrew_job(domain, row):
        """Seasons without an official season report: schedule page, then each game's StatCrew report links."""
        if row["school"] in cfg.get("wmt_schools", []):
            return
        _, html, kind = season_report(row["school"], row["season"], cfg, args.raw_dir)
        if html and not args.include_reported and parse_any_season(html, kind) is not None:
            return
        _, page = get(schedule_url(domain, row["season"]))
        games = sc.schedule_games(op.nuxt_state(page), row["season"]) if page else None
        if not games:
            log["statcrew_schedule_unparsed"] += 1
            return
        for game in games:
            for link in game["links"]:
                get(urljoin(f"https://{domain}/", link))

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(domain_job, sorted(groups)))
    print(json.dumps(dict(sorted(log.items()))))


# ---------------------------------------------------------------- labels

def category_complete(official, category):
    """An official category table is complete when its player rows sum to its reported team total."""
    rows = [t["count"] for t in official["totals"] if t["category"] == category]
    total = official["team_totals"].get(category)
    return total is not None and None not in rows and sum(rows) == total


def official_regular_totals(player_totals, boxes, category, official):
    """Season count/yards minus postseason box stats for one category, or None if not derivable.

    Absence from a category table is zero only when that table is complete (sums to the team total).
    """
    season = [t for t in player_totals if t["category"] == category]
    if len(season) > 1:
        return None
    if not season:
        return ([0, 0], False) if category_complete(official, category) else None
    count, yards = season[0]["count"], season[0]["yards"]
    if count is None or yards is None:
        return None
    for box_player in boxes:
        if box_player is None:
            continue
        stats = box_player["stats"]
        if stats is None:
            return None
        line = stats.get(category)
        if line:
            if None in line:
                return None
            count, yards = count - line[0], yards - line[1]
    return [count, yards], True


def relative_disagreement(check, floors):
    """Largest relative count/yards gap between official and CFBD regular-season production."""
    (oc, oy), (cc, cy) = check["official"], check["cfbd"]
    return max(abs(oc - cc) / max(abs(cc), floors["count"]), abs(oy - cy) / max(abs(cy), floors["yards"]))


def match_box_player(rows, box):
    """Find one athlete (one or more season-table rows) in a complete box participation list.
    Exact raw names first, then compatible names with a matching uniform. [] means absent."""
    rows = rows if isinstance(rows, list) else [rows]
    keys = {name_key(r["name"]) for r in rows}
    hits = [p for p in box["players"] if name_key(p["name"]) in keys]
    if not hits:
        hits = [p for p in box["players"] if any(same_person(p, r) for r in rows)]
    if len(hits) > 1:
        hits = [p for p in hits if uniform(p) in {uniform(r) for r in rows}]
    return "ambiguous" if len(hits) > 1 else hits


def school_season(row, cfg, raw_dir, schedule):
    """Derive per-player evidence for one school/season. Returns (summary, players_by_key, problems)."""
    domain = cfg["domains"].get(row["school"])
    summary = {"school": row["school"], "season": row["season"], "domain": domain, "season_url": None,
               "season_source": None, "status": None, "games": [], "problems": []}
    if not domain:
        summary["status"] = "no_registered_official_source"
        return summary, None, None
    metas, html, kind = season_report(row["school"], row["season"], cfg, raw_dir)
    summary["season_url"] = metas[0]["url"] if metas[0] else season_url(domain, row["season"], kind == "wmt")
    if metas[0] is None or (kind == "wmt" and html is None and len(metas) == 2 and metas[1] is None):
        summary["status"] = "season_report_not_collected"
        return summary, None, None
    summary["season_source"] = [{k: m.get(k) for k in ("url", "effective_url", "retrieved_at", "http_status",
                                                        "sha256", "error")} for m in metas if m]
    official = parse_any_season(html, kind) if html else None
    summary["platform"] = official.get("platform", kind) if official and "error" not in official else kind
    if official is None and kind == "sidearm" and html:
        found = statcrew_school_season(row, cfg, raw_dir, schedule, summary)
        if found:
            return found
    if not official or "error" in official:
        summary["status"] = "season_report_unparsed" if official else "season_report_unavailable"
        summary["problems"] = [official["error"]] if official else []
        return summary, None, None
    games, problems = classify(row["school"], row["season"], official, schedule)
    # A report whose listed players miss part of the team's production dropped athletes (lossy import).
    for category, allowed in REPORT_GAP.items():
        total = official["team_totals"].get(category)
        listed = sum(t["count"] or 0 for t in official["totals"] if t["category"] == category)
        if total is not None and abs(total - listed) > allowed:
            problems.append(f"official {category} rows sum to {listed}, team total {total}: report incomplete")
    if "academic_year" in official and official["academic_year"] != row["season"] + 1:
        problems.append(f"WMT season academic year {official['academic_year']} is not {row['season'] + 1}")
    played = [g for g in games if g["kind"] != "not_played"]
    regular = [g for g in played if g["kind"] == "regular"]
    excluded = [g for g in played if g["kind"] == "postseason"]
    boxes, box_sources = {}, {}
    for game in played:
        if game["boxscore_url"]:
            box_url = urljoin(f"https://{domain}/", game["boxscore_url"])
            box_meta, box_html = load_page(box_url, cfg, raw_dir)  # cache only; None if never collected
            parsed = parse_any_box(box_html, official["team"]) if box_html else None
            if parsed and "error" in parsed:
                problems.append(f"box score {game['date']} unparsed: {parsed['error']}")
            elif parsed:
                boxes[game["index"]] = parsed
                box_sources[game["index"]] = {k: box_meta.get(k) for k in ("url", "retrieved_at", "sha256")}
    for game in excluded:
        if game["index"] not in boxes:
            problems.append(f"excluded game {game['date']} lacks a parsed participation list")
    # Linkage check: a player credited with every played game must be found in every complete list.
    iron = [p for p in official["players"] if p["gp"] == len(played)]
    unlinked = {}
    for index, box in boxes.items():
        missing = [p["name"] for p in iron if not match_box_player([p], box)]
        if missing:
            unlinked[index] = missing
            if games[index]["kind"] == "postseason":
                problems.append(f"box {games[index]['date']}: {len(missing)} every-game players not linked")
    for index in unlinked:
        boxes.pop(index)
    # Horizon test: the season GP column must cover the official game list, so someone played every game.
    season_tier_ok = not played or max((p["gp"] or 0 for p in official["players"]), default=0) == len(played)
    over = [p for p in official["players"] if p["gp"] is None or not 0 <= p["gp"] <= len(played)]
    if over:
        problems.append(f"{len(over)} official GP values are missing or exceed {len(played)} played games")
    summary.update(official_team=official["team"], record=official["record"], pdf=official["pdf"],
                   games=[{k: g[k] for k in ("date", "opponent", "result", "score", "boxscore_url", "cfbd_id", "kind")}
                          | {"box_source": box_sources.get(g["index"])} for g in games],
                   accepted_game_ids=[g["cfbd_id"] for g in regular],
                   excluded_postseason_game_ids=[g["cfbd_id"] for g in excluded],
                   official_players=len(official["players"]), problems=problems,
                   season_table_horizon_verified=season_tier_ok,
                   status="scope_unresolved" if problems else "horizon_accepted")
    return summary, {"official": official, "games": games, "regular": regular, "excluded": excluded,
                     "boxes": boxes}, problems


# ---------------------------------------------------------------- StatCrew game reports (labels-v3)

def name_parts(name):
    """Possible (given, surname) splits of 'Last, First' or 'First [Middle] Last', suffixes stripped."""
    name = name.strip().strip(",")
    if "," in name:
        last, first = name.split(",", 1)
        return [(name_key(first, True), name_key(last, True))]
    words = name.split()
    return [(name_key(" ".join(words[:k]), True), name_key(" ".join(words[k:]), True)) for k in range(1, len(words))] \
        or [("", name_key(name, True))]


def given_compatible(official, cfbd):
    """Official given name (possibly an initial, truncated, or dropped from a long surname) vs a CFBD first name."""
    if not official:
        return True  # surname-only entry ('1Q-Bortenschlager'); identity still needs uniform corroboration
    if not cfbd:
        return False
    if len(official) <= 2:
        return cfbd.startswith(official) or cfbd[0] == official[0]
    return cfbd.startswith(official) or official.startswith(cfbd)


def statcrew_compatible(name, first, last):
    return any(l == name_key(last, True) and given_compatible(g, name_key(first, True)) for g, l in name_parts(name))


def statcrew_same_row(a, b):
    """Two raw names in one StatCrew report denoting the same athlete (stat table vs participation list)."""
    return name_key(a) == name_key(b) or any(la == lb and (given_compatible(ga, gb) or given_compatible(gb, ga))
                                             for ga, la in name_parts(a) for gb, lb in name_parts(b))


def statcrew_side(parsed, school, aliases):
    """Our team's key in a parsed report: exact alias first, then unique prefix-compatible name."""
    keys = aliases.get(school, set()) | {team_key(school)}
    exact = [t for t in parsed["teams"] if team_key(t) in keys]
    found = exact or [t for t in parsed["teams"] if same_opponent(t, school, aliases)]
    return found[0] if len(found) == 1 else None


def statcrew_school_season(row, cfg, raw_dir, schedule, summary):
    """School/season without a season report: classify the official schedule and require a complete StatCrew
    report (starters + participation + individual stats) for every regular-season game. None if no
    schedule page or no StatCrew report was collected."""
    domain, season, school = cfg["domains"][row["school"]], row["season"], row["school"]
    meta, page = load_page(schedule_url(domain, season), cfg, raw_dir)
    listed = sc.schedule_games(op.nuxt_state(page), season) if page else None
    if not listed:
        return None
    aliases, reports, errors, problems = team_aliases(season), {}, {}, []
    for index, game in enumerate(listed):
        for link in game["links"]:
            url = urljoin(f"https://{domain}/", link)
            box_meta, html = load_page(url, cfg, raw_dir)
            if not html:
                continue
            try:
                parsed = sc.parse_game(html)
            except ValueError as exc:
                errors[index] = f"StatCrew report {game['date']} unparsed: {exc}"
                continue
            if parsed:
                reports[index] = (parsed, {k: box_meta.get(k) for k in ("url", "retrieved_at", "sha256")})
                break
    if not reports:
        if not errors:
            return None
        summary.update(platform="statcrew", problems=sorted(errors.values()), status="season_report_unparsed")
        return summary, None, None
    official = {"games": [{"date": "/".join([g["date"][5:7], g["date"][8:10], g["date"][:4]]), "opponent": g["opponent"] or "",
                           "is_at_home": None, "result": g["result"], "score": g["score"],
                           "boxscore_url": reports[i][1]["url"] if i in reports else None}
                          for i, g in enumerate(listed)]}
    games, scope = classify(school, season, official, schedule, aliases)
    problems += scope
    boxes = {}
    for game in games:
        if game["kind"] != "regular":
            continue
        if game["index"] not in reports:
            problems.append(errors.get(game["index"], f"regular game {game['date']} lacks a parsed StatCrew report"))
            continue
        parsed = reports[game["index"]][0]
        side = statcrew_side(parsed, school, aliases)
        if side is None:
            problems.append(f"StatCrew report {game['date']}: no unique side for {school}")
            continue
        other = [t for t in parsed["teams"] if t != side][0]
        if parsed["date"] != listed[game["index"]]["date"] or not same_opponent(other, game["opponent"], aliases):
            problems.append(f"StatCrew report {game['date']}: date {parsed['date']} or opponent {other!r} mismatch")
            continue
        team = parsed["teams"][side]
        if team["starters"] < 20:
            problems.append(f"StatCrew report {game['date']}: {team['starters']} starters listed (< 20)")
            continue
        # Integrity: every athlete with a stat line must be on the participation list (lossy lists fail).
        missing = [n for cat in team["stats"].values() for n in cat if name_key(n) not in ("team", "tm")
                   and not any(statcrew_same_row(n, p["name"]) for p in team["players"])]
        if missing:
            problems.append(f"StatCrew report {game['date']}: stat lines absent from participation {missing[:3]}")
            continue
        boxes[game["index"]] = team
    regular = [g for g in games if g["kind"] == "regular"]
    excluded = [g for g in games if g["kind"] == "postseason"]
    summary.update(platform="statcrew", official_team=school, record=None, pdf=None,
                   games=[{k: g[k] for k in ("date", "opponent", "result", "score", "boxscore_url", "cfbd_id", "kind")}
                          | {"box_source": reports[g["index"]][1] if g["index"] in reports else None} for g in games],
                   schedule_source={k: meta.get(k) for k in ("url", "retrieved_at", "sha256")},
                   accepted_game_ids=[g["cfbd_id"] for g in regular],
                   excluded_postseason_game_ids=[g["cfbd_id"] for g in excluded],
                   official_players=None, problems=problems, season_table_horizon_verified=False,
                   status="scope_unresolved" if problems else "horizon_accepted")
    return summary, {"statcrew": True, "games": games, "regular": regular, "excluded": excluded,
                     "boxes": boxes}, problems


def statcrew_label(out, record, ctx, roster, acceptance):
    """Game-level GP from StatCrew lists for one CFBD player (updates out). Identity: an entry is the
    athlete when its name is compatible and it is an exact full-name match or carries the athlete's
    jersey (CFBD roster, or the uniform on the athlete's exact-name entries), and no other roster player
    satisfies the same rule. GP=0 is never accepted (no season roster table)."""
    me = roster.get(record["player_id"])
    if me is None or not me["lastName"]:
        out["label_status"] = "statcrew_identity_unavailable"
        return
    others = [r for pid, r in roster.items() if pid != record["player_id"] and r["lastName"]]
    keys = lambda names: {name_key(n) for n in names} | {name_key(n, True) for n in names}
    full = {id(r): keys([f"{r['firstName'] or ''} {r['lastName']}"]) for r in others}
    full[id(me)] = keys(record["original_names"])
    exact = lambda p, r=me: name_key(p["name"]) in full[id(r)] or name_key(p["name"], True) in full[id(r)]
    # Letter-suffixed codes ('7A', '1Q') distinguish shared or unassigned numbers; only plain numbers can be
    # compared with the CFBD jersey.
    plain = lambda p: p["uniform"] if p["uniform"].isdigit() else None
    compatible = lambda n, r: statcrew_compatible(n, r["firstName"] or "", r["lastName"])
    only_mine = lambda n: compatible(n, me) and not any(compatible(n, r) for r in others)
    lists = [ctx["boxes"][g["index"]] for g in ctx["regular"]]
    own = {p["uniform"] for t in lists for p in t["players"] if exact(p)}

    def claims(p, r, extra=frozenset()):
        if not compatible(p["name"], r):
            return False
        return exact(p, r) or (r["jersey"] is not None and plain(p) == str(r["jersey"])) or p["uniform"] in extra

    hits, unassigned, ambiguous = [], [], False
    for team in lists:
        mine = [p for p in team["players"] if claims(p, me, own)]
        mine = [p for p in mine if not any(claims(p, r) for r in others)]
        # Unclaimed entries that may be this athlete: a name compatible only with them, or their surname with
        # their jersey or own uniform (nickname vs legal given name). Either makes the record unknown.
        surname = name_key(me["lastName"], True)
        numbers = own | ({str(me["jersey"])} if me["jersey"] is not None else set())
        loose = [p for p in team["players"] if p not in mine and (only_mine(p["name"]) or (
            p["uniform"] in numbers and any(l == surname for _, l in name_parts(p["name"]))))]
        ambiguous |= len(mine) > 1
        hits.append(mine[0] if len(mine) == 1 else None)
        unassigned += loose
    gp = sum(h is not None for h in hits)
    out["identity"] = {"method": "statcrew_game_lists", "official_names": sorted({h["name"] for h in hits if h}),
                       "official_uniforms": sorted({h["uniform"] for h in hits if h}), "cfbd_jersey": me["jersey"],
                       "exact_name": all(exact(h) for h in hits if h)}  # gates the relaxed numerator rule
    out["evidence"] = {"game_level_gp": gp, "game_level_appearances": [g["cfbd_id"] for g, h in zip(ctx["regular"], hits) if h],
                       "unassigned_compatible_entries": [[p["name"], p["uniform"]] for p in unassigned]}
    if ambiguous:
        out["label_status"] = "identity_ambiguous"
        return
    if unassigned:
        out["label_status"] = "statcrew_possible_unlinked_appearance"
        return
    if gp == 0:
        out["label_status"] = "statcrew_no_appearance"  # absence from game lists is unknown, never zero
        return
    checks = []
    for use in record["uses"]:
        if not all(use["observed_mask"]):
            continue
        category, total, ok = CATEGORY[use["position"]], [0, 0], True
        for team, hit in zip(lists, hits):
            rows = [v for n, v in team["stats"][category].items()
                    if (statcrew_same_row(n, hit["name"]) if hit else only_mine(n))]
            if len(rows) > 1 or (rows and not hit):
                ok = False  # ambiguous stat line, or production in a game where the athlete was not found
            elif rows:
                total = [total[0] + rows[0][0], total[1] + rows[0][1]]
        tol = acceptance["identity"]["numerator_tolerance"]
        agrees = ok and abs(total[0] - use["values"][0]) <= tol["count"] and abs(total[1] - use["values"][1]) <= tol["yards"]
        checks.append({"position": use["position"], "cfbd": use["values"], "official": total if ok else None,
                       "agrees": agrees if ok else None})
    out["numerator_check"] = checks
    if any(c["official"] is None for c in checks):
        out["label_status"] = "identity_or_numerator_contradicted"
        return
    relax = acceptance["identity"]["numerator_disagreement_acceptance"]
    disagreeing = [c for c in checks if c["agrees"] is False]
    if disagreeing:
        worst = max(relative_disagreement(c, relax["floors"]) for c in disagreeing)
        out["numerator_disagreement"] = {"max_relative": round(worst, 4),
                                         "accepted": worst <= relax["max_relative"] and out["identity"]["exact_name"]}
        if not out["numerator_disagreement"]["accepted"]:
            out["label_status"] = "identity_or_numerator_contradicted"
            out["rejected_claims"].append({"tier": "statcrew_game_level", "gp": gp,
                                           "reason": "StatCrew regular-season production disagrees with CFBD"})
            return
    out.update(games_played=gp, games_observed=True, verification_tier="statcrew_game_level", label_status="accepted")


def player_evidence(rows, ctx, full_boxes):
    """Regular-season GP for one official player (one or more season-table rows).

    Season tier: official GP minus verified postseason appearances, only for a single unambiguous row.
    Game level (when every regular-season box is available): count of complete participation lists
    containing the player.
    """
    player = rows[0]
    evidence = {"official_name": player["name"], "official_display_name": player["display_name"],
                "official_uniform": player["uniform"], "official_rows": [[r["name"], r["uniform"], r["gp"]] for r in rows],
                "official_full_season_gp": player["gp"] if len(rows) == 1 else None,
                "postseason_appearances": [], "season_minus_postseason_gp": None, "game_level_gp": None,
                "game_level_appearances": None, "problems": []}
    if full_boxes:
        lists = [ctx["boxes"].get(g["index"]) for g in ctx["regular"]]
        if all(lists):
            hits = [match_box_player(rows, box) for box in lists]
            if "ambiguous" not in hits:
                flags = [bool(h) and h[0]["game_played"] == "1" for h in hits]
                evidence["game_level_gp"] = sum(flags)
                evidence["game_level_appearances"] = [g["cfbd_id"] for g, f in zip(ctx["regular"], flags) if f]
        else:
            evidence["game_level_unavailable"] = "a regular-season participation list was not collected"
    gp = player["gp"]
    if len(rows) > 1:
        evidence["problems"].append("official_possible_split_rows")
        return evidence
    if gp is None:
        evidence["problems"].append("official GP missing")
        return evidence
    appearances = 0
    for game in ctx["excluded"]:
        box = ctx["boxes"].get(game["index"])
        hit = match_box_player([player], box) if box else "missing_box"
        if hit in ("ambiguous", "missing_box"):
            evidence["problems"].append(f"postseason {game['date']}: {hit}")
            continue
        played = bool(hit) and hit[0]["game_played"] == "1"
        evidence["postseason_appearances"].append({"cfbd_id": game["cfbd_id"], "played": played})
        appearances += played
    if not evidence["problems"]:
        regular = gp - appearances
        if 0 <= regular <= len(ctx["regular"]):
            evidence["season_minus_postseason_gp"] = regular
        else:
            evidence["problems"].append(f"derived regular GP {regular} outside 0..{len(ctx['regular'])}")
    return evidence


def reports_production(uses, checks):
    """Nonzero CFBD or official regular-season production for this player/school/season."""
    return (any(m and v for u in uses for v, m in zip(u["values"], u["observed_mask"]))
            or any(c["official"] and any(c["official"]) for c in checks or []))


def decide_gp(out, evidence, summary, excluded, acceptance, produced):
    """Choose the accepted GP tier or the unknown status for one matched player (updates out)."""
    tier_gp = evidence["season_minus_postseason_gp"]
    # An unaccepted season table on a verified horizon still cross-checks game-level counts (labels-v2).
    check_gp = tier_gp if summary["season_table_horizon_verified"] else None
    if summary["platform"] in acceptance["game_level_only_platforms"] or not summary["season_table_horizon_verified"]:
        if tier_gp is not None:
            out["rejected_claims"].append({"tier": "season_table", "gp": tier_gp,
                                           "reason": "platform season tables failed validation; game level required"})
        tier_gp = None
    tier = "season_no_postseason" if not excluded else "season_minus_verified_postseason"
    game_gp = evidence["game_level_gp"]
    if game_gp is not None and tier_gp is not None and game_gp != tier_gp:
        out["label_status"] = "validation_disagreement"
        out["rejected_claims"] += [{"tier": tier, "gp": tier_gp}, {"tier": "game_level", "gp": game_gp}]
    elif game_gp is not None and check_gp is not None and game_gp != check_gp:
        out["label_status"] = "validation_disagreement"
        out["rejected_claims"].append({"tier": "game_level", "gp": game_gp,
                                       "reason": f"unaccepted season table on a verified horizon reports {check_gp}"})
    elif game_gp == 0 and produced:
        out["label_status"] = "zero_gp_contradicts_production"
        out["rejected_claims"].append({"tier": "game_level", "gp": 0,
                                       "reason": "nonzero regular-season production"})
    elif game_gp is not None:
        out.update(games_played=game_gp, games_observed=True, verification_tier="game_level",
                   label_status="accepted")
    elif tier_gp == 0:
        out["label_status"] = "zero_gp_requires_game_level"
        out["rejected_claims"].append({"tier": tier, "gp": 0, "reason": "zero GP accepted only at game level"})
    elif tier_gp is not None:
        out.update(games_played=tier_gp, games_observed=True, verification_tier=tier, label_status="accepted")
    elif summary["platform"] in acceptance["game_level_only_platforms"]:
        out["label_status"] = "platform_requires_game_level"
    elif not summary["season_table_horizon_verified"]:
        out["label_status"] = "season_horizon_unverified_requires_game_level"
    elif "official_possible_split_rows" in evidence["problems"]:
        out["label_status"] = "official_possible_split_rows_need_game_level"
    else:
        out["label_status"] = "evidence_incomplete"
    if out["games_played"] == 0 and out["verification_tier"] != "game_level":
        raise ValueError("Zero GP accepted without game-level evidence")


def build(args):
    acceptance, cfg = json.loads(ACCEPTANCE.read_text()), json.loads(SOURCES.read_text())
    inventory = read_jsonl(args.inventory_dir / "participation_inventory.jsonl")
    seasons_rows = read_jsonl(args.inventory_dir / "school_seasons.jsonl")
    sample_path = args.output_dir / "validation_sample.jsonl"
    sampled = {(r["school"], r["season"]) for r in read_jsonl(sample_path)} if sample_path.exists() else set()
    schedules = {s: cfbd_games(s) for s in sorted({r["season"] for r in seasons_rows})}
    summaries, contexts = {}, {}
    for row in seasons_rows:
        key = (row["school"], row["season"])
        summary, ctx, _ = school_season(row, cfg, args.raw_dir, schedules[row["season"]])
        summaries[key], contexts[key] = summary, ctx
    tol = acceptance["identity"]["numerator_tolerance"]
    jerseys = {season: cfbd_jerseys(season) for season in schedules}
    rosters = defaultdict(dict)
    for season in schedules:
        for r in json.loads((CFBD / f"roster_{season}.json").read_text())["records"]:
            rosters[(season, r["team"])][str(r["id"])] = r
    labels = []
    for record in inventory:
        key = (record["school"], record["season"])
        summary, ctx = summaries[key], contexts[key]
        out = {k: record[k] for k in ("player_id", "school", "season", "original_names")}
        out.update(uses=[{k: u[k] for k in ("example_id", "cohort", "outcome_year", "role", "position", "values",
                                             "observed_mask")} for u in record["uses"]],
                   official_source=summary["season_source"], accepted_game_ids=summary.get("accepted_game_ids"),
                   excluded_postseason_game_ids=summary.get("excluded_postseason_game_ids"),
                   games_played=None, games_observed=False, verification_tier="unknown", identity=None,
                   evidence=None, numerator_check=None, numerator_disagreement=None, rejected_claims=[],
                   label_status=None)
        if summary["status"] != "horizon_accepted":
            out["label_status"] = summary["status"]
            labels.append(out)
            continue
        if ctx.get("statcrew"):
            statcrew_label(out, record, ctx, rosters[(record["season"], record["school"])], acceptance)
            labels.append(out)
            continue
        names = {name_key(n) for n in record["original_names"]}
        official_players = ctx["official"]["players"]
        hits = [p for p in official_players if name_key(p["name"]) in names]
        how = "exact_normalized_name"
        if not hits:
            stripped = {name_key(n, True) for n in record["original_names"]}
            hits = [p for p in official_players if name_key(p["name"], True) in stripped]
            how = "suffix_stripped_name"
        if not hits:
            hits = [p for p in official_players if any(surname_initial(p["name"], n) for n in record["original_names"])]
            how = "surname_initial_requires_corroboration"
        if len(hits) != 1:
            out["label_status"] = "identity_ambiguous" if hits else "no_official_name_match"
            out["identity"] = {"method": how, "candidates": [[p["name"], p["uniform"]] for p in hits]}
            labels.append(out)
            continue
        player = hits[0]
        # Other raw rows with the same surname and initial may be this athlete under another stat-file name.
        rows = [player] + [p for p in official_players if p is not player and compatible(p["name"], player["name"])]
        out["identity"] = {"method": how, "official_name": player["name"], "official_display_name": player["display_name"],
                           "official_uniform": player["uniform"], "compatible_rows": [r["name"] for r in rows[1:]]}
        evidence = player_evidence(rows, ctx, True)
        out["evidence"] = evidence
        # Numerator corroboration: official regular-season production vs the CFBD values used as labels.
        checks = []
        for use in record["uses"]:
            if not all(use["observed_mask"]):
                continue
            totals = [t for t in ctx["official"]["totals"] if same_person(t, player)]
            box_players = []
            for game in ctx["excluded"]:
                hit = match_box_player([player], ctx["boxes"][game["index"]])
                box_players.append(hit[0] if hit not in ("ambiguous",) and hit else None)
            derived = official_regular_totals(totals, box_players, CATEGORY[use["position"]], ctx["official"])
            if derived is None:
                checks.append({"position": use["position"], "cfbd": use["values"], "official": None,
                               "agrees": None})
                continue
            official_values, _ = derived
            agrees = abs(official_values[0] - use["values"][0]) <= tol["count"] and \
                abs(official_values[1] - use["values"][1]) <= tol["yards"]
            checks.append({"position": use["position"], "cfbd": use["values"], "official": official_values,
                           "agrees": agrees})
        out["numerator_check"] = checks
        if how == "surname_initial_requires_corroboration":
            jersey = jerseys[record["season"]].get((record["player_id"], record["school"]))
            by_jersey = jersey is not None and str(jersey) == str(player["uniform"]).strip()
            by_numerator = any(c["agrees"] and c["official"] == [int(v) for v in c["cfbd"]] and c["cfbd"][0] > 0
                               for c in checks)
            out["identity"].update(cfbd_jersey=jersey, jersey_corroborates=by_jersey,
                                   numerator_corroborates=by_numerator)
            if not (by_jersey or by_numerator):
                out["label_status"] = "identity_uncorroborated"
                labels.append(out)
                continue
        # CFBD totals stay the numerator. A modest disagreement with official production is accepted for a
        # full-name match and flagged; larger gaps or initial-only matches may be a wrong game set or athlete.
        relax = acceptance["identity"]["numerator_disagreement_acceptance"]
        disagreeing = [c for c in checks if c["agrees"] is False]
        if disagreeing:
            worst = max(relative_disagreement(c, relax["floors"]) for c in disagreeing)
            out["numerator_disagreement"] = {"max_relative": round(worst, 4),
                                             "accepted": worst <= relax["max_relative"]
                                             and how in relax["identity_methods"]}
        if disagreeing and not out["numerator_disagreement"]["accepted"]:
            out["label_status"] = "identity_or_numerator_contradicted"
            if evidence["season_minus_postseason_gp"] is not None:
                out["rejected_claims"].append({"tier": "season_minus_verified_postseason",
                                               "gp": evidence["season_minus_postseason_gp"],
                                               "reason": "official regular-season production disagrees with CFBD"})
            labels.append(out)
            continue
        decide_gp(out, evidence, summary, bool(ctx["excluded"]), acceptance,
                  produced=reports_production(record["uses"], checks))
        labels.append(out)
    check = statcrew_validation(seasons_rows, summaries, labels, cfg, args.raw_dir, schedules, rosters, acceptance)
    rule = acceptance["statcrew"]
    check["gate_met"] = check["compared"] >= rule["minimum_compared"] and \
        check["exact_agreement_rate"] is not None and check["exact_agreement_rate"] >= rule["required_exact_agreement"]
    if not check["gate_met"]:
        for label in labels:
            if label["verification_tier"] == "statcrew_game_level":
                label["rejected_claims"].append({"tier": "statcrew_game_level", "gp": label["games_played"],
                                                 "reason": "StatCrew validation gate not met"})
                label.update(games_played=None, games_observed=False, verification_tier="unknown",
                             label_status="statcrew_unvalidated")
    return acceptance, summaries, labels, sampled, check


def statcrew_validation(seasons_rows, summaries, labels, cfg, raw_dir, schedules, rosters, acceptance):
    """StatCrew game-level GP vs accepted official-report labels where both sources exist (never a label)."""
    by_key = defaultdict(list)
    for label in labels:
        if label["label_status"] == "accepted" and label["verification_tier"] != "statcrew_game_level":
            by_key[(label["school"], label["season"])].append(label)
    pairs, seasons, scope_mismatch = [], [], []
    for row in seasons_rows:
        key = (row["school"], row["season"])
        if summaries[key]["status"] != "horizon_accepted" or summaries[key].get("platform") == "statcrew" \
                or not by_key[key] or row["school"] in cfg.get("wmt_schools", []):
            continue
        found = statcrew_school_season(row, cfg, raw_dir, schedules[row["season"]], {})
        if not found or found[0]["status"] != "horizon_accepted":
            continue
        if sorted(found[0]["accepted_game_ids"]) != sorted(summaries[key]["accepted_game_ids"]):
            scope_mismatch.append(key)
            continue
        seasons.append(key)
        for label in by_key[key]:
            out = {"games_played": None, "rejected_claims": [], "numerator_disagreement": None, "label_status": None}
            statcrew_label(out, label, found[1], rosters[(row["season"], row["school"])], acceptance)
            pairs.append((label, out))
    compared = [(l, o) for l, o in pairs if o["label_status"] == "accepted"]
    exact = [(l, o) for l, o in compared if l["games_played"] == o["games_played"]]
    return {"school_seasons": len(seasons), "scope_mismatch": [list(k) for k in scope_mismatch],
            "official_labels": len(pairs), "statcrew_status": dict(Counter(o["label_status"] for _, o in pairs)),
            "compared": len(compared), "exact_agreement": len(exact),
            "exact_agreement_rate": len(exact) / len(compared) if compared else None,
            "by_official_tier": {t: {"compared": sum(l["verification_tier"] == t for l, _ in compared),
                                     "exact": sum(l["verification_tier"] == t for l, _ in exact)}
                                 for t in sorted({l["verification_tier"] for l, _ in compared})},
            "disagreements": [{"player_id": l["player_id"], "school": l["school"], "season": l["season"],
                               "official_gp": l["games_played"], "official_tier": l["verification_tier"],
                               "statcrew_gp": o["games_played"], "statcrew_names": o["identity"]["official_names"]}
                              for l, o in compared if l["games_played"] != o["games_played"]]}


def select_validation(args):
    """Frozen stratified sample over collected school/seasons whose horizon is accepted."""
    acceptance, summaries, labels, _, _ = build(args)
    rule = acceptance["validation"]
    seed = rule["seed"]
    strata = defaultdict(list)
    for (school, season), s in summaries.items():
        if s["status"] != "horizon_accepted":
            continue
        era = next(i for i, (a, b) in enumerate(rule["strata"]["era"]) if a <= season <= b)
        strata[(era, bool(s["excluded_postseason_game_ids"]))].append((school, season))
    order = {k: sorted(v, key=lambda x: hashlib.sha256(f"{x[0]}|{x[1]}|{seed}".encode()).hexdigest())
             for k, v in strata.items()}
    chosen = {k: v[:rule["school_seasons_per_stratum"]] for k, v in order.items()}
    by_key = defaultdict(list)
    for label in labels:
        by_key[(label["school"], label["season"])].append(label)

    def counts(selected):
        rows = [l for k in selected for l in by_key[k] if l["evidence"]]
        gp = [l["evidence"]["season_minus_postseason_gp"] for l in rows]
        return {"total": len(rows), "gp_1_to_3": sum(g is not None and 1 <= g <= 3 for g in gp),
                "no_label_production": sum(not any(all(u["observed_mask"]) for u in l["uses"]) for l in rows),
                "gp_at_least_12": sum(g is not None and g >= 12 for g in gp),
                "postseason_team": sum(bool(l["excluded_postseason_game_ids"]) for l in rows)}

    top_ups = []
    flat = lambda: [x for v in chosen.values() for x in v]
    for group, minimum in rule["minimum_player_records"].items():
        while counts(flat())[group] < minimum:
            gains = []
            for k, v in order.items():
                nxt = v[len(chosen[k])] if len(chosen[k]) < len(v) else None
                if nxt:
                    gains.append((counts(flat() + [nxt])[group] - counts(flat())[group], k, nxt))
            gains = [g for g in gains if g[0] > 0]
            if not gains:
                raise ValueError(f"Validation minimum for {group} cannot be met")
            _, k, nxt = max(gains, key=lambda g: (g[0], -g[1][0], g[1][1]))
            chosen[k].append(nxt)
            top_ups.append({"group": group, "school": nxt[0], "season": nxt[1]})
    rows = [{"school": s, "season": y, "stratum": {"era": rule["strata"]["era"][k[0]], "postseason_team": k[1]}}
            for k in sorted(chosen) for s, y in chosen[k]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "validation_sample.jsonl", rows)
    print(json.dumps({"school_seasons": len(rows), "top_ups": top_ups, "counts": counts(flat())}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "select-validation", "build"))
    parser.add_argument("--stage", choices=("seasons", "postseason", "game_level", "statcrew"), default="seasons")
    parser.add_argument("--include-reported", action="store_true",
                        help="statcrew stage: also collect seasons that have a season report (validation)")
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY)
    parser.add_argument("--raw-dir", type=Path, default=op.RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/regular_season_participation/labels-v3"))
    parser.add_argument("--schools", nargs="*")
    parser.add_argument("--seasons", nargs="*", type=int)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--retry-errors", action="store_true", help="refetch cached non-200 responses")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    elif args.command == "select-validation":
        select_validation(args)
    else:
        from participation_report import write_outputs
        write_outputs(args, *build(args))


if __name__ == "__main__":
    main()
