import json
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import official_participation as op
import participation_labels as pl


def nuxt(state):
    """Serialize a nested object into the flat __NUXT_DATA__ array format the parser expects."""
    table = []

    def put(value):
        index = len(table)
        table.append(None)
        if isinstance(value, dict):
            table[index] = {k: put(v) for k, v in value.items()}
        elif isinstance(value, list):
            table[index] = [put(v) for v in value]
        else:
            table[index] = value
        return index

    put(state)
    return f'<script type="application/json" id="__NUXT_DATA__">{json.dumps(table)}</script>'


def season_page(players, games, passing=()):
    stat = lambda name, raw, gp, att, yds: {
        "isAFooterStat": False, "playerName": name, "nameFromStats": raw, "playerRosterBioId": "1",
        "playerUniform": "7", "gamesPlayed": str(gp), "attempts": str(att), "yards": str(yds)}
    total = {"isAFooterStat": True, "playerName": "Total", "attempts": str(sum(p[3] for p in passing))}
    cume = {"ourTeamName": "Test U", "ourTeamId": "TU", "record": "1-1", "pdfDoc": None,
            "gameByGameStats": {
                "ourOffensiveStats": [{"isAFooterStat": False, "date": d, "opponent": o, "isAtHome": True,
                                       "result": "W", "score": "1-0", "boxscoreUrl": f"/box/{i}"}
                                      for i, (d, o) in enumerate(games)],
                "playerGameByGameStats": [{"isAFooterStat": False, "playerName": n, "nameFromStats": raw,
                                           "playerUniform": u, "playerRosterBioId": "9", "playerUrl": None,
                                           "gamesPlayed": str(gp)} for n, raw, u, gp in players]},
            "overallIndividualStats": {"individualStats": {
                "individualPassingStats": [stat(*p) for p in passing] + [total],
                "individualRushingStats": [], "individualReceivingStats": []}}}
    return nuxt({"pinia": {"statsSeason": {"cumulativeStats": {"k": cume}}}})


def schedule(*games):
    return {i: {"id": i, "homeTeam": home, "awayTeam": away, "startDate": f"{day}T23:00:00.000Z",
                "completed": True, "kind": kind} for i, (home, away, day, kind) in enumerate(games)}


class NameTests(unittest.TestCase):
    def test_name_formats_normalize(self):
        self.assertEqual(pl.name_key("BARRETT,JT"), pl.name_key("J.T. Barrett"))
        self.assertEqual(pl.name_key("Smith Jr., Irv", True), pl.name_key("Irv Smith", True))

    def test_surname_initial_requires_compatible_first_name(self):
        self.assertTrue(pl.surname_initial("BURROUGHS, D.", "Dallas Burroughs"))
        self.assertTrue(pl.surname_initial("Newell, Jake", "Jacob Newell"))
        self.assertFalse(pl.surname_initial("Brown IV, Louis", "Lavon Brown"))
        self.assertTrue(pl.compatible("ALLEN,N", "ALLEN,NICK"))
        self.assertFalse(pl.compatible("ALLEN,N", "ALLISON,NICK"))


class ParserTests(unittest.TestCase):
    def test_season_uses_raw_stat_names_not_bio_links(self):
        html = season_page([("Curtis, Kory", "BARRETT,JT", "16", 13)], [("09/02/2023", "A")],
                           passing=[("Curtis, Kory", "BARRETT,JT", 13, 300, 2500)])
        parsed = op.parse_season(html)
        self.assertEqual(parsed["players"][0]["name"], "BARRETT,JT")
        self.assertEqual(parsed["players"][0]["display_name"], "Curtis, Kory")
        self.assertEqual(parsed["totals"][0]["name"], "BARRETT,JT")
        self.assertEqual(parsed["team_totals"]["passing"], 300)

    def test_empty_archive_is_unavailable_not_parsed(self):
        self.assertIsNone(op.parse_season(nuxt({"pinia": {"statsSeason": {"cumulativeStats": {"k": {}}}}})))

    def test_classic_box_combines_starters_and_reserves(self):
        rows = lambda names: "".join(f"<tr><td>{n}</td><td>{p}</td></tr>" for n, p in names)
        html = ('<div class="box-score-graphic"><img src="/images/logos/site/site.png" alt="Home logo"></div></figure>'
                '<title>Football vs X on 9/1/2012 - Box Score</title><section id="starters">'
                '<table><caption>HOM - Offense</caption><tbody>' + rows([("1", "A,B")]) + '</tbody></table>'
                '<table><caption>HOM - Defense</caption><tbody>' + rows([("2", "C,D")]) + '</tbody></table>'
                '<table><caption>VIS - Offense</caption><tbody>' + rows([("3", "E,F")]) + '</tbody></table>'
                '<table><caption>VIS - Defense</caption><tbody>' + rows([("4", "G,H")]) + '</tbody></table>'
                '<h4>Player Participation</h4>'
                '<table><caption>Home</caption><tbody>' + rows([("5", "I,J")]) + '</tbody></table>'
                '<table><caption>Visitor</caption><tbody>' + rows([("6", "K,L")]) + '</tbody></table></section>')
        box = op.parse_classic_box(html)
        self.assertEqual(box["team"], "Home")
        self.assertEqual([p["name"] for p in box["players"]], ["A,B", "C,D", "I,J"])


class ClassificationTests(unittest.TestCase):
    def test_dates_opponent_fallback_and_missing_games(self):
        official = {"games": [{"date": "9/2/2023", "opponent": "A", "result": "W", "score": "1-0"},
                              {"date": "10/05/2023", "opponent": "San Diego St.", "result": "W", "score": "1-0"},
                              {"date": "1/1", "opponent": "C", "result": "L", "score": "0-1"}]}
        games = schedule(("Test U", "A", "2023-09-03", "regular"),
                         ("Test U", "San Diego State", "2023-10-01", "regular"),
                         ("C", "Test U", "2024-01-01", "postseason"),
                         ("Test U", "D", "2023-11-01", "regular"))
        rows, problems = pl.classify("Test U", 2023, official, games, aliases={})
        self.assertEqual([r["kind"] for r in rows], ["regular", "regular", "postseason"])
        self.assertEqual(rows[1]["match"]["method"], "opponent_within_7_days_date_discrepancy")
        self.assertEqual(pl.game_date("1/1", 2023), date(2024, 1, 1))
        self.assertEqual(len(problems), 1)
        self.assertIn("absent from official list", problems[0])


class EvidenceTests(unittest.TestCase):
    def context(self, players, bowl_players):
        games = [{"index": 0, "kind": "regular", "cfbd_id": 1, "date": "9/1"},
                 {"index": 1, "kind": "regular", "cfbd_id": 2, "date": "9/8"},
                 {"index": 2, "kind": "postseason", "cfbd_id": 3, "date": "1/1"}]
        box = {"players": [{"name": n, "uniform": u, "game_played": "1", "stats": {}} for n, u in bowl_players]}
        return {"official": {"players": players}, "games": games, "regular": games[:2], "excluded": games[2:],
                "boxes": {2: box}}

    def player(self, name, uniform, gp):
        return {"name": name, "display_name": name, "uniform": uniform, "roster_id": None, "gp": gp}

    def test_postseason_appearance_is_subtracted_only_for_that_player(self):
        a, b = self.player("A,B", "1", 3), self.player("C,D", "2", 2)
        ctx = self.context([a, b], [("A,B", "1")])
        self.assertEqual(pl.player_evidence([a], ctx, False)["season_minus_postseason_gp"], 2)
        self.assertEqual(pl.player_evidence([b], ctx, False)["season_minus_postseason_gp"], 2)

    def test_impossible_regular_count_is_rejected(self):
        a = self.player("A,B", "1", 3)
        evidence = pl.player_evidence([a], self.context([a], []), False)
        self.assertIsNone(evidence["season_minus_postseason_gp"])
        self.assertTrue(evidence["problems"])

    def test_split_rows_require_game_level(self):
        rows = [self.player("ALLEN,NICK", "5", 2), self.player("ALLEN,N", "5", 1)]
        evidence = pl.player_evidence(rows, self.context(rows, [("ALLEN,N", "5")]), False)
        self.assertIsNone(evidence["season_minus_postseason_gp"])
        self.assertIn("official_possible_split_rows", evidence["problems"])

    def test_relative_numerator_gap(self):
        floors = {"count": 1, "yards": 20}
        self.assertAlmostEqual(pl.relative_disagreement({"official": [132, 658], "cfbd": [132, 651]}, floors), 7 / 651)
        self.assertEqual(pl.relative_disagreement({"official": [0, 0], "cfbd": [354, 2939]}, floors), 1.0)
        self.assertEqual(pl.relative_disagreement({"official": [2, 3], "cfbd": [0, 0]}, floors), 2.0)

    def test_absence_from_incomplete_stat_table_is_not_zero(self):
        official = {"totals": [{"category": "passing", "count": 10}], "team_totals": {"passing": 30}}
        self.assertIsNone(pl.official_regular_totals([], [], "passing", official))
        official["team_totals"]["passing"] = 10
        self.assertEqual(pl.official_regular_totals([], [], "passing", official), ([0, 0], False))


class GamesPlayedDecisionTests(unittest.TestCase):
    ACCEPTANCE = {"game_level_only_platforms": ["wmt", "sidearm_classic"]}

    def decide(self, game_gp, season_gp, platform="wmt", horizon=True, produced=False):
        out = {"games_played": None, "verification_tier": "unknown", "label_status": None, "rejected_claims": []}
        evidence = {"season_minus_postseason_gp": season_gp, "game_level_gp": game_gp, "problems": []}
        summary = {"platform": platform, "season_table_horizon_verified": horizon}
        pl.decide_gp(out, evidence, summary, False, self.ACCEPTANCE, produced)
        return out

    def test_zero_gp_with_production_is_rejected(self):
        out = self.decide(0, None, produced=True)
        self.assertEqual((out["label_status"], out["games_played"]), ("zero_gp_contradicts_production", None))
        self.assertEqual(self.decide(0, None)["games_played"], 0)

    def test_unaccepted_season_table_still_cross_checks_game_level(self):
        out = self.decide(0, 9)
        self.assertEqual((out["label_status"], out["games_played"]), ("validation_disagreement", None))
        self.assertEqual(self.decide(9, 9)["games_played"], 9)
        # A season table with an unverified horizon cannot contradict the game-level count.
        self.assertEqual(self.decide(9, 8, horizon=False)["games_played"], 9)

    def test_production_includes_official_values(self):
        self.assertFalse(pl.reports_production([{"values": [0.0, 0.0], "observed_mask": [True, True]}],
                                               [{"official": [0, 0]}]))
        self.assertTrue(pl.reports_production([{"values": [None, None], "observed_mask": [False, False]}],
                                              [{"official": [1, 4]}]))


if __name__ == "__main__":
    unittest.main()
