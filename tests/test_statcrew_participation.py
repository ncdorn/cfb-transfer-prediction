import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import participation_labels as pl
import statcrew_participation as sc

STARTERS = "\n".join(f"WR   {n} Starter{n}, A" for n in range(1, 22))


def report(home_rows="", home_extra="", rush_home="Smith, John      3   20    0   20  0 12  6.7\n"):
    rushing = sum(int(r.split()[2]) for r in rush_home.strip().splitlines()) if rush_home.strip() else 0
    net = sum(int(r.split()[5]) for r in rush_home.strip().splitlines()) if rush_home.strip() else 0
    table = lambda rows, n, y: (f"Rushing         No Gain Loss  Net TD Lg  Avg\n{'-' * 44}\n{rows}"
                                f"Totals...       {n}   {y}    0   {y}  0 12  1.0\n\n"
                                f"Passing         Cmp-Att-Int Yds TD Long Sack\n{'-' * 44}\nTotals...         0-0-0   0  0    0    0\n\n"
                                f"Receiving        No.  Yds   TD Long\n{'-' * 35}\nTotals...          0    0    0    0\n")
    return f"""<html><body><pre>
                    Individual Statistics (Final)
                         Test Football
          Visitor St. vs #9 Test U (Sep 06, 2014 at Home, ST)
Visitor St.
{table("", 0, 0)}
Test U
{table(rush_home, rushing, net)}
                    Game Participation (Final)
Game Starters:
Visitor St.
POS  ## OFFENSE
{STARTERS}
Test U
POS  ## OFFENSE
{STARTERS}
{home_rows}
Player participation:
Visitor St.: 30-Doe, Jim, 31-Roe, Ray.
Test U: 22-Smith, John, 23A-Jones, B.{home_extra}.
Play-by-Play Summary
</pre></body></html>"""


class ParserTests(unittest.TestCase):
    def test_parses_teams_participants_and_stats(self):
        game = sc.parse_game(report())
        self.assertEqual((game["date"], game["visitor"], game["home"]), ("2014-09-06", "Visitor St.", "Test U"))
        home = game["teams"]["Test U"]
        names = {(p["uniform"], p["name"]): p["game_started"] for p in home["players"]}
        self.assertEqual(names[("22", "Smith, John")], "0")
        self.assertEqual(names[("23A", "Jones, B.")], "0")
        self.assertEqual(names[("1", "Starter1, A")], "1")
        self.assertEqual(home["starters"], 21)
        self.assertEqual(home["stats"]["rushing"], {"Smith, John": [3, 20]})

    def test_totals_must_reconcile(self):
        bad = report().replace("Totals...       3   20", "Totals...       4   20")
        with self.assertRaisesRegex(ValueError, "Totals row"):
            sc.parse_game(bad)

    def test_page_without_participation_is_none(self):
        self.assertIsNone(sc.parse_game("<html>Box score only</html>"))

    def test_numeric_dates(self):
        self.assertEqual(sc.parse_date("08/30/14").isoformat(), "2014-08-30")
        self.assertEqual(sc.parse_date("Sept. 6, 2014").isoformat(), "2014-09-06")


class IdentityTests(unittest.TestCase):
    roster = {"1": {"id": "1", "firstName": "John", "lastName": "Smith", "jersey": 22},
              "2": {"id": "2", "firstName": "Bob", "lastName": "Jones", "jersey": 23},
              "3": {"id": "3", "firstName": "Bill", "lastName": "Jones", "jersey": 40}}
    acceptance = json.loads(pl.ACCEPTANCE.read_text())

    def label(self, player_id, names, lists, values=(None, None), position="RB"):
        ctx = {"regular": [{"index": i, "cfbd_id": 100 + i} for i in range(len(lists))],
               "boxes": {i: team for i, team in enumerate(lists)}}
        record = {"player_id": player_id, "original_names": names,
                  "uses": [{"position": position, "values": list(values), "observed_mask": [v is not None for v in values]}]}
        out = {"games_played": None, "rejected_claims": [], "numerator_disagreement": None, "label_status": None}
        pl.statcrew_label(out, record, ctx, self.roster, self.acceptance)
        return out

    @staticmethod
    def team(players, rushing=None):
        return {"players": [{"name": n, "uniform": u} for u, n in players],
                "stats": {"rushing": rushing or {}, "passing": {}, "receiving": {}}}

    def test_counts_games_and_checks_production(self):
        lists = [self.team([("22", "Smith, John")], {"Smith, John": [3, 20]}), self.team([("22", "Smith, J.")]),
                 self.team([("5", "Other, Guy")])]
        out = self.label("1", ["John Smith"], lists, (3, 20))
        self.assertEqual((out["label_status"], out["games_played"]), ("accepted", 2))
        self.assertEqual(out["verification_tier"], "statcrew_game_level")

    def test_initial_needs_jersey_when_roster_is_ambiguous(self):
        # 'Jones, B.' fits Bob (23) and Bill (40); uniform 23 identifies Bob only.
        lists = [self.team([("23", "Jones, B.")])]
        self.assertEqual(self.label("2", ["Bob Jones"], lists)["games_played"], 1)
        self.assertEqual(self.label("3", ["Bill Jones"], lists)["label_status"], "statcrew_no_appearance")
        # A letter-suffixed code is not a jersey number, so it cannot corroborate.
        lists = [self.team([("23A", "Jones, B.")])]
        self.assertEqual(self.label("2", ["Bob Jones"], lists)["label_status"], "statcrew_no_appearance")

    def test_unlinked_compatible_entry_makes_unknown(self):
        lists = [self.team([("22", "Smith, John")]), self.team([("9", "Smith, J.")])]
        self.assertEqual(self.label("1", ["John Smith"], lists)["label_status"], "statcrew_possible_unlinked_appearance")

    def test_absence_is_unknown_never_zero(self):
        out = self.label("1", ["John Smith"], [self.team([("5", "Other, Guy")])])
        self.assertEqual((out["label_status"], out["games_played"]), ("statcrew_no_appearance", None))

    def test_production_disagreement_is_rejected(self):
        lists = [self.team([("22", "Smith, J.")], {"Smith, J.": [3, 20]})]
        out = self.label("1", ["John Smith"], lists, (10, 90))
        self.assertEqual(out["label_status"], "identity_or_numerator_contradicted")


class WmtPathTests(unittest.TestCase):
    def test_candidates_keep_v2_url_first(self):
        cfg = {"domains": {"LSU": "lsusports.net", "Iowa": "hawkeyesports.com"}, "wmt_sport_slugs": {"LSU": "fb"},
               "wmt_season_paths": ["stats/season/{season}", "stats/season/{season}-{next2}/"]}
        self.assertEqual(pl.wmt_season_urls("Iowa", 2015, cfg),
                         ["https://hawkeyesports.com/sports/football/stats/season/2015",
                          "https://hawkeyesports.com/sports/football/stats/season/2015-16/"])
        self.assertEqual(pl.wmt_season_urls("LSU", 2019, cfg)[0], "https://lsusports.net/sports/fb/stats/season/2019")

    def test_wrong_academic_year_is_not_used(self):
        cfg = {"domains": {"X": "x.edu"}, "wmt_schools": ["X"],
               "wmt_season_paths": ["stats/season/{season}", "stats/season/{season}-{next2}/"]}
        pages = {"https://x.edu/sports/football/stats/season/2015": "wmt.games/x/stats/season/111",
                 "https://x.edu/sports/football/stats/season/2015-16/": "wmt.games/x/stats/season/222",
                 pl.wmt_data_url("111"): json.dumps({"team": {"academicYear": 2027}}),
                 pl.wmt_data_url("222"): json.dumps({"team": {"academicYear": 2016}})}
        metas, text, kind = pl.season_report("X", 2015, cfg, None, get=lambda url: ({"url": url}, pages.get(url)))
        self.assertEqual((metas[0]["url"], kind), ("https://x.edu/sports/football/stats/season/2015-16/", "wmt"))
        self.assertEqual(json.loads(text)["team"]["academicYear"], 2016)


if __name__ == "__main__":
    unittest.main()
