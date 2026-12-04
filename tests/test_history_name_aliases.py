import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import history_name_aliases as aliases
import participation_labels as labels


class CompositeNameTests(unittest.TestCase):
    def fixture(self):
        raw = "BRAXTON,BRAYLO|BRAXTON,BRAYLON"
        return ({"players": [{"name": raw, "uniform": "1", "name_from_stats": raw}],
                 "totals": [{"name": raw, "count": 164, "yards": 1133}]},
                [{"player_id": "1", "original_names": ["Braylon Braxton"]}],
                [{"id": 1, "firstName": "Braylon", "lastName": "Braxton"}])

    def test_exact_component_restores_uniform_changed_game_match(self):
        official, inventory, roster = self.fixture()
        original = copy.deepcopy(official)
        result, audit = aliases.normalize(official, inventory, roster)
        self.assertEqual(result["players"][0]["name"], "BRAXTON,BRAYLON")
        self.assertEqual(result["totals"][0]["name"], "BRAXTON,BRAYLON")
        self.assertEqual(result["players"][0]["name_from_stats"], original["players"][0]["name"])
        box = {"players": [{"name": "BRAXTON,BRAYLON", "uniform": "1B", "game_played": "1"}]}
        self.assertFalse(labels.match_box_player(official["players"], box))
        self.assertTrue(labels.match_box_player(result["players"], box))
        self.assertEqual(audit[0]["raw_name"], original["players"][0]["name"])
        self.assertEqual(official, original)

    def test_ordinary_names_are_identical(self):
        official, inventory, roster = self.fixture()
        official["players"][0]["name"] = "BRAXTON,BRAYLON"
        result, audit = aliases.normalize(official, inventory, roster)
        self.assertEqual(result, official)
        self.assertEqual(audit, [])

    def test_conflicting_empty_and_unmatched_components_fail(self):
        for name in ("BRAXTON,JAMES|BRAXTON,BRAYLON", "OTHER,BRAYLO|BRAXTON,BRAYLON",
                     "|BRAXTON,BRAYLON", "BRAXTON,BRAYLO|BRAXTON,BRAYL"):
            with self.subTest(name=name):
                official, inventory, roster = self.fixture()
                official["players"][0]["name"] = name
                with self.assertRaises(ValueError):
                    aliases.normalize(official, inventory, roster)

    def test_full_roster_and_official_row_ambiguity_fail(self):
        official, inventory, roster = self.fixture()
        for other in ({"id": 2, "firstName": "Braylon", "lastName": "Braxton"},
                      {"id": 2, "firstName": "Braylo", "lastName": "Braxton"}):
            with self.assertRaisesRegex(ValueError, "full school roster"):
                aliases.normalize(official, inventory, roster + [other])
        official["players"].append({"name": "BRAXTON,BRAYLON", "uniform": "2"})
        with self.assertRaisesRegex(ValueError, "another official player"):
            aliases.normalize(official, inventory, roster)


if __name__ == "__main__":
    unittest.main()
