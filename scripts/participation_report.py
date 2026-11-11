"""Write R1 participation outputs: label table, game manifest, validation, coverage and hashes."""

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from participation_labels import ACCEPTANCE, SOURCES, digest, write_jsonl

VERSION = "regular-season-participation-v3"


def count_by(rows, *keys):
    out = defaultdict(Counter)
    for row in rows:
        out["|".join(str(row[k]) for k in keys[:-1]) or "all"][str(row[keys[-1]])] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def validation_report(labels, sampled, acceptance):
    rows = [l for l in labels if (l["school"], l["season"]) in sampled and l["evidence"]]
    compared = [l for l in rows if l["evidence"]["game_level_gp"] is not None
                and l["evidence"]["season_minus_postseason_gp"] is not None]
    agree = [l for l in compared if l["evidence"]["game_level_gp"] == l["evidence"]["season_minus_postseason_gp"]]
    groups = {
        "gp_1_to_3": lambda l: 1 <= l["evidence"]["game_level_gp"] <= 3,
        "gp_at_least_12": lambda l: l["evidence"]["game_level_gp"] >= 12,
        "no_label_production": lambda l: not any(all(u["observed_mask"]) for u in l["uses"]),
        "postseason_team": lambda l: bool(l["excluded_postseason_game_ids"]),
        "historical_2011_2016": lambda l: l["season"] <= 2016,
        "season_2020": lambda l: l["season"] == 2020,
    }
    by_group = {}
    for name, keep in groups.items():
        sub = [l for l in compared if keep(l)]
        by_group[name] = {"compared": len(sub), "exact": sum(l in agree for l in sub)}
    rate = len(agree) / len(compared) if compared else None
    required = acceptance["validation"]["required_exact_agreement"]
    minimum = acceptance["validation"]["minimum_player_records"]
    support = {"total": len(compared), **{k: by_group[k]["compared"] for k in minimum if k != "total"}}
    return {
        "school_seasons": len(sampled),
        "player_records_in_sample": len(rows),
        "compared_both_tiers": len(compared),
        "exact_agreement": len(agree),
        "exact_agreement_rate": rate,
        "required_exact_agreement": required,
        "minimum_support": minimum,
        "support": support,
        "support_met": all(support[k] >= v for k, v in minimum.items()),
        "agreement_met": rate is not None and rate >= required,
        "by_group": by_group,
        "disagreements": [{"player_id": l["player_id"], "school": l["school"], "season": l["season"],
                           "names": l["original_names"], "official": l["evidence"]["official_name"],
                           "season_tier_gp": l["evidence"]["season_minus_postseason_gp"],
                           "game_level_gp": l["evidence"]["game_level_gp"],
                           "game_level_appearances": l["evidence"]["game_level_appearances"]}
                          for l in compared if l not in agree],
        "independence_note": ("Game-level counts use individual official box-score participation lists; the "
                              "season table is the same publisher's cumulative report. This validates scope, "
                              "aggregation and identity linkage, not the underlying stat-crew participation flags."),
    }


def espn_agreement(labels, inventory_dir):
    """Official full-season GP vs cached ESPN full-season GP claims (reported, never used for labels)."""
    claims = {}
    with open(inventory_dir / "participation_inventory.jsonl") as stream:
        for line in stream:
            r = json.loads(line)
            values = {c["reported_games"] for c in r.get("reported_gp_claims") or []
                      if c.get("reported_games") is not None and c.get("reported_horizon") == "full_season_including_postseason"}
            if len(values) == 1:
                claims[(r["player_id"], r["school"], r["season"])] = values.pop()
    pairs = [(l["evidence"]["official_full_season_gp"], claims[k]) for l in labels  # StatCrew evidence has none
             if l["evidence"] and l["evidence"].get("official_full_season_gp") is not None
             and (k := (l["player_id"], l["school"], l["season"])) in claims]
    return {"pairs": len(pairs), "exact": sum(a == b for a, b in pairs),
            "absolute_difference": dict(sorted(Counter(abs(a - b) for a, b in pairs).items()))}


def write_outputs(args, acceptance, summaries, labels, sampled, statcrew_check):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    labels = sorted(labels, key=lambda l: (l["season"], l["school"], l["player_id"]))
    write_jsonl(out / "labels.jsonl", labels)
    write_jsonl(out / "school_seasons.jsonl", [summaries[k] for k in sorted(summaries, key=lambda k: (k[1], k[0]))])
    accepted = [{"player_id": l["player_id"], "school": l["school"], "season": l["season"],
                 "games_played": l["games_played"], "verification_tier": l["verification_tier"],
                 "numerator_disagreement": bool(l["numerator_disagreement"])}
                for l in labels if l["label_status"] == "accepted"]
    write_jsonl(out / "accepted_labels.jsonl", accepted)
    needs = sorted({(l["school"], l["season"]) for l in labels if l["label_status"] in
                    ("official_possible_split_rows_need_game_level", "zero_gp_requires_game_level",
                                         "platform_requires_game_level",
                                         "season_horizon_unverified_requires_game_level")})
    write_jsonl(out / "game_level_requests.jsonl", [{"school": s, "season": y} for s, y in needs])
    validation = validation_report(labels, sampled, acceptance) if sampled else None
    if validation:
        (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (out / "statcrew_validation.json").write_text(json.dumps(statcrew_check, indent=2) + "\n")
    uses = [{"cohort": u["cohort"], "role": u["role"], "position": u["position"], "season": l["season"],
             "status": l["label_status"], "tier": l["verification_tier"],
             "accepted": l["label_status"] == "accepted",
             "rate_pair": l["label_status"] == "accepted" and l["games_played"] > 0 and all(u["observed_mask"])}
            for l in labels for u in l["uses"]]
    platform = Counter(s.get("platform", "none") for s in summaries.values())
    report = {
        "version": VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {str(p): digest(p) for p in (ACCEPTANCE, SOURCES, args.inventory_dir / "participation_inventory.jsonl",
                                               args.inventory_dir / "school_seasons.jsonl",
                                               Path("scripts/participation_labels.py"),
                                               Path("scripts/official_participation.py"),
                                               Path("scripts/participation_report.py"))},
        "outputs": {name: digest(out / name) for name in ("labels.jsonl", "school_seasons.jsonl", "accepted_labels.jsonl")},
        "accepted_label_sha256": hashlib.sha256((out / "accepted_labels.jsonl").read_bytes()).hexdigest(),
        "school_seasons": {"total": len(summaries), "by_status": dict(Counter(s["status"] for s in summaries.values())),
                           "by_platform": dict(platform)},
        "player_school_seasons": {"total": len(labels), "by_status": dict(Counter(l["label_status"] for l in labels)),
                                  "by_tier": dict(Counter(l["verification_tier"] for l in labels)),
                                  "zero_gp_accepted": sum(l["games_played"] == 0 for l in labels),
                                  "accepted_with_numerator_disagreement": sum(
                                      l["label_status"] == "accepted" and bool(l["numerator_disagreement"])
                                      for l in labels)},
        "coverage": {
            "uses_by_cohort_role_accepted": count_by(uses, "cohort", "role", "accepted"),
            "outcome_rate_pairs_by_cohort_year": count_by([u for u in uses if u["role"] == "outcome"],
                                                          "cohort", "season", "rate_pair"),
            "outcome_rate_pairs_by_cohort_position": count_by([u for u in uses if u["role"] == "outcome"],
                                                              "cohort", "position", "rate_pair"),
            "uses_by_season_accepted": count_by(uses, "season", "accepted"),
            "uses_by_tier": count_by(uses, "role", "tier"),
            "uses_by_status": count_by(uses, "role", "status"),
        },
        "numerator_checks": dict(Counter("none" if c["official"] is None else "agree" if c["agrees"] else "disagree"
                                         for l in labels for c in l["numerator_check"] or [])),
        "espn_full_season_agreement": espn_agreement(labels, args.inventory_dir),
        "validation": None if not validation else {k: validation[k] for k in (
            "school_seasons", "compared_both_tiers", "exact_agreement", "exact_agreement_rate", "support_met",
            "agreement_met")},
        "statcrew_validation": {k: v for k, v in statcrew_check.items() if k != "disagreements"},
        "gates": {"acceptance_rules_frozen_before_model_errors": False,  # v3 revision follows the R2-R4 benchmark
                  "statcrew_validation_met": statcrew_check["gate_met"],
                  "validation_support_met": bool(validation and validation["support_met"]),
                  "validation_agreement_met": bool(validation and validation["agreement_met"])},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("school_seasons", "player_school_seasons", "validation")}, indent=1))
