"""Resolve exact, corroborated components of composite historical stat-file names."""

import copy

from participation_labels import name_key


RULE = "exact_composite_name_component_v1"


def parts(name):
    if name.count(",") != 1:
        raise ValueError(f"Composite name component must be Last,First: {name}")
    last, first = (name_key(value) for value in name.split(","))
    if not last or not first:
        raise ValueError("Empty composite name component")
    return last, first


def normalize(official, inventory, roster, ignore_unrequested=False):
    """Normalize only a unique exact inventoried full-name component with unique roster identity.

    Every raw component must be a prefix of the same roster given name and have
    exactly that surname. Ambiguity is checked against the entire school roster.
    GP, uniforms, raw stat-file fields and source bytes are never changed.
    """
    result, audit = copy.deepcopy(official), []
    mapping = {}
    for index, player in enumerate(official["players"]):
        raw = player["name"]
        if "|" not in raw:
            continue
        components = raw.split("|")
        candidates = [(record, component) for record in inventory for component in components
                      if name_key(component) in {name_key(n) for n in record["original_names"]}]
        if not candidates:
            if ignore_unrequested:
                continue
            raise ValueError(f"Composite name has no exact inventoried full-name component: {raw}")
        parsed = [parts(value) for value in components]
        targets = {(r["player_id"], name_key(component)) for r, component in candidates}
        if len(targets) != 1:
            raise ValueError(f"Composite name matches multiple inventoried identities: {raw}")
        target_id, target_name = targets.pop()
        selected = next(c for _, c in candidates if name_key(c) == target_name)
        last, first = parts(selected)
        if any(l != last or not first.startswith(f) for l, f in parsed):
            raise ValueError(f"Composite names are not same-surname given-name prefixes: {raw}")
        possible = {str(r["id"]) for r in roster if any(
            name_key(r["lastName"]) == l and name_key(r["firstName"]).startswith(f) for l, f in parsed)}
        if possible != {target_id}:
            raise ValueError(f"Composite name is ambiguous in the full school roster: {raw}")
        aliases = {name_key(c) for c in components}
        if any(i != index and aliases & {name_key(c) for c in other["name"].split("|")}
               for i, other in enumerate(official["players"])):
            raise ValueError(f"Composite name collides with another official player row: {raw}")
        mapping[raw] = selected
        result["players"][index]["name"] = selected
        audit.append({"player_id": target_id, "raw_name": raw, "components": components,
                      "normalized_name": selected, "season_uniform": player["uniform"],
                      "full_roster_identity_unique": True, "rule": RULE})
    for row in result["totals"]:
        if row["name"] in mapping:
            row["name"] = mapping[row["name"]]
    return result, audit
