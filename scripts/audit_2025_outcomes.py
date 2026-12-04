"""Isolated 2025 outcome collection/audit. Never fits models, reads forecasts or computes model errors."""

import argparse
import contextlib
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import audit_reserved_histories as histories
import history_name_aliases as aliases
import participation_labels as labels
import participation_report as reporting

CONFIG = Path('config/outcomes_2025_audit.json')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def load_config(path):
    config = read_json(path)
    for name, expected in config['pinned_inputs'].items():
        if labels.digest(name) != expected:
            raise ValueError(f'Frozen outcome-audit input changed: {name}')
    return config


def args_for(config):
    return argparse.Namespace(inventory_dir=Path(config['root'])/'inventory', output_dir=Path(config['root'])/'evidence',
                              raw_dir=Path(config['official_raw']), schools=None, seasons=[2025], workers=24,
                              include_reported=False, retry_errors=False)


def production(stats, player_id, school, position):
    category = labels.CATEGORY[position]
    count = {'QB': 'ATT', 'RB': 'CAR', 'WR': 'REC', 'TE': 'REC'}[position]
    selected = {r['statType']: float(r['stat']) for r in stats[category]
                if str(r['playerId']) == player_id and r['team'] == school}
    return [selected.get(count), selected.get('YDS')]


def prepare(config_path):
    config = load_config(config_path)
    args = args_for(config)
    if args.inventory_dir.exists():
        raise FileExistsError('Outcome inventory already exists')
    rows = [r for r in labels.read_jsonl(config['original_source']) if r['outcome_year'] == 2025]
    reserved = labels.read_jsonl(Path(config['reserved_input_dir'])/'flat.jsonl')
    if len(rows) != 592 or {r['example_id'] for r in rows} != {r['example_id'] for r in reserved}:
        raise ValueError('Original outcomes must cover the exact frozen592 IDs')
    old = {r['example_id']: r for r in reserved}
    for r in rows:
        if r['cohort'] != 'transfer' or any(r[k] != old[r['example_id']][k] for k in ('player_id','position','outcome_year')):
            raise ValueError('Outcome identity differs from frozen candidate')
    stats = {category: read_json(Path(config['cfbd_dir'])/f'stats_player_season_2025_seasonType_regular_category_{category}.json')['records']
             for category in ('passing','rushing','receiving')}
    roster = read_json(Path(config['cfbd_dir'])/'roster_2025.json')['records']
    schools = sorted({r['school'] for r in rows})
    records = {}
    for r in rows:
        key = (str(r['player_id']), r['school'])
        if key in records:
            raise ValueError('Duplicate outcome player/school')
        records[key] = {'player_id':key[0], 'school':key[1], 'season':2025,'original_names':[r['player_name']],
                        'reported_gp_claims':[], 'uses':[{'example_id':r['example_id'],'cohort':'transfer',
                        'outcome_year':2025,'role':'outcome','position':r['position'],
                        'values':r['targets'],'observed_mask':r['target_mask']}]}
    # Independent GP validation includes other skill-position roster players in candidate school/seasons.
    # Their available CFBD numerators are retained; missing production is never changed to zero.
    for r in roster:
        if r['team'] not in schools or r['position'] not in labels.CATEGORY:
            continue
        key = (str(r['id']),r['team'])
        name = f"{r['firstName']} {r['lastName']}"
        if key in records:
            if name not in records[key]['original_names']:
                records[key]['original_names'].append(name)
            continue
        values = production(stats,*key,r['position'])
        records[key] = {'player_id':key[0],'school':key[1],'season':2025,'original_names':[name],
                        'reported_gp_claims':[], 'uses':[{'example_id':f'validation:2025:{key[0]}:{key[1]}',
                        'cohort':'validation','outcome_year':2025,'role':'validation','position':r['position'],
                        'values':values,'observed_mask':[v is not None for v in values]}]}
    args.inventory_dir.mkdir(parents=True)
    args.output_dir.mkdir(parents=True)
    labels.write_jsonl(args.inventory_dir/'participation_inventory.jsonl',sorted(records.values(),key=lambda r:(r['school'],r['player_id'])))
    labels.write_jsonl(args.inventory_dir/'school_seasons.jsonl',[{'school':s,'season':2025} for s in schools])
    labels.write_jsonl(args.inventory_dir/'candidate_outcomes.jsonl',rows)
    schedule = read_json(Path(config['cfbd_dir'])/'games_2025_seasonType_postseason_classification_fbs.json')['records']
    postseason = {g[k] for g in schedule for k in ('homeTeam','awayTeam')}
    seed = read_json(labels.ACCEPTANCE)['validation']['seed']
    order = [{'school':s,'season':2025,'postseason_team':s in postseason,
              'hash':hashlib.sha256(f'{s}|2025|{seed}'.encode()).hexdigest()} for s in schools]
    order.sort(key=lambda r:r['hash'])
    labels.write_jsonl(args.inventory_dir/'validation_order.jsonl',order)
    write_json(args.inventory_dir/'manifest.json',{'config_sha256':labels.digest(config_path),
               'files_sha256':{str(p):labels.digest(p) for p in args.inventory_dir.glob('*.jsonl')},
               'candidates':len(rows),'records':len(records),'school_seasons':len(schools),
               'validation_population':'allQB/RB/WR/TE CFBD roster players in candidate2025school/seasons; candidate numerators unchanged',
               'test_errors_inspected':False})
    print(json.dumps({'candidates':len(rows),'validation_and_candidate_records':len(records),'schools':len(schools)}))


def checked(config_path):
    config = load_config(config_path)
    args = args_for(config)
    manifest = read_json(args.inventory_dir/'manifest.json')
    if manifest['config_sha256'] != labels.digest(config_path):
        raise ValueError('Inventory audit contract changed')
    for path, expected in manifest['files_sha256'].items():
        if labels.digest(path) != expected:
            raise ValueError(f'Inventory changed: {path}')
    return config, args


def collect(config_path, stage, retry_errors=False):
    config, args = checked(config_path)
    args.stage, args.retry_errors = stage, retry_errors
    ledger = args.output_dir/'collection.json'
    attempts = read_json(ledger) if ledger.exists() else []
    if retry_errors and any(a['retry_errors'] and a['stage']==stage for a in attempts):
        raise ValueError('This stage already used its one HTTP-error retry pass')
    attempt = {'stage':stage,'retry_errors':retry_errors,'script_sha256':labels.digest(Path(__file__)),'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'requests':[]}
    attempts.append(attempt)
    write_json(ledger,attempts)
    fetch = labels.op.fetch

    def logged_fetch(url,user_agent,min_interval,raw_dir=labels.op.RAW_DIR,reuse=True):
        if Path(raw_dir) != args.raw_dir:
            raise ValueError('Collection tried to write outside isolated cache')
        cached = labels.op.raw_paths(url,raw_dir)[1]
        network = not(reuse and cached.exists())
        if cached.exists() and not reuse:
            prior = read_json(cached)
            if prior.get('http_status') in (401,403,404) or '403 Forbidden' in prior.get('error',''):
                reuse,network = True,False
        request = {'url':url,'network_request':network,'state':'started'}
        attempt['requests'].append(request)
        meta,text = fetch(url,user_agent,min_interval,raw_dir,reuse)
        request.update(state='complete',http_status=meta.get('http_status'),sha256=meta.get('sha256'))
        return meta,text

    try:
        with patch.object(labels,'CFBD',Path(config['cfbd_dir'])),patch.object(labels.op,'fetch',logged_fetch):
            labels.collect(args)
        attempt['status']='complete'
    except BaseException as exc:
        attempt.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        attempt['finished_at']=datetime.now(timezone.utc).isoformat()
        attempt['requests'].sort(key=lambda r:r['url'])
        attempt['network_requests']=sum(r['network_request'] for r in attempt['requests'])
        write_json(ledger,attempts)


def normalize_supported(official,inventory,roster):
    """The existing alias rule requires exactly Last,First components; unsupported identities stay unknown."""
    blocked={}
    for player in official['players']:
        raw=player['name']
        if '|' not in raw:continue
        keys={labels.name_key(part) for part in raw.split('|')}
        matches=[r for r in inventory if keys & {labels.name_key(name) for name in r['original_names']}]
        if not matches:continue
        try:
            aliases.normalize(official,matches,roster,ignore_unrequested=True)
        except ValueError as exc:
            # A rejected identity is an expected unknown-data state, never an alternate matching method.
            for record in matches:blocked[record['player_id']]=(raw,str(exc))
    eligible=[r for r in inventory if r['player_id'] not in blocked]
    normalized,checks=aliases.normalize(official,eligible,roster,ignore_unrequested=True)
    checks.extend({'player_id':pid,'raw_name':raw,'normalized_name':None,'reason':reason,
                   'action':'unsupported_composite_identity_unknown','rule':aliases.RULE}
                  for pid,(raw,reason) in sorted(blocked.items()))
    return normalized,checks


@contextlib.contextmanager
def evidence_context(config,args):
    inventory = defaultdict(list)
    for r in labels.read_jsonl(args.inventory_dir/'participation_inventory.jsonl'):
        inventory[r['school']].append(r)
    roster = read_json(Path(config['cfbd_dir'])/'roster_2025.json')['records']
    school_season,parse_season = labels.school_season,labels.parse_any_season
    checks = {}

    def audited_school(row,*extra,**kwargs):
        changes=[]
        def parse(html,kind='sidearm'):
            official=parse_season(html,kind)
            if not official or 'error' in official or not any('|' in p['name'] for p in official['players']):
                return official
            normalized,found=normalize_supported(official,inventory[row['school']],
                                                [r for r in roster if r['team']==row['school']])
            changes.extend(found)
            return normalized
        with patch.object(labels,'parse_any_season',parse):
            result=school_season(row,*extra,**kwargs)
        for change in changes:
            change.update(school=row['school'],season=2025,official_source=result[0]['season_source'])
            checks[row['school'],change['player_id']]=change
        return result
    with patch.object(labels,'CFBD',Path(config['cfbd_dir'])),patch.object(labels,'school_season',audited_school),\
         patch.object(labels,'statcrew_school_season',return_value=None):
        yield checks


def build(config_path):
    config,args=checked(config_path)
    with evidence_context(config,args) as aliases_audit:
        evidence=labels.build(args)
        unsupported={(c['school'],c['player_id']) for c in aliases_audit.values()
                     if c.get('action')=='unsupported_composite_identity_unknown'}
        for record in evidence[2]:
            if (record['school'],record['player_id']) not in unsupported:continue
            record['rejected_identity_evidence']=record['evidence']
            if record['games_played'] is not None:
                record['rejected_claims'].append({'gp':record['games_played'],'reason':'composite name outside frozen normalization rule'})
            record.update(games_played=None,games_observed=False,verification_tier='unknown',evidence=None,
                          label_status='unsupported_composite_identity_unknown')
        zero=histories.audit_zero_production(args.raw_dir,evidence[2])
    reporting.write_outputs(args,*evidence)
    labels.write_jsonl(args.output_dir/'zero_gp_audit.jsonl',zero)
    labels.write_jsonl(args.output_dir/'name_alias_audit.jsonl',[aliases_audit[k] for k in sorted(aliases_audit)])
    print(json.dumps({'records':len(evidence[2]),'accepted':sum(r['label_status']=='accepted' for r in evidence[2]),
                     'status':dict(Counter(r['label_status'] for r in evidence[2])),
                     'validation':read_json(args.output_dir/'validation.json')['support'] if (args.output_dir/'validation.json').exists() else None}))


def proxy_support(records,selected):
    rows=[r for r in records if r['school'] in selected and r['evidence'] and r['evidence']['season_minus_postseason_gp'] is not None]
    gp=lambda r:r['evidence']['season_minus_postseason_gp']
    return {'total':len(rows),'gp_1_to_3':sum(1<=gp(r)<=3 for r in rows),'gp_at_least_12':sum(gp(r)>=12 for r in rows),
            'no_label_production':sum(not any(all(u['observed_mask']) for u in r['uses']) for r in rows),
            'postseason_team':sum(bool(r['excluded_postseason_game_ids']) for r in rows)}


def select_validation(config_path,top_up=False):
    config,args=checked(config_path)
    summaries=labels.read_jsonl(args.output_dir/'school_seasons.jsonl')
    available={r['school'] for r in summaries if r['status']=='horizon_accepted'}
    order=labels.read_jsonl(args.inventory_dir/'validation_order.jsonl')
    ordered=[r for r in order if r['school'] in available]
    path=args.output_dir/'validation_sample.jsonl'
    if path.exists() and not top_up:
        raise FileExistsError('Initial validation sample is already frozen')
    if top_up and not path.exists():
        raise ValueError('Initial sample is required before top-up')
    selected=labels.read_jsonl(path) if path.exists() else []
    selected_names={r['school'] for r in selected}
    records=labels.read_jsonl(args.output_dir/'labels.jsonl')
    minimum=read_json(labels.ACCEPTANCE)['validation']['minimum_player_records']
    if not top_up:
        for postseason in (False,True):
            group=[r for r in ordered if r['postseason_team']==postseason][:5]
            if len(group)<5:raise ValueError('Fewer than5eligible school/seasons in validation stratum')
            selected.extend(group)
        selected_names={r['school'] for r in selected}
    elif read_json(args.output_dir/'validation.json')['support_met']:
        raise ValueError('Validation support is already met; no data-driven sample expansion permitted')
    added=[]
    for row in ordered:
        counts=proxy_support(records,selected_names)
        if (not top_up or added) and all(counts[k]>=v for k,v in minimum.items()):break
        if row['school'] in selected_names:continue
        selected.append(row);selected_names.add(row['school']);added.append(row['school'])
    if not all(proxy_support(records,selected_names)[k]>=v for k,v in minimum.items()):
        raise ValueError('Available school/seasons cannot meet frozen validation support minima')
    history=args.output_dir/'validation_selection.json'
    rounds=read_json(history) if history.exists() else []
    round_index=len(rounds)
    shutil.copy2(args.output_dir/'school_seasons.jsonl',args.output_dir/f'selection_horizons_round{round_index}.jsonl')
    shutil.copy2(args.output_dir/'labels.jsonl',args.output_dir/f'selection_labels_round{round_index}.jsonl')
    if top_up:
        shutil.copy2(args.output_dir/'validation.json',args.output_dir/f'selection_prior_validation_round{round_index}.json')
    rounds.append({'round':round_index,'eligible_order':ordered,
                   'horizons_sha256':labels.digest(args.output_dir/f'selection_horizons_round{round_index}.jsonl'),
                   'basis_labels_sha256':labels.digest(args.output_dir/f'selection_labels_round{round_index}.jsonl'),
                   'prior_validation_sha256':labels.digest(args.output_dir/f'selection_prior_validation_round{round_index}.json') if top_up else None,
                   'selected':selected,'added_topups':added,'method':'frozen hash order; accepted horizons; initial5perpostseason stratum, append-only support topups',
                   'expected_season_tier_support':proxy_support(records,selected_names),'model_errors_inspected':False})
    labels.write_jsonl(args.output_dir/f'validation_sample_round{len(rounds)-1}.jsonl',selected)
    labels.write_jsonl(path,selected)
    write_json(history,rounds)
    print(json.dumps({'sample_schools':len(selected),'added':added,'expected_support':proxy_support(records,selected_names)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','collect','build','select-validation','top-up'))
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--stage',choices=('seasons','postseason','game_level'),default='seasons')
    parser.add_argument('--retry-errors',action='store_true')
    args=parser.parse_args()
    if args.command=='collect':collect(args.config,args.stage,args.retry_errors)
    elif args.command=='select-validation':select_validation(args.config)
    elif args.command=='top-up':select_validation(args.config,True)
    else:{'prepare':prepare,'build':build}[args.command](args.config)


if __name__=='__main__':main()
