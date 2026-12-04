"""Audit and publish a hash-bound outcome-only bundle; never reads model predictions or errors."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import audit_2025_outcomes as audit
import build_rate_dataset as dataset
import participation_report as reporting


def validate_participation(records,summaries):
    dataset.label_index(records,14)
    for r in records:
        if r['label_status']!='accepted':continue
        summary=summaries[r['school'],r['season']]
        if summary['status']!='horizon_accepted' or r['season']!=2025 or not r['identity'] or not r['evidence']:
            raise ValueError('Accepted label lacks audited identity/horizon/evidence')
        if r['verification_tier'] not in ('game_level','season_no_postseason','season_minus_verified_postseason'):
            raise ValueError('Disabled or unknown source tier accepted')
        identity=r['identity']
        if identity['method']=='surname_initial_requires_corroboration' and not (
                identity['jersey_corroborates'] or identity['numerator_corroborates']):
            raise ValueError('Initial-only identity lacks corroboration')
        for check in r['numerator_check'] or []:
            if check['agrees'] is False and not (r['numerator_disagreement'] and r['numerator_disagreement']['accepted']
                    and r['numerator_disagreement']['max_relative']<=0.15
                    and identity['method'] in ('exact_normalized_name','suffix_stripped_name')):
                raise ValueError('Accepted contradictory numerator')
        evidence=r['evidence']
        if (evidence['game_level_gp'] is not None and summary['season_table_horizon_verified']
                and evidence['season_minus_postseason_gp'] is not None
                and evidence['game_level_gp']!=evidence['season_minus_postseason_gp']):
            raise ValueError('Known season/game disagreement remained accepted')
        if r['games_played']==0 and (r['verification_tier']!='game_level' or evidence['game_level_gp']!=0):
            raise ValueError('Zero GP lacks complete game-level evidence')


def outcome_rows(source,records):
    index=dataset.label_index(records,14)
    rows=[]
    for row in source:
        derived=dataset.outcome(row,index,set())
        rows.append({'example_id':row['example_id'],'targets':derived['rates']+[derived['games_played']],
                     'target_mask':derived['rate_mask']+[derived['games_mask']], 'totals':derived['totals'],
                     'totals_mask':derived['totals_mask'],'numerator_disagreement':derived['numerator_disagreement'],
                     'verification_tier':derived['games_tier']})
    if len(rows)!=592 or len({r['example_id'] for r in rows})!=592:
        raise ValueError('Outcome bundle must contain all592 IDs exactly once')
    return rows


def review_disagreements(records,validation):
    discrepancies=[]
    for r in records:
        e=r['evidence']
        if not e or e['game_level_gp'] is None or e['season_minus_postseason_gp'] is None:continue
        if e['game_level_gp']==e['season_minus_postseason_gp']:continue
        if r['label_status']=='accepted':raise ValueError('Discrepant participation accepted')
        discrepancies.append({'player_id':r['player_id'],'school':r['school'],'season':2025,'identity':r['identity'],
            'status':r['label_status'],'season_gp':e['season_minus_postseason_gp'],'game_gp':e['game_level_gp'],
            'appearances':e['game_level_appearances'],'postseason':e['postseason_appearances'],
            'known_cause_class':'official season/game participation discrepancy; identity/horizon and per-game entries require independent review',
            'action':'GP unknown under unchanged acceptance rules'})
    return {'validation_disagreements':validation['disagreements'],'all_inventory_disagreements':discrepancies,
            'systematic_rule':'Every matched player in all130candidate schools checked; all known tier disagreements withheld, not only sampled rows.',
            'accepted_discrepancies':0}


def sample_audit(args):
    rounds=audit.read_json(args.output_dir/'validation_selection.json')
    if not rounds:raise ValueError('Missing validation selection')
    previous=[]
    order=audit.labels.read_jsonl(args.inventory_dir/'validation_order.jsonl')
    minimum=audit.read_json(audit.labels.ACCEPTANCE)['validation']['minimum_player_records']
    for i,round_ in enumerate(rounds):
        if round_['round']!=i or round_['model_errors_inspected'] is not False or round_['selected'][:len(previous)]!=previous:
            raise ValueError('Validation sample was reselected or reduced')
        frozen=audit.labels.read_jsonl(args.output_dir/f'validation_sample_round{i}.jsonl')
        if frozen!=round_['selected']:raise ValueError('Frozen validation round changed')
        horizons=args.output_dir/f'selection_horizons_round{i}.jsonl'
        basis=args.output_dir/f'selection_labels_round{i}.jsonl'
        if audit.labels.digest(horizons)!=round_['horizons_sha256'] or audit.labels.digest(basis)!=round_['basis_labels_sha256']:
            raise ValueError('Validation selection basis changed')
        available={r['school'] for r in audit.labels.read_jsonl(horizons) if r['status']=='horizon_accepted'}
        eligible=[r for r in order if r['school'] in available]
        if eligible!=round_['eligible_order']:
            raise ValueError('Eligible validation order differs from frozen hash order')
        initial=previous
        if not i:
            initial=[r for postseason in (False,True) for r in [x for x in eligible if x['postseason_team']==postseason][:5]]
        else:
            prior=args.output_dir/f'selection_prior_validation_round{i}.json'
            if audit.labels.digest(prior)!=round_['prior_validation_sha256'] or audit.read_json(prior)['support_met'] is not False:
                raise ValueError('Topup lacks a frozen failed-support trigger')
        if frozen[:len(initial)]!=initial:
            raise ValueError('Initial sample or prior prefix differs from frozen order')
        additions=frozen[len(initial):]
        remaining=[r for r in eligible if r['school'] not in {x['school'] for x in initial}]
        if additions!=remaining[:len(additions)] or (i and not additions):
            raise ValueError('Validation topups skipped frozen hash order')
        basis_rows=audit.labels.read_jsonl(basis)
        counts=audit.proxy_support(basis_rows,{r['school'] for r in frozen})
        if any(counts[k]<v for k,v in minimum.items()):
            raise ValueError('Chosen validation sample lacks expected support')
        if len(additions)>(1 if i else 0):
            before=audit.proxy_support(basis_rows,{r['school'] for r in frozen[:-1]})
            if all(before[k]>=v for k,v in minimum.items()):
                raise ValueError('Validation sample expanded after expected support was met')
        previous=frozen
    current=audit.labels.read_jsonl(args.output_dir/'validation_sample.jsonl')
    if current!=previous:raise ValueError('Current sample differs from frozen append-only rounds')
    initial=rounds[0]['selected'][:10]
    if len(initial)!=10 or sum(r['postseason_team'] for r in initial)!=5:
        raise ValueError('Initial sample requires5perpostseason stratum')
    return current


def raw_manifest(raw_dir):
    result={}
    for path in sorted(raw_dir.glob('*/*.json')):
        meta=audit.read_json(path)
        body=path.with_suffix('.html.gz')
        entry={'metadata_sha256':audit.labels.digest(path),'url':meta['url'],'http_status':meta.get('http_status')}
        if body.exists():
            sha=hashlib.sha256(gzip.decompress(body.read_bytes())).hexdigest()
            if sha!=meta['sha256']:raise ValueError(f'Raw official response changed: {path}')
            entry.update(body_sha256=audit.labels.digest(body),decoded_body_sha256=sha)
        elif meta.get('http_status')==200:raise ValueError('HTTP200 response has no saved body')
        result[str(path)]=entry
    return result


def audit_bundle(config_path):
    config,args=audit.checked(config_path)
    final=audit.read_json('config/regular_season_rates_final_v2.json')
    records=audit.labels.read_jsonl(args.output_dir/'labels.jsonl')
    summaries={(r['school'],r['season']):r for r in audit.labels.read_jsonl(args.output_dir/'school_seasons.jsonl')}
    selected=sample_audit(args)
    sampled={(r['school'],r['season']) for r in selected}
    acceptance=audit.read_json(audit.labels.ACCEPTANCE)
    validation=reporting.validation_report(records,sampled,acceptance)
    if validation!=audit.read_json(args.output_dir/'validation.json'):
        raise ValueError('Saved validation differs from independent recomputation')
    validate_participation(records,summaries)
    source=audit.labels.read_jsonl(args.inventory_dir/'candidate_outcomes.jsonl')
    rows=outcome_rows(source,records)
    zero=audit.labels.read_jsonl(args.output_dir/'zero_gp_audit.jsonl')
    zero_keys={(r['player_id'],r['school'],r['season']) for r in zero}
    expected={(r['player_id'],r['school'],r['season']) for r in records if r['label_status']=='accepted' and r['games_played']==0}
    if zero_keys!=expected or len(zero)!=len(expected):raise ValueError('Incomplete or duplicate zeroGP audit')
    discrepancies=review_disagreements(records,validation)
    audit.write_json(args.output_dir/'discrepancy_audit.json',discrepancies)
    raw=raw_manifest(args.raw_dir)
    audit.write_json(args.output_dir/'official_raw_manifest.json',raw)
    raw_paths={path:entry['metadata_sha256'] for path,entry in raw.items()}
    raw_paths.update({str(Path(path).with_suffix('.html.gz')):entry['body_sha256']
                      for path,entry in raw.items() if 'body_sha256' in entry})
    attempts=audit.read_json(args.output_dir/'collection.json')
    if (not {'seasons','postseason','game_level'}.issubset({a['stage'] for a in attempts})
            or any(a['status']!='complete' for a in attempts)):
        raise ValueError('Required collection stages incomplete')
    output=Path(config['root'])/'outcomes.jsonl'
    audit.labels.write_jsonl(output,rows)
    # The assertion-only join checks exact candidate IDs, label arithmetic/masks and disabled tiers; no model output is read.
    from run_rates_final_v2 import join_outcomes
    inputs=audit.labels.read_jsonl(Path(config['reserved_input_dir'])/'flat.jsonl')
    joined=join_outcomes(inputs,rows)
    final_dir=Path('outputs/regular_season_rates/finalization/stage5_2026_12_02/refit')
    evaluation_started=(final_dir/'evaluation_started.json').exists()
    gates={'rules_frozen_before_test_errors':not evaluation_started,
           'horizon_and_identity_audited':True,
           'validation_support_met':validation['support_met'],'validation_agreement_met':validation['agreement_met'],
           'zero_gp_audit_passed':zero_keys==expected,
           'statcrew_disabled':not any(r['verification_tier']=='statcrew_game_level' for r in records if r['label_status']=='accepted'),
           'numerators_audited':True}
    if set(gates)!=set(final['required_outcome_gates']):raise ValueError('Outcome gate names differ from frozen protocol')
    result={'gates':gates,'waivers':[], 'labels_sha256':audit.labels.digest(output),
            'config_sha256':audit.labels.digest(config_path),'protocol_sha256':audit.labels.digest('config/regular_season_rates_final_v2.json'),
            'audit_scripts_sha256':{str(p):audit.labels.digest(p) for p in [Path(__file__),Path(audit.__file__)]},
            'validation':validation,'candidate_coverage':{'rows':len(rows),'gp_labels':sum(r['target_mask'][2] for r in rows),
            'rate_pairs':sum(all(r['target_mask'][:2]) for r in rows),'zero_gp':sum(r['targets'][2]==0 for r in rows),
            'by_position':{p:{'candidates':sum(r['position']==p for r in joined),
                'rate_pairs':sum(r['position']==p and all(r['target_mask'][:2]) for r in joined)} for p in ('QB','RB','WR','TE')}},
            'all_inventory_discrepancies':len(discrepancies['all_inventory_disagreements']),
            'accepted_zero_gp_audits':len(zero),'outcomes_used_for_model_selection':False,'test_errors_inspected':False,
            'files_sha256':{**raw_paths,**{str(p):audit.labels.digest(p) for p in sorted(args.output_dir.glob('*')) if p.is_file()}}}
    audit.write_json(Path(config['root'])/'audit_summary.json',result)
    print(json.dumps({k:result[k] for k in ('gates','candidate_coverage','all_inventory_discrepancies','accepted_zero_gp_audits')},indent=2))
    return result


def publish(config_path):
    config,args=audit.checked(config_path)
    root=Path(config['root']);summary=audit.read_json(root/'audit_summary.json')
    if not all(v is True for v in summary['gates'].values()) or summary['waivers']:
        raise ValueError('All frozen outcome gates must pass; no waivers allowed')
    if any(c['rate_pairs']==0 for c in summary['candidate_coverage']['by_position'].values()):
        raise ValueError('Primary rate score requires all four positions')
    review=audit.read_json(root/'independent_review.json')
    if review['status']!='approved' or review['audit_summary_sha256']!=audit.labels.digest(root/'audit_summary.json'):
        raise ValueError('Independent source/discrepancy review is missing or stale')
    if review['model_errors_inspected'] is not False:
        raise ValueError('Audit review cannot use model errors')
    for path,expected in {**summary['files_sha256'],**summary['audit_scripts_sha256']}.items():
        if audit.labels.digest(path)!=expected:raise ValueError(f'Audited evidence changed: {path}')
    outcome=root/'outcomes.jsonl'
    if audit.labels.digest(outcome)!=summary['labels_sha256']:raise ValueError('Outcome-only bundle changed after audit')
    processing=audit.read_json(root/'processing_history.json')
    for path,expected in processing['files_sha256'].items():
        if audit.labels.digest(path)!=expected:raise ValueError(f'Processing history changed: {path}')
    evidence={**summary['files_sha256'],**summary['audit_scripts_sha256'],**processing['files_sha256'],
              **{str(p):audit.labels.digest(p) for p in (root/'processing_history.json',root/'prerequisites.json')} ,
              **{str(p):audit.labels.digest(p) for p in (root/'audit_summary.json',root/'independent_review.json',args.inventory_dir/'manifest.json',config_path)}}
    manifest={'protocol_sha256':summary['protocol_sha256'],'acceptance_sha256':audit.labels.digest(audit.labels.ACCEPTANCE),
              'gates':summary['gates'],'waivers':[],'outcomes_used_for_model_selection':False,
              'evidence_sha256':evidence,'labels_path':str(outcome),'labels_sha256':summary['labels_sha256']}
    path=root/'accepted_outcome_audit.json'
    with path.open('x') as stream:json.dump(manifest,stream,indent=2);stream.write('\n')
    print(json.dumps({'accepted_audit':str(path),'sha256':audit.labels.digest(path),'labels_sha256':summary['labels_sha256']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit','publish'))
    parser.add_argument('--config',type=Path,default=audit.CONFIG)
    args=parser.parse_args()
    (audit_bundle if args.command=='audit' else publish)(args.config)
