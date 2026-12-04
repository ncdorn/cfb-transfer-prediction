import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_2025_outcomes as audit


def record(school,gp=12,observed=True):
    return {'school':school,'season':2025,'evidence':{'season_minus_postseason_gp':gp},
            'uses':[{'observed_mask':[observed,observed]}],'excluded_postseason_game_ids':[1]}


class OutcomeAuditTests(unittest.TestCase):
    def test_production_uses_exact_school_id_and_category_without_zero_fill(self):
        stats={'receiving':[{'playerId':'1','team':'A','statType':'REC','stat':'3'},
                            {'playerId':'1','team':'B','statType':'YDS','stat':'200'},
                            {'playerId':'2','team':'A','statType':'YDS','stat':'500'}]}
        self.assertEqual(audit.production(stats,'1','A','WR'),[3.,None])
        self.assertEqual(audit.production(stats,'missing','A','TE'),[None,None])

    def test_proxy_support_never_counts_unknown_as_zero(self):
        rows=[record('A',12),record('A',2,False),record('B',0,False),record('A',None)]
        counts=audit.proxy_support(rows,{'A'})
        self.assertEqual(counts,{'total':2,'gp_1_to_3':1,'gp_at_least_12':1,'no_label_production':1,'postseason_team':2})

    def test_rejected_composite_rule_never_invents_an_identity(self):
        for raw in ('SHELTON,JR.,TERRANCE|SHELTON,TERRANCE','BROUSSARD,HARVEY|BROUSSARD III,HARVEY'):
            last,first=('Shelton','Terrance') if raw.startswith('SHELTON') else ('Broussard','Harvey')
            official={'players':[{'name':raw,'uniform':'1'}],'totals':[]}
            inventory=[{'player_id':'1','original_names':[f'{first} {last}']}]
            roster=[{'id':1,'firstName':first,'lastName':last}]
            result,checks=audit.normalize_supported(official,inventory,roster)
            self.assertEqual(result,official)
            self.assertEqual(checks[0]['action'],'unsupported_composite_identity_unknown')
            self.assertIsNone(checks[0]['normalized_name'])

    def test_temporal_scope_is_2025_only(self):
        args=audit.args_for({'root':'a','official_raw':'b'})
        self.assertEqual(args.seasons,[2025])
        self.assertFalse(args.include_reported)

    def test_changed_pinned_evidence_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';path.write_text('original')
            config=Path(tmp)/'config.json';config.write_text(json.dumps({'pinned_inputs':{str(path):audit.labels.digest(path)}}))
            audit.load_config(config)
            path.write_text('changed')
            with self.assertRaises(ValueError):audit.load_config(config)

    def test_selection_is_stratified_append_only_and_refuses_unneeded_topup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inventory=root/'inventory';evidence=root/'evidence';inventory.mkdir();evidence.mkdir()
            args=argparse.Namespace(inventory_dir=inventory,output_dir=evidence)
            order=[{'school':f'S{i}','season':2025,'postseason_team':bool(i%2),'hash':str(i)} for i in range(14)]
            audit.labels.write_jsonl(inventory/'validation_order.jsonl',order)
            audit.labels.write_jsonl(evidence/'school_seasons.jsonl',[{**r,'status':'horizon_accepted'} for r in order])
            audit.labels.write_jsonl(evidence/'labels.jsonl',[record(r['school'],12) for r in order])
            acceptance={'validation':{'minimum_player_records':{'total':10,'gp_at_least_12':10}}}
            with patch.object(audit,'checked',return_value=({},args)),patch.object(audit,'read_json',wraps=audit.read_json) as reader:
                # Keep only the file-reading acceptance contract synthetic.
                def read(path):
                    return acceptance if Path(path)==audit.labels.ACCEPTANCE else json.loads(Path(path).read_text())
                reader.side_effect=read
                audit.select_validation(Path('unused'))
                first=audit.labels.read_jsonl(evidence/'validation_sample.jsonl')
                self.assertEqual(len(first),10)
                self.assertEqual(sum(r['postseason_team'] for r in first),5)
                with self.assertRaises(FileExistsError):audit.select_validation(Path('unused'))
                audit.write_json(evidence/'validation.json',{'support_met':False})
                audit.select_validation(Path('unused'),top_up=True)
                second=audit.labels.read_jsonl(evidence/'validation_sample.jsonl')
                self.assertEqual(second[:10],first)
                self.assertEqual(len(second),11)
                audit.write_json(evidence/'validation.json',{'support_met':True})
                with self.assertRaises(ValueError):audit.select_validation(Path('unused'),top_up=True)

    def test_insufficient_stratum_fails_without_writing_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);p.joinpath('i').mkdir();p.joinpath('e').mkdir()
            args=argparse.Namespace(inventory_dir=p/'i',output_dir=p/'e')
            rows=[{'school':str(i),'season':2025,'postseason_team':False} for i in range(5)]
            audit.labels.write_jsonl(args.inventory_dir/'validation_order.jsonl',rows)
            audit.labels.write_jsonl(args.output_dir/'school_seasons.jsonl',[{**r,'status':'horizon_accepted'} for r in rows])
            audit.labels.write_jsonl(args.output_dir/'labels.jsonl',[])
            with patch.object(audit,'checked',return_value=({},args)):
                with self.assertRaises(ValueError):audit.select_validation(Path('unused'))
            self.assertFalse((args.output_dir/'validation_sample.jsonl').exists())



class PublicationTests(unittest.TestCase):
    def test_publish_fails_on_any_gate_before_reading_independent_review(self):
        import publish_2025_outcomes as publication
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config={'root':str(root)}
            audit.write_json(root/'audit_summary.json',{'gates':{'validation_support_met':False},'waivers':[]})
            with patch.object(audit,'checked',return_value=(config,argparse.Namespace())):
                with self.assertRaisesRegex(ValueError,'gates'):publication.publish(Path('unused'))
            self.assertFalse((root/'accepted_outcome_audit.json').exists())

    def test_validation_sample_cannot_be_removed_or_reordered(self):
        import publish_2025_outcomes as publication
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'i').mkdir();(root/'e').mkdir()
            args=argparse.Namespace(inventory_dir=root/'i',output_dir=root/'e')
            order=[{'school':str(i),'season':2025,'postseason_team':bool(i%2),'hash':str(i)} for i in range(12)]
            audit.labels.write_jsonl(args.inventory_dir/'validation_order.jsonl',order)
            audit.labels.write_jsonl(args.output_dir/'school_seasons.jsonl',[{**r,'status':'horizon_accepted'} for r in order])
            audit.labels.write_jsonl(args.output_dir/'labels.jsonl',[record(r['school']) for r in order])
            def read(path):
                return {'validation':{'minimum_player_records':{'total':10}}} if Path(path)==audit.labels.ACCEPTANCE else json.loads(Path(path).read_text())
            with patch.object(audit,'checked',return_value=({},args)),patch.object(audit,'read_json',side_effect=read):
                audit.select_validation(Path('unused'))
                selected=audit.labels.read_jsonl(args.output_dir/'validation_sample.jsonl')
                self.assertEqual(publication.sample_audit(args),selected)
                audit.labels.write_jsonl(args.output_dir/'validation_sample.jsonl',list(reversed(selected)))
                with self.assertRaises(ValueError):publication.sample_audit(args)

    def test_accepted_participation_rejects_disabled_tiers_and_invalid_gp(self):
        import publish_2025_outcomes as publication
        record={'player_id':'1','school':'A','season':2025,'label_status':'accepted','games_played':2,
                'accepted_game_ids':[1,2],'excluded_postseason_game_ids':[],
                'verification_tier':'game_level','identity':{'method':'exact_normalized_name'},
                'evidence':{'game_level_gp':2,'season_minus_postseason_gp':2},'numerator_check':[],
                'numerator_disagreement':None}
        summaries={('A',2025):{'status':'horizon_accepted','season_table_horizon_verified':True}}
        publication.validate_participation([record],summaries)
        for changes in ({'games_played':15},{'verification_tier':'statcrew_game_level'},
                        {'games_played':0,'verification_tier':'season_no_postseason'}):
            with self.assertRaises(ValueError):publication.validate_participation([{**record,**changes}],summaries)

    def test_known_game_season_disagreement_never_remains_accepted(self):
        import publish_2025_outcomes as publication
        record={'player_id':'1','school':'A','season':2025,'label_status':'accepted','games_played':2,
                'accepted_game_ids':[1,2,3],'excluded_postseason_game_ids':[],
                'verification_tier':'game_level','identity':{'method':'exact_normalized_name'},
                'evidence':{'game_level_gp':2,'season_minus_postseason_gp':3},'numerator_check':[],
                'numerator_disagreement':None}
        with self.assertRaisesRegex(ValueError,'disagreement'):
            publication.validate_participation([record],{('A',2025):{'status':'horizon_accepted','season_table_horizon_verified':True}})

    def test_raw_body_hash_mismatch_blocks_audit(self):
        import gzip
        import publish_2025_outcomes as publication
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);domain=root/'official.edu';domain.mkdir()
            audit.write_json(domain/'page.json',{'url':'https://official.edu/page','http_status':200,'sha256':'wrong'})
            (domain/'page.html.gz').write_bytes(gzip.compress(b'not the claimed body'))
            with self.assertRaises(ValueError):publication.raw_manifest(root)


if __name__=='__main__':unittest.main()
