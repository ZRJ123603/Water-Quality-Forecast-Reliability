"""Small meaningful acceptance checks; no official 2024 TEST prediction or analysis."""
import ast,hashlib,json,os,pathlib,subprocess,sys,tempfile,time,unittest
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
ROOT=pathlib.Path(__file__).resolve().parents[1]

class RepositoryTests(unittest.TestCase):
    def test_01_real_data_schema_and_stored_counts(self):
        record=json.loads((ROOT/'configs/compact_reproduction/data_selection.json').read_text('utf-8'))
        self.assertEqual(record['selected_sites'],192)
        self.assertEqual(len(pd.read_csv(ROOT/'data/cohort_definitions/selected_stations.csv')),192)
        counts={}
        for item in record['files']:
            p=ROOT/item['file'];pf=pq.ParquetFile(p)
            self.assertEqual(p.stat().st_size,item['bytes']);self.assertEqual(pf.metadata.num_rows,item['rows'])
            self.assertEqual(pf.schema_arrow.names,item['columns']);counts[item['source_group']]=counts.get(item['source_group'],0)+pf.metadata.num_rows
            if item['source_group']=='panel':
                for variable in ['water_temperature','ph','dissolved_oxygen','conductivity','turbidity','permanganate_index','ammonia_nitrogen','total_phosphorus','total_nitrogen']:
                    self.assertTrue(pa.types.is_float64(pf.schema_arrow.field(variable+'__value').type))
            # Actually decode a real batch, beyond a syntax-only check.
            batch=next(pf.iter_batches(batch_size=2),None)
            if pf.metadata.num_rows:self.assertIsNotNone(batch)
        self.assertEqual(counts['panel'],1252075);self.assertEqual(counts['train'],188094);self.assertEqual(counts['validation'],346108);self.assertEqual(counts['test'],304492)

    def test_02_syntax_configuration_and_paper_protocol(self):
        for p in ROOT.rglob('*.py'):
            if '.build' not in p.parts:ast.parse(p.read_text('utf-8-sig'),filename=str(p))
        for p in ROOT.rglob('*.json'):
            if '.build' not in p.parts:json.loads(p.read_text('utf-8-sig'))
        paper=json.loads((ROOT/'configs/paper_protocol/grud_frozen_config.json').read_text('utf-8'))
        self.assertEqual(paper['formal_seed_policy'],[2026,2027,2028]);self.assertEqual(paper['model_config']['hidden_size'],64)
        compact=json.loads((ROOT/'configs/compact_reproduction/default.json').read_text('utf-8'))
        self.assertEqual(compact['default_dataset'],'china');self.assertEqual(compact['default_split'],'validation')

    def test_03_scientific_source_and_reference_integrity(self):
        index=json.loads((ROOT/'configs/paper_protocol/source_index.json').read_text('utf-8'))
        for item in index:
            p=ROOT/'src/scientific'/item['name'];self.assertTrue(p.is_file());self.assertTrue(item['scientific_definition_AST_matches_phase1'])
            if 'package_sha256' in item:
                with self.subTest(path=str(p)):
                    with p.open('rb') as h:actual=hashlib.file_digest(h,'sha256').hexdigest()
                    expected=item['package_sha256']
                    self.assertEqual(actual,expected,f'SHA256 mismatch: {p}\nexpected SHA256: {expected}\nactual SHA256: {actual}')
        self.assertEqual(len(list((ROOT/'supplementary_data').glob('Supplementary_Data_S*.xlsx'))),14)
        native=json.loads((ROOT/'tests/input_reconstruction_equivalence.json').read_text('utf-8'))
        self.assertEqual(native['status'],'PASS')
        self.assertTrue(all(x['max_abs_difference']==0 for x in native['arrays'].values()))

    def test_04_scope_and_file_size(self):
        files=[]
        for directory,subdirectories,filenames in os.walk(ROOT):
            if pathlib.Path(directory)==ROOT:
                # Preserve the existing build-helper exclusion; Git internals and
                # ignored run outputs are not published repository content.
                subdirectories[:]=[name for name in subdirectories if name not in {'.build','.git','runs'}]
            files.extend(pathlib.Path(directory)/name for name in filenames)
        self.assertLess(sum(p.stat().st_size for p in files),1_000_000_000)
        self.assertTrue(all(p.stat().st_size<100*1024*1024 for p in files))
        self.assertFalse(any(p.suffix.lower() in ['.rar','.7z','.zip','.dat'] for p in files))
        self.assertFalse(any('figure_generation' in p.parts for p in files))

    def test_05_actual_china_core_all_model_families(self):
        out=ROOT/'runs'/('unit_core_'+str(time.time_ns()))
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONIOENCODING='utf-8',EMS_FULL_PROJECT_ROOT=str(ROOT/'unavailable_external_root'))
        result=subprocess.run([sys.executable,str(ROOT/'scripts/core_experiments/run_core_reproduction.py'),'--station-count','2','--samples-per-station','4','--output-dir',str(out)],cwd=tempfile.gettempdir(),env=env,capture_output=True,text=True,encoding='utf-8',timeout=180)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
        report=json.loads((out/'run_summary.json').read_text('utf-8'))
        self.assertTrue(report['success']);self.assertFalse(report['test_2024_evaluated']);self.assertEqual(report['samples'],8)
        self.assertEqual(len(report['models_passed']),11)
        self.assertTrue(all(x['finite'] and x['shape']==[8,15] for x in report['models_passed']))
        self.assertEqual(report['stages']['zero_duration_input_equivalence'],'PASS')
        metrics=pd.read_csv(out/'model_task_metrics.csv');self.assertTrue(np.isfinite(metrics.scaled_rmse).all())
        self.assertEqual(set(metrics.scenario),{'nominal','all_channel_outage_24h','DO_selective_24h','DO_recovery_24h_plus8h'})
        self.assertEqual(report['stages']['compact_station_inference']['max_t'],'PASS')

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RepositoryTests))
    (ROOT/'tests/validation_results.json').write_text(json.dumps({'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'successful':result.wasSuccessful(),'scope':'Real packaged China data, all model families, all three compact operators; no official TEST recalculation'},indent=2)+'\n',encoding='utf-8',newline='\n')
    sys.exit(not result.wasSuccessful())
