import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from threadpoolctl import threadpool_limits
from src.experiments import PAPER
from src.protocol import acquire, metric, class_scores

class Protocol(unittest.TestCase):
    def test_routes(self):
        rng=np.random.RandomState(4)
        h=rng.randn(130,6)
        p=rng.dirichlet(np.ones(5),130)
        self.assertEqual(len(PAPER),33)
        first=None
        with threadpool_limits(limits=1), redirect_stdout(StringIO()):
            for spec in PAPER.values():
                with self.subTest(spec=spec.key):
                    pool=list(range(130))
                    labeled=[]
                    for t in range(10):
                        calls=[]
                        def encode(ids,kind):
                            calls.append((list(ids),kind))
                            return (np.log(p[ids]) if kind=='sequence' else p[ids]), h[ids]
                        old=pool.copy()
                        chosen,pool,info=acquire(spec.method,pool,labeled,t,0,10,encode)
                        if t==0:
                            if first is None:
                                first=chosen
                            self.assertEqual(chosen,first)
                        elif spec.method=='cfp_al_adapted':
                            self.assertEqual(calls,[(old,'sequence'),(labeled,'sequence')])
                        elif spec.method=='random':
                            self.assertFalse(calls)
                        labeled.extend(chosen)
                        self.assertEqual(len(set(labeled)),10*(t+1))
                        self.assertTrue(set(labeled).isdisjoint(pool))
    def test_parser(self):
        self.assertEqual(metric('MPQA-I',['low'],['!medium-high!']),1.)
        self.assertAlmostEqual(metric('MPQA-T',['agreement argue'],['agreement']),2/3)
    def test_extraction(self):
        scores=class_scores([np.array([[1,1],[2,1]])]*2,
            np.array([[0,3,1],[0,7,3]]),[3,4])
        np.testing.assert_allclose(scores,[[.5,.5],[0,0]])

    def test_cfp_diagnostics_are_json_serialisable(self):
        """Per-round result and checkpoint payloads must survive JSON writing."""
        from src.training import _json_default

        rng = np.random.RandomState(7)
        n = 40
        h = rng.randn(n, 6)
        p = rng.dirichlet(np.ones(5), n)
        pool = list(range(n))
        labeled = []
        with threadpool_limits(limits=1), redirect_stdout(StringIO()):
            for t in range(2):
                def encode(ids, kind):
                    return (np.log(p[ids]) if kind == 'sequence' else p[ids]), h[ids]
                before = len(pool)
                chosen, pool, info = acquire(
                    'cfp_al_adapted', pool, labeled, t, 0, 10, encode)
                labeled.extend(chosen)
                if t == 0:
                    self.assertEqual(info, {})
                    continue
                self.assertEqual(info['kind'], 'cfp')
                row = dict(eval_main_metric=0.5, budget=len(labeled),
                           query_ids=chosen, **info)
                result = json.loads(json.dumps(dict(predictions=['a'], **row),
                                               default=_json_default))
                self.assertEqual(result['budget'], 20)
                self.assertEqual(len(result['combined']), before)
                checkpoint = json.loads(json.dumps(
                    dict(INIT_FOLDS_TEST_LOG=[[row]], seed_ids=[0]),
                    indent=2, default=_json_default))
                self.assertEqual(checkpoint['INIT_FOLDS_TEST_LOG'][0][0]['kind'], 'cfp')

    def test_same_pool_replay(self):
        from src.methods.rasa_sampler import replay
        group=np.array([0,0,0,0,1,1,1])
        x=np.array([-.8,.5,1.,-.7,9.,10.,11.])
        r=1-np.abs(x-np.array([x[group==g].mean() for g in group]))
        e=np.array([.6,.4,.2,.2,0,.2,.2])
        valid=e>0
        for a in (.25,.30,.35,.40,.45,.50,.55):
            trace=replay(group,r,e,valid,a,2)
            self.assertEqual(trace['valid_pair_changes'],int(a in (.4,.45)))
            self.assertEqual(trace['zero_changes'],trace['valid_pair_changes'])

    def test_notebooks_are_self_contained(self):
        """Each notebook embeds its own sampling and training loop (not a launcher)."""
        import ast
        import json
        from pathlib import Path

        def clean(src):
            out=[]
            for line in src.split('\n'):
                st=line.lstrip()
                if st.startswith(('%','!','?')):
                    indent=line[:len(line)-len(st)]
                    out.append(indent+'pass')
                else:
                    out.append(line)
            return '\n'.join(out)

        root=Path(__file__).resolve().parents[1]
        files=sorted((root/'notebooks').glob('*.ipynb'))
        self.assertEqual(len(files),21)
        for p in files:
            spec=json.loads(p.read_text(encoding='utf8'))
            code='\n'.join(''.join(c['source']) for c in spec['cells']
                           if c['cell_type']=='code')
            self.assertGreater(len(spec['cells']),50,p.name)
            # Self-contained: sampling rule and a training loop are inlined.
            self.assertIn('def sample(',code,p.name)
            self.assertIn('Seq2SeqTrainer',code,p.name)
            for c in spec['cells']:
                if c['cell_type']=='code':
                    ast.parse(clean(''.join(c['source'])),filename=str(p))

    def test_batch_keys(self):
        import csv
        from pathlib import Path
        from scripts.run_variant import build_params
        source=Path(__file__).resolve().parents[1]/'docs'/'budget_means.csv'
        with source.open(encoding='utf-8-sig') as f:
            self.assertEqual({row['experiment'] for row in csv.DictReader(f)},set(PAPER))
        names=set()
        for spec in PAPER.values():
            params=build_params(spec,spec.dataset,'full',5)
            name=params['EXPERIMENT_NAME']
            self.assertIn(name+'_checkpoint',spec.checkpoint_names)
            names.add(name)
        self.assertEqual(len(names),len(PAPER))


    def test_checkpoint_roundtrip(self):
        import json,sys,tempfile
        from types import SimpleNamespace
        from pathlib import Path
        from unittest.mock import patch,Mock
        from src import training
        from scripts.run_variant import build_params
        from scripts.summarize import summarize_one
        spec=PAPER['rasa_mpqai']
        args=build_params(spec,spec.dataset,'full',5)
        fake=SimpleNamespace(AutoModelForSeq2SeqLM=Mock(),AutoTokenizer=Mock(),set_seed=Mock())
        cpu=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False,empty_cache=Mock()))
        rng=np.random.RandomState(8)
        x=rng.randn(125,6)
        probs=rng.dirichlet(np.ones(5),125)
        def predict(model,tok,texts,labels,kind):
            ids=list(map(int,texts))
            return probs[ids],x[ids]
        with tempfile.TemporaryDirectory() as d, threadpool_limits(limits=1), redirect_stdout(StringIO()):
            root=Path(d)
            for name,path in list(args.items()):
                if name.endswith('_link'):
                    file=root/(name+'.csv')
                    file.write_text('input,output'+chr(10)+''.join(str(i)+',medium'+chr(10) for i in range(125)))
                    args[name]=str(file)
            with patch.dict(sys.modules,{'torch':cpu,'transformers':fake}),patch.object(training,'ROOT',root),patch.object(training,'encoder',predict),patch.object(training,'train_round',return_value=(object(),.5,[])) as train:
                checkpoint=training.run(args)
                training.run(args)
                self.assertEqual(train.call_count,50)
                logs=json.loads(checkpoint.read_text())['INIT_FOLDS_TEST_LOG'][0]
                self.assertEqual(len(logs),5)
                for row in logs:
                    self.assertEqual([r['budget'] for r in row],list(range(10,101,10)))
                    self.assertEqual(len([r for r in row if 'zero_changes' in r]),7)
                self.assertEqual(summarize_one(spec,str(root/'results'),'raw',None,None,2)[1],'COMPLETE')


                from scripts.curves import export
                baseline=PAPER['baseline_mpqai']
                (root/'results'/(baseline.checkpoint_names[0]+'.json')).write_text(checkpoint.read_text())
                export(root/'results')
                self.assertEqual(len((root/'results'/'paired.csv').read_text().splitlines()),4)
                self.assertEqual(len((root/'results'/'curves.csv').read_text().splitlines()),21)


class NotebookParity(unittest.TestCase):
    """Guard the public notebooks' sampling/split consistency with the shared src."""

    def _all_notebook_text(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        return [(p, json.loads(p.read_text(encoding='utf8')))
                for p in sorted((root / 'notebooks').glob('*.ipynb'))]

    def test_no_chinese_comments(self):
        import re
        import json
        for p, spec in self._all_notebook_text():
            blob = json.dumps(spec, ensure_ascii=False)
            self.assertFalse(re.search(r'[\u4e00-\u9fff]', blob),
                             "Chinese text remains in %s" % p.name)

    def test_validation_filename_unified(self):
        import json
        for p, spec in self._all_notebook_text():
            blob = json.dumps(spec, ensure_ascii=False)
            self.assertNotIn('validation.csv', p.name + blob,
                             "Stale validation.csv in %s" % p.name)

    def test_sample_rasa_empty_cluster_parity(self):
        """Notebook sampling must use the shared core's empty-cluster guard."""
        import json
        for p, spec in self._all_notebook_text():
            code = '\n'.join(''.join(c['source']) for c in spec['cells']
                             if c['cell_type'] == 'code')
            if 'def sample_rasa' not in code and 'def sample_cfp_al_adapted' not in code:
                continue
            # Every notebook carries the generated core, whose _winners loops
            # over np.unique(labels) and skips empty clusters.
            self.assertIn('CANONICAL SELECTION CORE', p.name + code,
                          "missing generated core in %s" % p.name)
            self.assertIn('for cid in np.unique(labels):', p.name + code,
                          "core lacks unique-label loop in %s" % p.name)
            self.assertIn('if len(members) == 0:', p.name + code,
                          "core lacks empty-cluster guard in %s" % p.name)
            self.assertNotIn('for cluster_id in range(m):', p.name + code,
                             "stale range(m) loop in %s" % p.name)

    def test_split_provenance_note_present(self):
        import json
        for p, spec in self._all_notebook_text():
            blob = json.dumps(spec, ensure_ascii=False)
            self.assertIn('Split provenance', blob,
                          "Missing split provenance note in %s" % p.name)
