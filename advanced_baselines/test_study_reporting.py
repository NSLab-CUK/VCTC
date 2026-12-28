import copy,unittest
import run_experiments
from report_results import CPU_MODELS,SEEDS,valid_cpu_window

class CompletionGateTests(unittest.TestCase):
    def setUp(self):
        self.w={'index':12,'T':15.}
        self.side={'completed_seeds':sorted(SEEDS),'topKpolicy_version':2}
        self.rows=[dict(model=m,seed=s,state=r,window=12,T=15.,negatives=0,protocol='full',candidates=100,positives=2)
                   for m in CPU_MODELS for s in SEEDS for r in ('overall','first','repeat')]
    def test_complete_panel_is_accepted(self):
        self.assertTrue(valid_cpu_window(self.rows,self.w,0,self.side)[0])
    def test_one_missing_baseline_risk_row_is_rejected(self):
        bad=[r for r in self.rows if not(r['model']=='RA' and r['seed']==11 and r['state']=='repeat')]
        self.assertFalse(valid_cpu_window(bad,self.w,0,self.side)[0])
    def test_duplicate_or_wrong_cutoff_is_rejected(self):
        self.assertFalse(valid_cpu_window(self.rows+[self.rows[0]],self.w,0,self.side)[0])
        bad=copy.deepcopy(self.rows);bad[0]['T']=16.
        self.assertFalse(valid_cpu_window(bad,self.w,0,self.side)[0])
    def test_wrong_protocol_and_old_base3_are_rejected(self):
        bad=copy.deepcopy(self.rows);bad[0]['protocol']='sampled'
        self.assertFalse(valid_cpu_window(bad,self.w,0,self.side)[0])
        self.assertFalse(valid_cpu_window(self.rows,self.w,0,{**self.side,'topKpolicy_version':1})[0])

if __name__=='__main__':unittest.main()
