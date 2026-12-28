"""Protocol checks that protect scientific interpretation of the pilot."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from run_experiments import Config, risk_candidates, build_windows, metric_values, load_events


class ProtocolTests(unittest.TestCase):
    def test_sampling_complete_positives_statewise_probability(self):
        nodes = np.arange(6)
        history={(0,1),(0,2),(0,3),(1,2)}
        positives={(0,1),(0,4),(2,3)}
        pairs,pi=risk_candidates(nodes,history,positives,1,1,100)
        mapping={tuple(pair):p for pair,p in zip(pairs,pi)}
        self.assertTrue(positives <= mapping.keys())
        self.assertEqual(len(mapping),len(pairs))
        self.assertEqual(mapping[0,1],1.)
        sampled_repeat=[p for (u,v),p in mapping.items() if u==0 and (u,v) in history-positives]
        self.assertEqual(sampled_repeat,[.5])
        self.assertTrue(all(u!=v for u,v in pairs))

    def test_future_does_not_change_history_features(self):
        events=np.array([(0,1,0),(1,2,1),(2,0,2),(0,2,8),(1,0,13),(2,1,18)],float)
        cfg=Config(duration=20,W=3,H=1,tau_r=1.5)
        original,_=build_windows(events,cfg,3)
        altered=np.concatenate([events,np.array([[0,2,7.5]])])
        changed,_=build_windows(altered,cfg,3)
        for old,new in zip(original,changed):
            if old['T']<=7:
                np.testing.assert_array_equal(old['pairs'],new['pairs'])
                np.testing.assert_allclose(old['X'],new['X'])
                np.testing.assert_array_equal(old['state'],new['state'])

    def test_repeat_state_uses_events_before_window(self):
        events=np.array([(0,1,0),(1,2,1),(2,0,2),(1,0,12),(2,1,19)],float)
        windows,_=build_windows(events,Config(duration=20,W=3,H=1),2)
        w=next(w for w in windows if w['T']==10)
        idx=np.flatnonzero(np.all(w['pairs']==[0,1],axis=1))[0]
        self.assertEqual(w['state'][idx],1)
        self.assertGreater(w['X'][idx,11],0)

    def test_all_window_labels_respect_partition(self):
        events=np.array([(0,1,0),(1,2,1),(2,0,2),(1,0,12),(2,1,19)],float)
        cfg=Config(duration=20,W=3,H=1)
        windows,_=build_windows(events,cfg,2)
        bounds={'train':(0,12),'validation':(12,16),'test':(16,20)}
        for w in windows:
            lo,hi=bounds[w['part']]
            self.assertGreaterEqual(w['T'],lo)
            self.assertLessEqual(w['T']+cfg.H,hi)

    def test_multiple_target_recall(self):
        pairs=np.array([[0,1],[0,2],[0,3],[1,0]])
        y=np.array([1,1,0,0]);scores=np.array([.8,.1,.4,.2])
        m=metric_values(y,scores,pairs,np.ones(4),True,k=2)
        self.assertEqual(m['Recall20'],.5)
        self.assertEqual(m['source_windows_no_positives'],1)

    def test_input_keeps_repeated_events_and_drops_selfloops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'events.csv'
            path.write_text('src,dst,time\na,b,100\na,b,100\nb,b,101\nb,a,102\n',encoding='utf-8')
            events,report=load_events(path,1)
            self.assertEqual(len(events),3)
            self.assertEqual(report['self_loops_removed'],1)
            self.assertEqual(events[0,2],0)
            self.assertEqual(events[1,2],0)


if __name__=='__main__': unittest.main(verbosity=2)
