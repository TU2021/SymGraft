"""Mechanism tests independent of benchmark labels and performance."""
import tempfile,unittest,json
from pathlib import Path
import numpy as np
from features import extract,update_bank,feature_values,export_sum,export_pysr,resolve
from compose_effective import compose,parameter_cost,active_selection,matrix
from prompt import parse_proposal
from s1sr.formula import compile_formula
from controller import fresh_next,update as update_stagnation

class MechanismTests(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(981);self.x=r.uniform(-2,2,(300,3))
        self.y=-1.2*self.x[:,0]-.7*self.x[:,1]+.4*self.x[:,0]**3+.9*np.sin(1.3*self.x[:,2])
        self.points=np.column_stack([self.y,self.x]);self.names=['x','v','t']
    def candidate(self,body,params=None):
        return dict(code='def equation(x,v,t,params):\n    '+body,params=params or [1.]*10,
            valid=True,mse=10.,mape=.4,outer_round=1)
    def test_alias_and_amplitude(self):
        c=self.candidate('a=params[0]*x**3\n    b=np.sin(params[2]*t)\n    return a+params[1]*v+b',params=[2.,3.,1.3]+[1.]*7)
        names,fs=extract(c,3);self.assertEqual(names,self.names);self.assertEqual(len(fs),3)
        self.assertEqual(fs[-1]['initial_parameters'],[1.3])
        np.testing.assert_allclose(feature_values(fs[0],self.points),self.x[:,0]**3)
    def test_joint_internal_parameter(self):
        _,fs=extract(self.candidate('return params[0]*np.sin(params[1]*t)',params=[2.,1.3]+[1.]*8),3)
        out=export_sum(fs,[.9],0.,self.names);fn=compile_formula(out['code'],3)
        first=fn(*self.x.T,np.ones(10));np.testing.assert_allclose(first,.9*np.sin(1.3*self.x[:,2]))
        p=np.ones(10);p[0]=1.2
        self.assertGreater(float(np.mean((fn(*self.x.T,p)-first)**2)),1e-4)
    def test_shared_parameter_mapping(self):
        _,fs=extract(self.candidate('return np.sin(params[0]*t)+np.cos(params[0]*t)'),3)
        out=export_sum(fs,[1.,1.],0.,self.names)
        keys=[k for k in out['parameter_registry'] if 'amplitude' not in k]
        self.assertEqual(len(keys),1)
    def test_numerical_recombination(self):
        candidates=[self.candidate('return params[0]*x+params[1]*x**3'),self.candidate('return params[0]*v'),
                    self.candidate('return params[0]*np.sin(params[1]*t)',params=[1.,1.3]+[1.]*8)]
        bank,rejected=update_bank([],candidates,self.names,3);self.assertFalse(rejected)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fit.npz';np.savez(path,points=self.points)
            result=compose(bank,str(path),self.names,folder,19,False)
        self.assertTrue(result['candidates']);self.assertLess(min(c['screen_mse'] for c in result['candidates']),1e-20)
        best=min(result['candidates'],key=lambda c:c['screen_mse']);fn=compile_formula(best['code'],3)
        np.testing.assert_allclose(fn(*self.x.T,np.ones(10)),self.y,atol=1e-9)
    def test_pysr_export(self):
        bank,_=update_bank([],[],self.names,3)
        out=export_pysr('F0 * F1 + 0.2',bank,self.names);fn=compile_formula(out['code'],3)
        np.testing.assert_allclose(fn(*self.x.T,np.ones(10)),self.x[:,0]*self.x[:,1]+.2)
    def test_proposal_is_restricted(self):
        fs,rejected=parse_proposal(json.dumps({"features":[{"expression":"np.sin(params[0]*t)","initial_parameters":[1.3]}, {"expression":"open('x')"}]}),self.names,'train',2)
        self.assertEqual(len(fs),1);self.assertEqual(len(rejected),1)
    def test_parameter_overflow(self):
        _,fs=extract(self.candidate('return np.sin(params[0]*t+params[1])+np.cos(params[2]*t+params[3])+np.exp(params[4]*x+params[5])+np.tanh(params[6]*v+params[7])'),3)
        with self.assertRaises(ValueError):export_sum(fs,[1.]*4,0.,self.names)
    def test_invalid_column(self):
        bank,_=update_bank([],[],self.names,3)
        bad,_=parse_proposal('{"features":[{"expression":"np.log(x)","initial_parameters":[]}]}',self.names,'train',2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fit.npz';np.savez(path,points=self.points)
            result=compose(bank+bad,str(path),self.names,folder,19,False)
        self.assertTrue(any(a['status']=='excluded_for_this_search' for a in result['audit']))
    def test_negative_amplitude_removed(self):
        _,fs=extract(self.candidate('return -params[0]*np.sin(params[1]*t)',[2.,1.3]+[1.]*8),3)
        self.assertEqual(fs[0]['initial_parameters'],[1.3])
        np.testing.assert_allclose(feature_values(fs[0],self.points),np.sin(1.3*self.x[:,2]))
    def test_shared_coefficient_not_removed(self):
        _,fs=extract(self.candidate('return params[0]*x+np.sin(params[0]*t)',[1.3]+[1.]*9),3)
        self.assertEqual(fs[0]['initial_parameters'],[1.3])
        out=export_sum(fs,[1.,1.],0.,self.names)
        self.assertEqual(len([k for k in out['parameter_registry'] if 'amplitude' not in k]),1)
    def test_recycled_offset_normalized(self):
        _,fs=extract(self.candidate('return np.sin((1.3+params[0]-1.0)*t)',[1.2]+[1.]*9),3)
        self.assertAlmostEqual(fs[0]['initial_parameters'][0],1.5)
        self.assertEqual(fs[0]['expression'],'np.sin(params[0] * t)')
        np.testing.assert_allclose(feature_values(fs[0],self.points),np.sin(1.5*self.x[:,2]))
    def test_recycled_nested_amplitude_removed(self):
        _,fs=extract(self.candidate('return (2.0*params[0])*np.sin((1.3+params[1]-1.0)*t)',[1.4,1.2]+[1.]*8),3)
        self.assertEqual(fs[0]['expression'],'np.sin(params[0] * t)')
        self.assertAlmostEqual(fs[0]['initial_parameters'][0],1.5)
    def test_feasible_beam_not_rejected_afterwards(self):
        bank,_=update_bank([], [self.candidate('return np.sin(params[0]*t+params[1])+np.cos(params[2]*t+params[3])+np.exp(params[4]*x+params[5])+np.tanh(params[6]*v+params[7])')],self.names,3)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fit.npz';np.savez(path,points=self.points)
            result=compose(bank,str(path),self.names,folder,19,False)
        self.assertGreater(result['parameter_budget_rejections_before_beam'],0)
        self.assertFalse(result['rejected_exports'])
        self.assertTrue(all(c['parameter_count']<=10 for c in result['candidates']))
    def test_residual_selects_small_missing_component(self):
        x=np.linspace(-2,2,400);y=100*x+.2*np.sin(13*x);points=np.column_stack([y,x])
        from features import make_feature
        bank=[make_feature('x',['x'],[],'raw',dict(kind='raw'))]
        for k in range(1,16):
            bank.append(make_feature('np.sin(params[0]*x)',['x'],[float(k)],str(k),dict(kind='proposed')))
        fs,Z,_=matrix(bank,points)
        indices,audit,_=active_selection(fs,Z,points,dict(code='def equation(x,params):\n    return params[0]*x',params=[100.]+[1.]*9),maximum=3)
        self.assertIn([13.],[fs[i]['initial_parameters'] for i in indices])
        self.assertLessEqual(sum(fs[i]['structure_id']==bank[1]['structure_id'] for i in indices),2)
    def test_stagnation_then_single_fresh_round(self):
        n=0
        for _ in range(3):n=update_stagnation(n,1.,.999,False)
        self.assertTrue(fresh_next(True,n));self.assertFalse(fresh_next(False,n))
        self.assertEqual(update_stagnation(n,1.,1.,True),0)
        self.assertEqual(update_stagnation(n,1.,.9,False),0)
if __name__=='__main__':unittest.main()
