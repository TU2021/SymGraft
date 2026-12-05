"""CPU regression checks for decomposition, fallback, and hidden-point isolation."""
import json
import unittest
import numpy as np
from s1sr.formula import validate
from s1sr.parameter_roles import classify
from s1sr.worker import work


class MixedFitTests(unittest.TestCase):
    def roles(self, code, n=1):
        return classify(validate(code, n)[1])

    def fit(self, code, x, y, **kwargs):
        data=np.column_stack((y,x)).tolist()
        a=work(dict(mode='fit', code=code, fit_points=data))
        b=work(dict(mode='fit', code=code, fit_points=data, fit_method='mixed', **kwargs))
        self.assertTrue(a['valid']); self.assertTrue(b['valid'])
        self.assertLessEqual(b['fit']['mse'], a['fit']['mse'])
        return a,b

    def test_linear_and_aliases(self):
        code='def equation(x, params):\n    a=params[0]\n    return a*x+params[1]*x**2+params[2]'
        r=self.roles(code)
        self.assertEqual(r['linear'],[0,1,2]); self.assertEqual(r['nonlinear'],[])
        x=np.linspace(-2,2,101); y=3*x+2*x*x-0.4
        _,b=self.fit(code,x,y)
        self.assertLess(b['fit']['mse'],1e-24)

    def test_frequency(self):
        code='def equation(x, params):\n    return params[0]*np.sin(params[1]*x)+params[2]*x+params[3]'
        r=self.roles(code)
        self.assertEqual(r['linear'],[0,2,3]); self.assertEqual(r['nonlinear'],[1])
        x=np.linspace(-2,2,121); y=2*np.sin(1.7*x)+0.3*x+0.2
        _,b=self.fit(code,x,y)
        self.assertLess(b['fit']['mse'],1e-12)

    def test_saturation(self):
        code='import numpy as np\ndef equation(x, params):\n    return params[0]*x/(params[1]+x)+params[2]'
        r=self.roles(code)
        self.assertEqual(r['linear'],[0,2]); self.assertEqual(r['nonlinear'],[1])
        x=np.linspace(0.1,5,100); y=3*x/(0.8+x)+0.2
        _,b=self.fit(code,x,y)
        self.assertLess(b['fit']['mse'],1e-12)

    def test_coupled_parameters(self):
        r=self.roles('def equation(x, params):\n    return params[0]*params[1]*x+params[2]')
        self.assertEqual(r['nonlinear'],[0,1]); self.assertEqual(r['linear'],[2])

    def test_nonlinearity_and_branch(self):
        r=self.roles('def equation(x, params):\n    return np.clip(params[0]*x,0,1)+params[1]')
        self.assertEqual(r['nonlinear'],[0])
        r=self.roles('def equation(x, params):\n    return np.where(x>params[0],params[1]*x,params[2])')
        self.assertEqual(r['nonlinear'],[0]); self.assertEqual(r['linear'],[1,2])

    def test_constant_and_dead_assignment(self):
        code='def equation(x, params):\n    unused=np.log(params[9])\n    return params[0]'
        _,b=self.fit(code,np.arange(30.),np.full(30,4.))
        self.assertLess(b['fit']['mse'],1e-24)

    def test_hidden_data_never_changes_fit(self):
        x=np.linspace(-1,1,50); y=2*x+3
        payload=dict(mode='fit',code='def equation(x, params):\n    return params[0]*x+params[1]',
                     fit_points=np.column_stack((y,x)).tolist(),fit_method='mixed')
        a=work(dict(payload,reward_points=[[5.,1.],[7.,2.]]))
        b=work(dict(payload,reward_points=[[-100.,1.],[100.,2.]]))
        self.assertEqual(a['params'],b['params']); self.assertEqual(a['fit'],b['fit'])
        self.assertNotEqual(a['reward_eval'],b['reward_eval'])

    def test_uncertain_index_falls_back(self):
        code='def equation(x, params):\n    i=0\n    return params[i]*x'
        self.assertTrue(self.roles(code)['uncertain'])
        _,b=self.fit(code,np.arange(10.),np.arange(10.)*2)
        self.assertEqual(b['fit_diagnostics']['selected_method'],'original_bfgs')

    def test_baseline_failure_can_be_repaired(self):
        code='def equation(x, params):\n    return np.log(params[0]-2)*x+params[1]'
        x=np.linspace(0,1,30); y=2*x+1
        b=work(dict(mode='fit',code=code,fit_points=np.column_stack((y,x)).tolist(),fit_method='mixed'))
        # Recovery is not guaranteed, but result must be serializable and safe.
        json.dumps(b,allow_nan=False)


if __name__=='__main__': unittest.main()
