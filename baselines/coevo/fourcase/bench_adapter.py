"""Public-data adapters for the CoEvo paper-v1 algorithm; native BFGS is retained."""
import json,time,warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from coevo.tasks.program_design import ProgramTaskInfo,ProgramEvaluator

class BenchTaskInfo(ProgramTaskInfo):
    def __init__(self,task):
        names=task['input_names']
        header='def equation('+', '.join(f'{n}: np.ndarray' for n in names)+', params: np.ndarray) -> np.ndarray:'
        example='import numpy as np\n'+header+'\n    return params[0] * '+names[0]+' + params[1]\n'
        info='You are a helpful assistant tasked with discovering mathematical function structures for scientific systems. Complete the equation function, considering the physical meaning and relationships of inputs. '+task['background']
        super().__init__(task_info=info,program_template='\x60\x60\x60python\n'+example+'\x60\x60\x60\n',
          other_info='Inputs: '+', '.join(names)+'. params has ten numeric parameters to be optimized. Return a one-dimensional target prediction.')

class BenchEvaluator(ProgramEvaluator):
    def __init__(self,task,out):
        super().__init__();assert not any(k in task for k in ['ground_truth','expression','reference','reward_path'])
        points=np.load(task['fit_path'])['points'];self.x=points[:,1:];self.y=points[:,0]
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.calls=0
    def evaluate_task(self,code_string,return_parameters=False,**kwargs):
        start=time.time();self.calls+=1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');scope={'np':np};exec(code_string,scope)
                def loss(params):
                    pred=scope['equation'](*self.x.T,params)
                    return np.mean((pred-self.y)**2)
                result=minimize(loss,np.array([1.0]*10),method='BFGS')
                mse=float(result.fun);params=result.x
            if not np.isfinite(mse):return [],'Error, the residual error is NaN or inf',False
            seconds=time.time()-start
            with (self.out/'fitted-exports.jsonl').open('a') as f:
                f.write(json.dumps(dict(code=code_string,params=params.tolist(),mse=mse,seconds=seconds,call=self.calls,epoch=time.time()))+'\n')
            values=[mse,seconds]+([params] if return_parameters else [])
            return values,'The residual error between the output and the ground truth is {}'.format(mse),True
        except Exception as error:return [],'Error:{}'.format(error),False
    def _evaluate_with_fixed_params(self,code_string,params):
        start=time.time();scope={'np':np};exec(code_string,scope)
        pred=scope['equation'](*self.x.T,np.asarray(params))
        return [float(np.mean((pred-self.y)**2)),time.time()-start]
