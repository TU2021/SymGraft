import asyncio
import json
from pathlib import Path
import numpy as np
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse
from s1sr.executor import execute
from s1sr.formula import clean_code

class SRTool(BaseTool):
    mode=None
    async def execute(self, instance_id, parameters, **kwargs):
        state=kwargs['agent_data']
        cfg=state.tools_kwargs[self.name]['create_kwargs']
        path=Path(cfg['fit_path'])
        points=np.load(path,allow_pickle=False)['points'].tolist()
        key='code' if self.mode=='analyze' else 'equation'
        code=parameters.get(key,'')
        if not isinstance(code,str): return ToolResponse(text='Code must be a string'),0.0,{}
        result=await asyncio.to_thread(execute,{'mode':self.mode,'code':code,'fit_points':points})
        history=state.extra_fields.setdefault('sr_tool_history',[])
        history.append({'tool':self.name,'code':code,'result':result})
        if self.mode=='fit':
            candidates=state.extra_fields.setdefault('sr_candidates',[])
            candidates.append({'code':clean_code(code) if result.get('valid') else code,'valid':bool(result.get('valid')),'mse':result.get('fit',{}).get('mse'),'params':result.get('params')})
        return ToolResponse(text=json.dumps(result,ensure_ascii=False)),0.0,{'valid':float(result.get('valid',False))}

class DataAnalyzer(SRTool): mode='analyze'
class EquationEvaluator(SRTool): mode='fit'
