"""V1 trainer entry with a fixed, predeclared development monitoring schedule."""
import json,os
from pathlib import Path
import hydra,ray
from verl.trainer.main_ppo import TaskRunnerV1, run_ppo

def install_monitoring():
 from verl.trainer.ppo.v1.trainer_base import PPOTrainer
 from torch.utils.data import Subset
 from torchdata.stateful_dataloader import StatefulDataLoader
 base_validate=PPOTrainer._validate
 base_metrics=PPOTrainer._compute_metrics
 def validate(self):
  full=self.val_dataloader
  phase=os.environ.get('S1_SR_PHASE')
  subset_mode=phase=='train' and self.global_steps not in (0,25,50)
  if subset_mode and self.global_steps not in (10,20,30,40):return {}
  try:
   if subset_mode:
    root=Path(os.environ['S1_SR_ROOT'])
    ids=set(json.loads((root/'data/processed/stage1/manifest.json').read_text())['dev32'])
    indices=[i for i in range(len(self.val_dataset)) if self.val_dataset[i]['extra_info']['task_id'] in ids]
    assert len(indices)==32
    self.val_dataloader=StatefulDataLoader(Subset(self.val_dataset,indices),batch_size=8,shuffle=False,num_workers=0,collate_fn=full.collate_fn)
   metrics=base_validate(self)
   if subset_mode:metrics={'dev32/'+k:v for k,v in metrics.items()}
   return metrics
  finally:self.val_dataloader=full
 def compute(self,batch,metrics,timing_raw,global_steps,epoch):
  result=base_metrics(self,batch,metrics,timing_raw,global_steps,epoch)
  record={'step':global_steps,'metrics':metrics,'timing':timing_raw}
  with (Path(os.environ['S1_SR_RUN_DIR'])/'step-metrics.jsonl').open('a') as f:
   f.write(json.dumps(record,default=lambda v:float(v))+'\n')
  return result
 PPOTrainer._validate=validate;PPOTrainer._compute_metrics=compute

# Use the installed V1 implementation; do not duplicate the trainer algorithm.
BaseRunner=TaskRunnerV1.__ray_metadata__.modified_class
@ray.remote
class StageRunner(BaseRunner):
 def run(self,config):
  install_monitoring()
  return super().run(config)

@hydra.main(config_path=None,config_name=None,version_base=None)
def main(config):
 from verl.utils.config import validate_config
 from verl.trainer.ppo.utils import need_reference_policy,need_critic
 validate_config(config,use_reference_policy=need_reference_policy(config),use_critic=need_critic(config))
 run_ppo(config,task_runner_class=StageRunner)
if __name__=='__main__':main()
