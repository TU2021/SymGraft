"""Launch the existing SR-Scientist verl entry point; no training implementation."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[2]))
from pathlib import Path
import os,sys,json,subprocess,importlib.util,time,hashlib,psutil
R=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)));N=R/'runs/R1-Qwen35-9B-SRScientist-GRshape16x8-g2g3-20261101';SRC=N/'SR-Scientist-verl';E=R/'baselines/sr-scientist-qwen35/env-qwen35/bin/python'
RAY_HEAD_ADDRESS = os.environ.get('RAY_ADDRESS', '127.0.0.1:6453')
RAY_INTERFACE = os.environ.get('RAY_NETWORK_INTERFACE', '')

def environment():
 env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='offline',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',NCCL_NVLS_ENABLE='0',RAY_ADDRESS=RAY_HEAD_ADDRESS,GLOO_SOCKET_IFNAME=RAY_INTERFACE,NCCL_SOCKET_IFNAME=RAY_INTERFACE,NCCL_IB_DISABLE='1',PYTHONPATH=str(N/'python-compat')+':'+str(SRC),GR_RL_RUN=str(N),TMPDIR='/tmp/srsg16tmp',RAY_TMPDIR='/tmp/srsg16',HYDRA_FULL_ERROR='1')
 env['PATH']=str(E.parent)+':'+env.get('PATH','');libs=[str(R/'baselines/sr-scientist-qwen35/env-qwen35/lib/python3.12/site-packages/nvidia/cu13/lib'),str(R/'baselines/sr-scientist-qwen35/env-qwen35/lib/python3.12/site-packages/torch/lib')];env['LD_LIBRARY_PATH']=':'.join(libs+[env.get('LD_LIBRARY_PATH','')]);return env
spec=importlib.util.spec_from_file_location('original_launcher',R/'baselines/sr-scientist-qwen35/launch_two_node_qwen35_original10.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
a.PYTHON=E;a.SOURCE=SRC
cmd=a.build_command(N,N.name,200,16,8,-1,N/'data/train892.parquet',N/'data/unused-validation-loader-placeholder.parquet',32)
overrides={'data.max_prompt_length':'16384','data.filter_overlong_prompts':'False','actor_rollout_ref.model.use_remove_padding':'False','actor_rollout_ref.actor.ppo_max_token_len_per_gpu':'32768','actor_rollout_ref.rollout.tensor_model_parallel_size':'2','actor_rollout_ref.rollout.multi_turn.max_assistant_turns':'25','actor_rollout_ref.rollout.gpu_memory_utilization':'0.55','actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu':'32768','actor_rollout_ref.rollout.multi_turn.tool_config_path':str(N/'tools.yaml')}
cmd=[x.split('=')[0]+'='+overrides[x.split('=')[0]] if x.split('=')[0]in overrides else x for x in cmd]
cmd += ['+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='+str(N/'python-compat')+':'+str(SRC),'+ray_kwargs.ray_init.runtime_env.env_vars.TMPDIR=/tmp/srsg16tmp','+actor_rollout_ref.actor.fsdp_config.use_orig_params=True','actor_rollout_ref.rollout.max_model_len=32768','+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton','+actor_rollout_ref.rollout.engine_kwargs.sglang.mamba_ssm_dtype=bfloat16','+ray_kwargs.ray_init.address='+RAY_HEAD_ADDRESS]
(N/'resource/command.json').write_text(json.dumps(cmd,indent=2));(N/'resource/environment.json').write_text(json.dumps({k:v for k,v in environment().items()if k in ['PYTHONPATH','LD_LIBRARY_PATH','RAY_ADDRESS','TMPDIR','RAY_TMPDIR','NCCL_SOCKET_IFNAME','GLOO_SOCKET_IFNAME','NCCL_IB_DISABLE']},indent=2))
if '--config-only'in sys.argv:
 raise SystemExit(subprocess.run(cmd+['--cfg','job'],cwd=SRC,env=environment()).returncode)
if '--ray'in sys.argv:
 mode=sys.argv[-1];tmp=N/('ray-g2'if mode=='head'else'ray-g3');link=Path('/tmp/srsg16')
 if not link.exists():link.symlink_to(tmp,target_is_directory=True)
 assert link.resolve()==tmp.resolve()
 raycmd=[str(E),'-m','ray.scripts.scripts','start','--node-ip-address='+os.environ['RAY_NODE_IP'],'--num-gpus=8','--num-cpus=96','--object-store-memory=34359738368','--min-worker-port=26000','--max-worker-port=26199','--disable-usage-stats']
 raycmd += ['--head','--port=6453','--include-dashboard=false','--dashboard-port=8267','--temp-dir=/tmp/srsg16']if mode=='head'else['--address='+RAY_HEAD_ADDRESS]
 raise SystemExit(subprocess.run(raycmd,env=environment()).returncode)
link=Path('/tmp/srsg16tmp')
if not link.exists():link.symlink_to(N/'tmp',target_is_directory=True)
assert link.resolve()==(N/'tmp').resolve()
if (N/'resource/driver-launch.json').exists():raise RuntimeError('Driver already launched: inspect existing identity; no duplicate')
with(N/'train.log').open('ab')as log:
 p=subprocess.Popen(cmd,cwd=SRC,env=environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 proc=psutil.Process(p.pid);identity={'pid':p.pid,'create_time':proc.create_time(),'cmdline':proc.cmdline(),'source':str(SRC),'python':str(E),'phase':'NATIVE_FRAMEWORK_INITIALIZATION','epoch':time.time(),'original_model_fresh_optimizer':True,'batch_prompts':16,'rollout_n':8,'max_batches':200};(N/'resource/driver-launch.json').write_text(json.dumps(identity,indent=2));print(json.dumps(identity))
