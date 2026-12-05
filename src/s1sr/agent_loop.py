"""Keep verl's tool-use loop; add trusted terminal reward and complete episode logs."""
import hashlib
import copy
import asyncio
import json
import os
import uuid
from pathlib import Path
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop, AgentState
from verl.utils.profiler import simple_timer
from s1sr.reward import score_episode

def stage_sampling_seed(task_id, session_id, global_steps, split):
    # V1 removes its validate flag before dispatch. Dev tasks are never trained.
    seed_step=0 if split=='dev' else global_steps
    key=f"42|{task_id}|{session_id}|{seed_step}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8],16)

class SRToolAgentLoop(ToolAgentLoop):
    async def run(self,sampling_params,priority=0,**kwargs):
        kwargs = copy.deepcopy(kwargs)
        seed=stage_sampling_seed(kwargs['reward_model']['ground_truth']['task_id'],
            kwargs.get('session_id',priority),kwargs.get('global_steps',0),
            kwargs.get('extra_info',{}).get('split'))
        sampling_params=dict(sampling_params,seed=seed)
        kwargs['raw_prompt'][0]['content'] += (
            f"\n\nYou have at most {self.max_assistant_turns} assistant responses. "
            "You may submit candidate equations to equation_evaluator at any time. "
            "Do not wait until you are certain an equation is correct: evaluation feedback can help you improve it. "
            "If the episode reaches the final assistant response, you must call equation_evaluator "
            "with your best-supported candidate, even if its accuracy is still uncertain. "
            "Do not call data_analyzer on that final response. You may finish earlier after evaluating a satisfactory candidate."
        )
        output=await super().run(sampling_params,priority=priority,**kwargs)
        assert len(output.response_ids) == len(output.response_mask)
        if output.response_logprobs is not None:
            assert len(output.response_ids) == len(output.response_logprobs)
        task=kwargs['reward_model']['ground_truth']
        candidates=output.extra_fields.get('sr_candidates',[])
        result=await asyncio.to_thread(score_episode,candidates,task)
        output.reward_score=result['score']
        metric=result.get('metrics',{})
        history=output.extra_fields.get('sr_tool_history',[])
        output.extra_fields['reward_extra_info']={
            'score':result['score'],'valid':float(result['valid']),
            'candidate_count':len(candidates),'num_turns':output.num_turns,
            'analyzer_calls':sum(h['tool']=='data_analyzer' for h in history),
            'evaluator_calls':sum(h['tool']=='equation_evaluator' for h in history),
            'model_response_tokens':sum(output.response_mask),
            'success_1e-1':float(metric.get('acc_0.1',False)),
            'success_1e-2':float(metric.get('acc_0.01',False)),
            'success_1e-3':float(metric.get('acc_0.001',False)),
        }
        logroot=Path(os.environ.get('S1_SR_RUN_DIR','runs/unassigned'))/'episodes'
        logroot.mkdir(parents=True,exist_ok=True)
        record={'task_id':task['task_id'],'num_turns':output.num_turns,'candidates':candidates,'tool_history':output.extra_fields.get('sr_tool_history',[]),'terminal':result,'response_mask':output.response_mask,'response_ids':output.response_ids,'prompt_ids':output.prompt_ids,'response_logprobs':output.response_logprobs,'trace':output.extra_fields.get('sr_trace',[]),'finish_reason':output.extra_fields.get('sr_finish_reason'),'policy_step':output.extra_fields.get('max_global_steps'),'assistant_turns':output.extra_fields.get('sr_assistant_turns'),'sampling_seed':seed,'metrics':output.metrics.model_dump() if hasattr(output.metrics,'model_dump') else output.metrics}
        (logroot/(uuid.uuid4().hex+'.json')).write_text(json.dumps(record,ensure_ascii=False,allow_nan=False))
        # Detailed trace persists on disk; only scalar fields travel back to trainer.
        output.extra_fields.pop('sr_tool_history',None)
        output.extra_fields.pop('sr_candidates',None)
        output.extra_fields.pop('sr_trace',None)
        return output

    async def _handle_generating_state(self, state, sampling_params, ignore_termination=False):
        if state.assistant_turns + 1 == self.max_assistant_turns:
            previous = list(state.messages)
            state.messages.append({'role':'user','content':
                "This is your final assistant response. Based on the analysis and evaluations so far, "
                "call equation_evaluator with your best-supported candidate equation. "
                "Do not call data_analyzer, and do not provide only a textual description of the equation."})
            merged, mask, probs = await self.ct_merge_context_msg(
                previous, state.messages, state.prompt_ids, state.response_mask,
                state.response_logprobs or None,
                tools=getattr(state, '_active_tool_schemas', self.tool_schemas))
            state.prompt_ids, state.response_mask = merged.token_ids, mask
            if probs is not None: state.response_logprobs = probs
        remaining = min(self.rollout_config.max_model_len - len(state.prompt_ids),
                        self.response_length - len(state.response_mask))
        if remaining <= 0:
            state.extra_fields['sr_finish_reason'] = 'context_limit'
            return AgentState.TERMINATED
        params = dict(sampling_params, max_tokens=min(8192, remaining), top_k=20,
                      min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
        if 'seed' in params:params['seed']=(params['seed']+state.assistant_turns)%2**32
        if self.tool_parser.stop_token_ids:
            params['stop_token_ids'] = list(set((params.get('stop_token_ids') or []) + self.tool_parser.stop_token_ids))
        with simple_timer('generate_sequences', state.metrics):
            output = await self.server_manager.generate(
                request_id=state.request_id, prompt_ids=state.prompt_ids,
                sampling_params=params, image_data=state.image_data,
                video_data=state.video_data, mm_processor_output=state.mm_processor_output,
                audio_data=state.audio_data, mm_processor_kwargs=state.mm_processor_kwargs)
        state.metrics['num_preempted'] = (state.metrics.get('num_preempted') or 0) + (output.num_preempted or 0)
        state.extra_fields.update(output.extra_fields or {})
        state.assistant_turns += 1
        state.extra_fields['sr_assistant_turns'] = state.assistant_turns
        state.response_ids = output.token_ids
        merged, mask, probs = await self.ct_merge_assistant_token(
            state.prompt_ids, state.response_ids, state.response_mask,
            state.response_logprobs if (state.response_logprobs or output.log_probs) else None,
            assistant_logprobs=output.log_probs if output.log_probs else None)
        state.prompt_ids, state.response_mask = merged.token_ids, mask
        if probs is not None: state.response_logprobs = probs
        active = getattr(state, '_active_tools', self.tools)
        content, state.tool_calls = await self.tool_parser.extract_tool_calls(
            state.response_ids, [t.tool_schema for t in active.values()])
        state.messages.append(self._build_assistant_message(content, state))
        state.extra_fields.setdefault('sr_trace', []).append({
            'turn':state.assistant_turns, 'response_text':self.tokenizer.decode(output.token_ids),
            'response_tokens':len(output.token_ids), 'context_tokens':len(state.prompt_ids),
            'tool_names':[t.name for t in state.tool_calls],
            'policy_step':(output.extra_fields or {}).get('max_global_steps')})
        if state.tool_calls: return AgentState.PROCESSING_TOOLS
        state.extra_fields['sr_finish_reason'] = 'stop_or_unparsed'
        return AgentState.TERMINATED

    async def _handle_processing_tools_state(self, state):
        if state.assistant_turns >= self.max_assistant_turns:
            # Execute the final action, but do not add unused feedback to policy tokens.
            with simple_timer('tool_calls', state.metrics):
                await asyncio.gather(*(self._call_tool(t, state.tools_kwargs, state)
                    for t in state.tool_calls[:self.max_parallel_calls]))
            state.extra_fields['sr_finish_reason'] = 'turn_limit'
            return AgentState.TERMINATED
        result = await super()._handle_processing_tools_state(state)
        if result == AgentState.TERMINATED:
            state.extra_fields['sr_finish_reason'] = 'context_limit'
        return result
