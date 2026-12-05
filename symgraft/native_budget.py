"""Validate the unchanged native retained-trajectory allowance, not raw billing totals."""
import copy
import json


def token_length(tokenizer, messages, tools):
    normalized=copy.deepcopy(messages)
    for message in normalized:
        for tc in message.get('tool_calls') or []:
            args=tc['function'].get('arguments')
            if isinstance(args,str):tc['function']['arguments']=json.loads(args)
    encoded=tokenizer.apply_chat_template(normalized,tools=tools,tokenize=True,add_generation_prompt=True)
    ids=encoded['input_ids'] if hasattr(encoded,'keys') else encoded
    if hasattr(ids,'shape'):return int(ids.shape[-1])
    if ids and isinstance(ids[0],list):return len(ids[0])
    return len(ids)


def validate(record,proposal=None,tokenizer=None):
    proposal=proposal or dict(assistant_responses=0,usage={})
    spent=proposal.get('usage',{}).get('completion_tokens',0)
    proposal_responses=proposal.get('assistant_responses',0)
    budget=16384-spent
    assert budget>0 and record['trajectory_token_budget']==budget
    assert len(record['turns'])+proposal_responses<=25
    initial=record['initial_prompt_tokens']
    cumulative=0; rows=[]
    for turn in record['turns']:
        current=turn['local_prompt_tokens']
        allowance=min(budget,initial+budget-current,32768-current)
        request=turn['request']
        assert allowance>0
        actual_allowance=turn['allowed_completion_tokens']
        if actual_allowance!=allowance:
            proof=turn['context_allowance_proof']
            assert proof['kind']=='server_tokenize_context_cap_v1'
            assert 0<actual_allowance<=allowance
            assert actual_allowance==min(allowance,32768-proof['server_prompt_tokens']-1)
        allowance=actual_allowance
        assert request['max_completion_tokens']==allowance
        assert request['n']==1
        assert current+allowance<=32768
        usage=turn['response'].get('usage') or {}
        generated=usage.get('completion_tokens',0)
        assert generated<=allowance
        cumulative+=generated
        assert turn['cumulative_completion_tokens']==cumulative
        if tokenizer is not None:
            assert token_length(tokenizer,request['messages'],request['tools'])==current
        rows.append(dict(turn=turn['turn'],retained_prompt_tokens=current,allowed_completion_tokens=allowance,
                         actual_completion_tokens=generated))
    assert cumulative==record['total_completion_tokens']
    if record['turns']:
        assert record['turns'][0]['local_prompt_tokens']==initial
    return dict(phase='PASS',policy='Original native retained-trajectory allowance; raw generation usage remains billing',
        trajectory_tokens=16384,solver_trajectory_tokens=budget,context_tokens=32768,
        responses=len(rows)+proposal_responses,raw_combined_completion_tokens=cumulative+spent,
        raw_completion_is_not_a_separate_cap=True,turns=rows)


def validate_folder(folder,tokenizer=None):
    from pathlib import Path
    folder=Path(folder)
    record=json.loads((folder/'solver-complete.json').read_text())
    path=folder/'feature-proposal.json'
    proposal=json.loads(path.read_text()) if path.exists() else None
    return validate(record,proposal,tokenizer)
