"""Cold import, payload and token-budget tests with no real model call."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import driver
import original_A
import run_llmsrbench_four_groups
from native_budget import validate
from s1sr import aligned_inference, executor


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1] * 100


async def verify_trajectory(folder):
    async def tokens(*_):
        return 32760

    async def reply(**request):
        assert request["max_completion_tokens"] == 7
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                model_dump=lambda: {"role": "assistant", "content": "fixture", "tool_calls": []}))],
            usage=SimpleNamespace(model_dump=lambda: {"completion_tokens": 1}),
            model_dump=lambda: {"id": "fixture", "usage": {"completion_tokens": 1}},
        )

    aligned_inference.server_tokens = tokens
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=reply)))
    config = dict(driver.baseline.CONFIG, max_assistant_turns=25, trajectory_token_budget=16384,
                  _tokenizer=Tokenizer(), seed=1)
    task = dict(index=0, task_id="fixture", source="fixture",
                messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "task"}],
                ground_truth={})
    record = await aligned_inference.run_episode(task, client, "fixture", [], config, folder,
                                                  scorer=lambda *_: {"score": 0.0})
    assert validate(record)["phase"] == "PASS"


def main():
    payloads = []

    def fake_execute(payload, **kwargs):
        payloads.append(payload)
        return {"valid": True, "fit": {"mse": 0.0}}

    executor.execute = fake_execute
    assert driver.ARM == "FULL" and driver.VARIANT == "shape" and not driver.NO_REUSE and driver.BRANCH
    assert driver.baseline.CONFIG["max_assistant_turns"] == 25
    assert driver.baseline.CONFIG["trajectory_token_budget"] == 16384
    assert driver.baseline.CONFIG["max_model_len"] == 32768
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        original_A.mixed_execute({"mode": "fit", "code": "fixture"}, folder, "tool")
        original_A.mixed_execute({"mode": "analyze", "code": "fixture"}, folder, "analyze")
        assert payloads[0]["fit_method"] == "original" and "fit_method" not in payloads[1]
        asyncio.run(verify_trajectory(folder))
    print("Cold import, BFGS dispatch and native budget test PASS")


if __name__ == "__main__":
    main()

