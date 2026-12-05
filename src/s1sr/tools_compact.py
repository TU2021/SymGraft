"""Short model-facing tool feedback for SR-Scientist-sized trajectories.

The underlying tool result and reward candidate remain unchanged in SRTool.
Only the text appended to the model conversation is shortened.
"""

import json

from verl.tools.schemas import ToolResponse

from s1sr.tools import DataAnalyzer, EquationEvaluator


def _number(value):
    try:
        return f"{float(value):.5g}"
    except (TypeError, ValueError):
        return "n/a"


class _CompactFeedback:
    async def execute(self, instance_id, parameters, **kwargs):
        response, reward, metrics = await super().execute(instance_id, parameters, **kwargs)
        try:
            result = json.loads(response.text)
        except (TypeError, ValueError):
            return response, reward, metrics
        if not result.get("valid"):
            message = f"Error: {result.get('error', 'invalid tool result')}"
        elif self.mode == "analyze":
            message = f"STDOUT:\n{result.get('output', '')}"
        else:
            fit = result.get("fit", {})
            message = (
                f"MSE loss: {_number(fit.get('mse'))}; "
                f"NMSE loss: {_number(fit.get('nmse'))}; "
                f"MAPE: {_number(fit.get('mape'))}; "
                f"optimizer_success: {bool(result.get('optimizer_success'))}"
            )
            params = result.get("params")
            if params:
                compact_params = ",".join(_number(value) for value in params)
                if len(message) + len(compact_params) + 10 <= 240:
                    message += f"; params: [{compact_params}]"
        if self.mode == "fit":
            message = message[:240]
        return ToolResponse(text=message), reward, metrics


class CompactDataAnalyzer(_CompactFeedback, DataAnalyzer):
    pass


class CompactEquationEvaluator(_CompactFeedback, EquationEvaluator):
    pass
