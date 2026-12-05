"""Keep native IGSR search while repairing agent-step/error compatibility."""
def install(agent_class, method_module, input_names):
    from igsr.agent.agent import AgentResponse
    from igsr.method import igsr_utils

    def run(self):
        self.n_steps_taken = 0
        while self.max_steps is None or self.n_steps_taken < self.max_steps:
            before = self.n_steps_taken
            result = self._execute_step()
            # Upstream increments inside _execute_step and again in run.
            # Respect max_steps as actual model responses, not half that count.
            if self.n_steps_taken == before:
                self.n_steps_taken += 1
            if result is not None:
                if self.postprocessor is not None and (
                    not result.success or result.postprocessor_output is None
                ):
                    raise ValueError("Native agent did not produce validated output: " + result.message)
                return result
        raise ValueError("Native agent exhausted actual response steps without validated output")

    agent_class.run = run
    original = igsr_utils.DesignMatrix.from_terms.__func__

    def checked(cls, terms, data):
        try:
            return original(cls, terms, data)
        except ValueError as exc:
            if "need at least one array" not in str(exc):
                raise
            errors = []
            for term in terms:
                try:
                    igsr_utils.safe_eval(term, data)
                except Exception as error:
                    errors.append(f"{term}: {error}")
            raise ValueError(
                "No evaluable terms. Available input names: " + ", ".join(data)
                + ". Term errors: " + "; ".join(errors)
            ) from exc

    igsr_utils.DesignMatrix.from_terms = classmethod(checked)
    return {
        "agent_steps": "one step per actual response",
        "empty_design_matrix": "preserve term errors in native validation feedback",
        "inputs": input_names,
        "search_and_ols_changed": False,
    }
