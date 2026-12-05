"""Check the reused backend's advertised capacity, retaining the 32K client guard."""
import ast
import inspect
import textwrap

from s1sr import aligned_inference


def install():
    original = aligned_inference.server_tokens
    if getattr(original, '_g7_131k_metadata', False):
        return
    original_text = textwrap.dedent(inspect.getsource(original))
    old = "assert result['max_model_len']==32768"
    assert original_text.count(old) == 1
    adapted = original_text.replace(old, "assert result['max_model_len']==131072")
    namespace = {}
    exec(compile(ast.parse(adapted), '<g7-server-tokenize-capacity-metadata>', 'exec'),
         original.__globals__, namespace)
    fn = namespace['server_tokens']
    fn._g7_131k_metadata = True
    aligned_inference.server_tokens = fn
