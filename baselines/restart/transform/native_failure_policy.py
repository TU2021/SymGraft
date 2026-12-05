"""Recognize only the native empty E2E seed-pool failure, never infrastructure errors."""
import json
def is_empty_seed_failure(out,method):
 if method!='RESTART':return False
 fs=list((out/'native/samples').glob('samples_*.json'))
 if len(fs)!=1 or fs[0].name!='samples_0.json':return False
 try:
  seed=json.loads(fs[0].read_text())
  text=(out/'process.log').read_text(errors='replace')
 except (OSError,ValueError):return False
 if any(s in text for s in ['CUDA out of memory','OutOfMemoryError','Connection refused','ConnectionError']):return False
 return seed.get('score') is None and 'buffer.py' in text and 'zero-size array to reduction operation maximum' in text
