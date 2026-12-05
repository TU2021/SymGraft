"""Lossless event archive and capacity-triggered context assembly; no LLM extraction."""
import collections
import hashlib
import json
import sqlite3
from pathlib import Path


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


class SearchMemory:
    def __init__(self, directory, task_id):
        self.home = Path(directory)
        self.home.mkdir(parents=True, exist_ok=True)
        self.task_id = task_id
        self.db = sqlite3.connect(self.home / 'events.sqlite3')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
        previous = self.db.execute("SELECT value FROM metadata WHERE key='task_id'").fetchone()
        if previous and previous[0] != task_id:
            raise ValueError('A memory directory must belong to exactly one task')
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('task_id',?)", (task_id,))
        self.db.execute('CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, event_id TEXT UNIQUE, payload TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS assets (asset_id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        self.db.commit()

    def asset(self, value):
        key = 'asset-' + digest(value)
        self.db.execute('INSERT OR IGNORE INTO assets VALUES (?,?)', (key, dumps(value)))
        return key

    def ingest(self, record, episode_id):
        """Persist only model messages and tool records, never terminal scores or GT."""
        if record.get('task_id') != self.task_id:
            raise ValueError('Task ID mismatch')
        calls = {}
        for turn in record['turns']:
            msg = turn['response']['choices'][0]['message']
            for call in msg.get('tool_calls') or []:
                key = (turn['turn'], call['id'])
                if key in calls:
                    raise ValueError('Duplicate tool call identity')
                calls[key] = call
        outputs = {}
        for item in record.get('tool_history', []):
            key = (item['turn'], item['tool_call_id'])
            if key not in calls or key in outputs:
                raise ValueError('Orphan or duplicate tool result')
            outputs[key] = item
        if set(calls) != set(outputs):
            raise ValueError('Unpaired tool call/result in completed trace')
        added = 0
        for turn in record['turns']:
            msg = turn['response']['choices'][0]['message']
            event = dict(episode_id=episode_id, turn=turn['turn'],
                         analysis_verbatim=msg.get('content'), calls=[])
            for call in msg.get('tool_calls') or []:
                item = outputs[(turn['turn'], call['id'])]
                args_text = call['function']['arguments']
                try:
                    args = json.loads(args_text)
                except (ValueError, TypeError):
                    args = None
                event['calls'].append(dict(call_id=call['id'], tool=call['function']['name'],
                    arguments_verbatim=args_text, arguments_decoded=args,
                    execution_record=item))
            event_id = episode_id + '/turn-' + str(turn['turn'])
            old = self.db.execute('SELECT payload FROM events WHERE event_id=?', (event_id,)).fetchone()
            payload = dumps(event)
            if old and old[0] != payload:
                raise ValueError('Existing event changed; use a distinct episode ID')
            if not old:
                self.db.execute('INSERT INTO events(event_id,payload) VALUES (?,?)', (event_id, payload))
                added += 1
        self.db.commit()
        return added

    def rows(self):
        return [(seq, event_id, json.loads(payload)) for seq, event_id, payload in
                self.db.execute('SELECT seq,event_id,payload FROM events ORDER BY seq')]

    def read_event(self, event_id):
        row = self.db.execute('SELECT payload FROM events WHERE event_id=?', (event_id,)).fetchone()
        if not row:
            raise KeyError(event_id)
        return json.loads(row[0])

    def read_asset(self, asset_id):
        row = self.db.execute('SELECT payload FROM assets WHERE asset_id=?', (asset_id,)).fetchone()
        if not row:
            raise KeyError(asset_id)
        return json.loads(row[0])

    def list_events(self, after_seq=0):
        return [dict(seq=s, event_id=e, episode_id=p['episode_id'], turn=p['turn'],
                     tools=[c['tool'] for c in p['calls']])
                for s, e, p in self.rows() if s > after_seq]

    def render_event(self, seq, event_id, event):
        calls = []
        for call in event['calls']:
            args = call['arguments_decoded']
            if isinstance(args, dict):
                args = dict(args)
                for key in ['code', 'equation']:
                    if isinstance(args.get(key), str):
                        args[key] = {'asset_ref': self.asset(args[key])}
            else:
                args = {'unparsed_arguments_ref': self.asset(call['arguments_verbatim'])}
            calls.append(dict(tool=call['tool'], arguments=args,
                              result=call['execution_record'].get('result'),
                              source_call_id=call['call_id']))
        return dict(seq=seq, event_ref=event_id, analysis_verbatim=event['analysis_verbatim'], calls=calls)

    def reference_event(self, row):
        seq, event_id, event = row
        calls = []
        for call in event['calls']:
            args = call['arguments_decoded'] or {}
            result = call['execution_record'].get('result')
            entry = dict(tool=call['tool'])
            if isinstance(args, dict):
                for key in ['code', 'equation']:
                    if isinstance(args.get(key), str):
                        # Archived code stays available through lookup, not inline.
                        entry['archived_' + key + '_asset'] = self.asset(args[key])
            if isinstance(result, dict):
                for key in ['valid', 'fit', 'params', 'error', 'optimizer_success', 'optimizer_message']:
                    if key in result:
                        entry[key] = result[key]
            entry['complete_result_location'] = event_id
            calls.append(entry)
        return dict(seq=seq, event_ref=event_id, calls=calls,
                    detail_status='Archived; read_event returns exact analysis, arguments and result.')

    def build(self, base_messages, token_counter, context_limit, generation_reserve, tools=None):
        """Use the model window, not a separate memory token quota or record count."""
        rows = self.rows()
        events = [self.render_event(*row) for row in rows]
        counts = dict(collections.Counter(c['tool'] for _, _, e in rows for c in e['calls']))
        payload = dict(task_id=self.task_id, archive_event_count=len(rows), tool_counts=counts,
            archive='read_event(event_ref), read_asset(asset_ref), list_events(after_seq)',
            interpretation='Analysis is verbatim model text, not verified fact. Metrics are raw tool results.',
            events=events, assets={})

        def materialize():
            refs = set()
            def visit(value):
                if isinstance(value, dict):
                    for k, v in value.items():
                        if (k == 'asset_ref' or k.endswith('_ref')) and isinstance(v, str) and v.startswith('asset-'):
                            refs.add(v)
                        else:
                            visit(v)
                elif isinstance(value, list):
                    for v in value:
                        visit(v)
            visit(payload['events'])
            payload['assets'] = {ref: self.read_asset(ref) for ref in sorted(refs)}
            text = '\n\nSearch Event Memory\n' + dumps(payload)
            return base_messages + [{'role': 'user', 'content': text}]

        maximum = context_limit - generation_reserve
        if token_counter(base_messages, tools) > maximum:
            raise ValueError('Base prompt exceeds model input capacity; memory cannot fix it')
        messages = materialize()
        original_tokens = token_counter(messages, tools)
        archived = []
        # Replace old complete event bundles, preserving call/result pairing.
        for index, row in enumerate(rows):
            if token_counter(messages, tools) <= maximum:
                break
            payload['events'][index] = self.reference_event(row)
            archived.append(row[1])
            messages = materialize()
        # An unbounded number of independent events cannot fit a finite window.
        # Remove old index entries, preserving the archive and a cursor for lookup.
        removed = []
        while token_counter(messages, tools) > maximum and payload['events']:
            entry = payload['events'].pop(0)
            removed.append(entry['event_ref'])
            payload['archived_through_seq'] = entry['seq']
            messages = materialize()
        if token_counter(messages, tools) > maximum:
            raise ValueError('Even archive metadata exceeds available input capacity')
        self.db.commit()
        audit = dict(original_tokens=original_tokens, final_tokens=token_counter(messages, tools),
                     context_limit=context_limit, generation_reserve=generation_reserve,
                     compaction_triggered=bool(archived), compacted_event_refs=archived,
                     omitted_index_refs=removed, history_read_required=bool(archived),
                     retained_event_count=len(payload['events']))
        return messages, payload, audit

    def export(self, path):
        with Path(path).open('w') as stream:
            for seq, event_id, event in self.rows():
                stream.write(dumps(dict(seq=seq, event_id=event_id, event=event)) + '\n')
