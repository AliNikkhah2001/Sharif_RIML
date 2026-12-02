"""Outcome-blind semantic review and fail-closed split release; see semantic_review_workflow.txt.

CPU only. Install cryptography>=42,<47. No human decisions are generated here.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

import t2i_prompt_manifest as upstream

SCHEMA = 't2i-semantic-review-v1'
DECISIONS = {'equivalent', 'related', 'distinct', 'unsure'}
KINDS = {'paraphrase', 'attribute_swap', 'shared_object', 'template', 'other', 'none'}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def object_hash(obj):
    return digest(canonical(obj))


def pair_id(manifest_hash, a, b):
    return object_hash([SCHEMA, manifest_hash, *sorted((a, b))])


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Non-finite number')))


def read_json(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def load_verified(manifest_path, source):
    raw = Path(manifest_path).read_bytes()
    manifest = strict_json(raw)
    upstream.validate_full_source_manifest(manifest, Path(source))
    rows, _ = upstream.load_sources(Path(source))
    return manifest, digest(raw), rows


def make_packet(manifest, manifest_hash, rows):
    selected = manifest['prompts']
    if len({r['id'] for r in selected}) != len(selected) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate prompt ID')
    corpus = [{'id': r['id'], 'text': r['text']} for r in sorted(rows, key=lambda x: x['id'])]
    source_ids = {r['id'] for r in corpus}
    if not {r['id'] for r in selected} <= source_ids:
        raise ValueError('Selected prompt absent from corpus')
    # No split labels, candidate signals, outcomes, or model scores appear in the packet.
    pairs = []
    for a, b in itertools.combinations(selected, 2):
        if a['split'] != b['split']:
            ids = sorted((a['id'], b['id']))
            pairs.append({'pair_id': pair_id(manifest_hash, *ids), 'ids': ids})
    pairs.sort(key=lambda p: p['pair_id'])
    if len({p['pair_id'] for p in pairs}) != len(pairs):
        raise ValueError('Duplicate pair ID')
    selected_ids = {r['id'] for r in selected}
    return {'schema': SCHEMA, 'manifest_sha256': manifest_hash, 'corpus': corpus,
            'selected_cross_split_pairs': pairs,
            'bridge_tasks': [r['id'] for r in corpus if r['id'] not in selected_ids],
            'bridge_scope': 'For each task compare its prompt against every other corpus prompt, including unselected prompts; list every equivalent/paraphrase/attribute-swap edge.'}


def exact_keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('Unexpected or missing fields')


def nonempty(s):
    return isinstance(s, str) and bool(s.strip()) and len(s) <= 10000


def trusted_registry(path, expected_hash):
    raw = Path(path).read_bytes()
    if not isinstance(expected_hash, str) or digest(raw) != expected_hash:
        raise ValueError('Trusted registry hash mismatch')
    registry = strict_json(raw)
    exact_keys(registry, {'schema', 'reviewers'})
    if registry['schema'] != SCHEMA or not isinstance(registry['reviewers'], list):
        raise ValueError('Invalid registry')
    people, public_keys = {}, set()
    normalized_ids = set()
    for p in registry['reviewers']:
        exact_keys(p, {'id', 'public_key', 'role', 'identity_attestation'})
        if not nonempty(p['id']) or p['id'] != p['id'].strip() or p['id'].casefold() in normalized_ids or p['role'] not in ('human_reviewer', 'release_authorizer') or not nonempty(p['identity_attestation']):
            raise ValueError('Invalid reviewer identity')
        normalized_ids.add(p['id'].casefold())
        try:
            key = base64.b64decode(p['public_key'], validate=True)
            Ed25519PublicKey.from_public_bytes(key)
        except (ValueError, TypeError) as exc:
            raise ValueError('Invalid public key') from exc
        if key in public_keys:
            raise ValueError('Public keys must be unique')
        people[p['id']] = (p, key)
        public_keys.add(key)
    return people


def verify_envelope(envelope, people, role, packet_hash):
    exact_keys(envelope, {'payload', 'signature'})
    payload = envelope['payload']
    if not isinstance(payload, dict):
        raise ValueError('Invalid payload')
    person = people.get(payload.get('reviewer_id'))
    if not person or person[0]['role'] != role or payload.get('packet_sha256') != packet_hash:
        raise ValueError('Untrusted signer or packet mismatch')
    try:
        signature = base64.b64decode(envelope['signature'], validate=True)
        Ed25519PublicKey.from_public_bytes(person[1]).verify(signature, canonical(payload))
    except (ValueError, TypeError, InvalidSignature) as exc:
        raise ValueError('Invalid signature') from exc
    if not nonempty(payload.get('rationale')):
        raise ValueError('Missing rationale')
    return payload


def read_envelopes(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [strict_json(line) for line in stream if line.strip()]


def validate_reviews(packet, envelopes, people):
    packet_hash = object_hash(packet)
    pairs = {p['pair_id']: p for p in packet['selected_cross_split_pairs']}
    bridge_tasks = set(packet['bridge_tasks'])
    corpus = {r['id'] for r in packet['corpus']}
    groups = defaultdict(list)
    for envelope in envelopes:
        p = verify_envelope(envelope, people, 'human_reviewer', packet_hash)
        if p.get('task_type') == 'pair':
            exact_keys(p, {'packet_sha256', 'task_type', 'task_id', 'reviewer_id', 'stage', 'decision', 'relation_kind', 'rationale'})
            if p['task_id'] not in pairs or p['decision'] not in DECISIONS or p['relation_kind'] not in KINDS:
                raise ValueError('Invalid pair assessment')
            if p['decision'] == 'distinct' and p['relation_kind'] != 'none':
                raise ValueError('Distinct assessment must use none')
            if p['decision'] == 'related' and p['relation_kind'] == 'none':
                raise ValueError('Related assessment requires relation kind')
        elif p.get('task_type') == 'bridge':
            exact_keys(p, {'packet_sha256', 'task_type', 'task_id', 'reviewer_id', 'stage', 'equivalent_ids', 'unsure', 'rationale'})
            ids = p['equivalent_ids']
            if p['task_id'] not in bridge_tasks or not isinstance(ids, list) or any(not isinstance(x, str) for x in ids) or ids != sorted(set(ids)) or not set(ids) <= corpus - {p['task_id']} or type(p['unsure']) is not bool:
                raise ValueError('Invalid bridge census assessment')
        else:
            raise ValueError('Unknown task type')
        if p['stage'] not in ('initial', 'adjudication'):
            raise ValueError('Invalid review stage')
        groups[(p['task_type'], p['task_id'])].append(p)
    required = {('pair', x) for x in pairs} | {('bridge', x) for x in bridge_tasks}
    if set(groups) != required:
        raise ValueError(f'Incomplete review coverage: {len(groups)} of {len(required)} tasks')
    blocked = []
    edges = set()
    for key in sorted(required):
        assessments = groups[key]
        initial = [p for p in assessments if p['stage'] == 'initial']
        final = [p for p in assessments if p['stage'] == 'adjudication']
        if len(initial) != 2 or len({p['reviewer_id'] for p in initial}) != 2:
            raise ValueError('Exactly two independent initial reviewers required per task')
        if key[0] == 'pair':
            signature = lambda p: (p['decision'], p['relation_kind'])
            disputed = signature(initial[0]) != signature(initial[1]) or any(p['decision'] == 'unsure' for p in initial)
        else:
            signature = lambda p: tuple(p['equivalent_ids'])
            disputed = signature(initial[0]) != signature(initial[1]) or any(p['unsure'] for p in initial)
        if disputed:
            if len(final) != 1 or final[0]['reviewer_id'] in {p['reviewer_id'] for p in initial}:
                raise ValueError('Disputed or unsure task requires independent adjudication')
            chosen = final[0]
        else:
            if final:
                raise ValueError('Unexpected adjudication')
            chosen = initial[0]
        if key[0] == 'pair':
            if chosen['decision'] == 'unsure':
                raise ValueError('Unresolved pair')
            if chosen['decision'] == 'equivalent' or chosen['relation_kind'] in ('paraphrase', 'attribute_swap'):
                blocked.append(key[1])
        else:
            if chosen['unsure']:
                raise ValueError('Unresolved bridge census')
            for other in chosen['equivalent_ids']:
                edges.add(tuple(sorted((key[1], other))))
    return blocked, edges


def check_bridges(manifest, edges):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    splits = defaultdict(set)
    for row in manifest['prompts']:
        splits[find(row['id'])].add(row['split'])
    if any(len(s) > 1 for s in splits.values()):
        raise ValueError('Cross-split semantic bridge blocks freeze; create a new candidate')


def write_new(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def validated(manifest_path, source, packet_path, reviews_path, registry_path, registry_hash):
    manifest, manifest_hash, rows = load_verified(manifest_path, source)
    packet = read_json(packet_path)
    if packet != make_packet(manifest, manifest_hash, rows):
        raise ValueError('Packet differs from complete source-derived review universe')
    people = trusted_registry(registry_path, registry_hash)
    envelopes = read_envelopes(reviews_path)
    blocked, edges = validate_reviews(packet, envelopes, people)
    if blocked:
        raise ValueError(f'{len(blocked)} equivalent/paraphrase/attribute-swap pairs block freeze; create a new candidate')
    check_bridges(manifest, edges)
    related = [e['payload'] for e in envelopes if e['payload']['task_type'] == 'pair' and e['payload']['relation_kind'] in ('shared_object', 'template')]
    receipt = {'schema': SCHEMA, 'manifest_sha256': manifest_hash, 'packet_sha256': object_hash(packet),
               'reviews_sha256': digest(Path(reviews_path).read_bytes()), 'registry_sha256': registry_hash,
               'status': 'FROZEN', 'shared_object_or_template_reviewed_pair_ids': sorted({p['task_id'] for p in related}),
               'limitation': 'Human semantic judgments and bridge census are attestations, not proofs; shared objects/templates may remain.'}
    return manifest, packet, people, receipt


def split_export(manifest, split, receipt):
    return {'schema': SCHEMA, 'split': split, 'freeze_receipt_sha256': object_hash(receipt),
            'prompts': [r for r in manifest['prompts'] if r['split'] == split]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('packet')
    p.add_argument('--manifest', required=True); p.add_argument('--source', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('packet-hash', help='print the canonical packet hash for review payloads')
    p.add_argument('--packet', required=True)
    p = sub.add_parser('sign', help='sign a completed human-authored payload using a local private key')
    p.add_argument('--payload', required=True); p.add_argument('--private-key', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('sign-batch', help='sign human-authored JSONL payloads, preserving each assessment')
    p.add_argument('--payloads', required=True); p.add_argument('--private-key', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('merge', help='combine signed JSONL files without changing their contents')
    p.add_argument('--inputs', nargs='+', required=True); p.add_argument('--output', required=True)
    for command in ('freeze', 'test-export'):
        p = sub.add_parser(command)
        for name in ('manifest', 'source', 'packet', 'reviews', 'registry', 'registry-sha256'):
            p.add_argument('--' + name, required=True)
        if command == 'freeze':
            p.add_argument('--output', required=True, help='new empty output directory')
        else:
            p.add_argument('--receipt', required=True); p.add_argument('--gate', required=True); p.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'packet':
            manifest, mh, rows = load_verified(args.manifest, args.source)
            packet = make_packet(manifest, mh, rows)
            write_new(args.output, packet)
            print(f"Packet: {len(packet['selected_cross_split_pairs'])} pairs, {len(packet['bridge_tasks'])} bridge census tasks; no reviews generated")
            return 0
        if args.command == 'packet-hash':
            print(object_hash(read_json(args.packet)))
            return 0
        if args.command in ('sign', 'sign-batch'):
            key = serialization.load_pem_private_key(Path(args.private_key).read_bytes(), password=None)
            if not isinstance(key, Ed25519PrivateKey):
                raise ValueError('Expected an Ed25519 private key')
            if args.command == 'sign':
                payload = read_json(args.payload)
                write_new(args.output, {'payload': payload, 'signature': base64.b64encode(key.sign(canonical(payload))).decode('ascii')})
            else:
                payloads = read_envelopes(args.payloads)
                with Path(args.output).open('x', encoding='utf-8') as f:
                    for payload in payloads:
                        envelope = {'payload': payload, 'signature': base64.b64encode(key.sign(canonical(payload))).decode('ascii')}
                        f.write(canonical(envelope).decode('utf-8') + '\n')
            print('Signed supplied payloads; signature does not verify identity or review independence.')
            return 0
        if args.command == 'merge':
            records = [item for path in args.inputs for item in read_envelopes(path)]
            with Path(args.output).open('x', encoding='utf-8') as f:
                for record in records:
                    f.write(canonical(record).decode('utf-8') + '\n')
            return 0
        manifest, packet, people, receipt = validated(args.manifest, args.source, args.packet, args.reviews, args.registry, args.registry_sha256)
        if args.command == 'freeze':
            out = Path(args.output)
            out.mkdir()  # exclusive: no existing directory
            (out / 'train').mkdir()
            (out / 'validation').mkdir()
            write_new(out / 'train' / 'prompts.json', split_export(manifest, 'train', receipt))
            write_new(out / 'validation' / 'prompts.json', split_export(manifest, 'validation', receipt))
            write_new(out / 'freeze_receipt.json', receipt)
            print('Frozen; train and validation exported. Test requires a separate signed gate.')
        else:
            if read_json(args.receipt) != receipt:
                raise ValueError('Freeze receipt mismatch')
            gate = verify_envelope(read_json(args.gate), people, 'release_authorizer', object_hash(packet))
            exact_keys(gate, {'packet_sha256', 'reviewer_id', 'freeze_receipt_sha256', 'action', 'rationale'})
            if gate['freeze_receipt_sha256'] != object_hash(receipt) or gate['action'] != 'release_test':
                raise ValueError('Invalid test-release gate')
            write_new(args.output, split_export(manifest, 'test', receipt))
            print('Test exported under separately signed gate.')
        return 0
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
