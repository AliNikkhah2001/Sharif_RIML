"""Synthetic CPU tests; signatures are synthetic and do not represent human reviews."""
import base64
import copy
import json
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import t2i_semantic_review as review


@pytest.fixture
def example(tmp_path):
    rows = [{'id': x, 'text': 'synthetic ' + x} for x in 'abcd']
    manifest = {'prompts': [dict(rows[0], split='train'), dict(rows[1], split='validation'), dict(rows[2], split='test')]}
    packet = review.make_packet(manifest, '1' * 64, rows)
    keys, registry = {}, []
    for name in ('alice', 'bob', 'chris', 'authority'):
        key = Ed25519PrivateKey.generate()
        keys[name] = key
        public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        registry.append({'id': name, 'public_key': base64.b64encode(public).decode(),
                         'role': 'release_authorizer' if name == 'authority' else 'human_reviewer',
                         'identity_attestation': 'synthetic fixture, not human'})
    path = tmp_path / 'registry.json'
    path.write_text(json.dumps({'schema': review.SCHEMA, 'reviewers': registry}))
    people = review.trusted_registry(path, review.digest(path.read_bytes()))
    ph = review.object_hash(packet)
    def signed(payload, name):
        p = dict(payload, packet_sha256=ph, reviewer_id=name, rationale='synthetic rationale')
        return {'payload': p, 'signature': base64.b64encode(keys[name].sign(review.canonical(p))).decode()}
    records = []
    for pair in packet['selected_cross_split_pairs']:
        for name in ('alice', 'bob'):
            records.append(signed({'task_type': 'pair', 'task_id': pair['pair_id'], 'stage': 'initial',
                                   'decision': 'distinct', 'relation_kind': 'none'}, name))
    for task in packet['bridge_tasks']:
        for name in ('alice', 'bob'):
            records.append(signed({'task_type': 'bridge', 'task_id': task, 'stage': 'initial',
                                   'equivalent_ids': [], 'unsure': False}, name))
    return manifest, packet, people, records, signed, keys


def test_packet_is_complete_blind_and_stable(example):
    manifest, packet, _, _, _, _ = example
    assert len(packet['selected_cross_split_pairs']) == 3
    assert len({p['pair_id'] for p in packet['selected_cross_split_pairs']}) == 3
    assert packet['bridge_tasks'] == ['d']
    assert 'split' not in json.dumps(packet).replace('selected_cross_split_pairs', '')
    assert review.make_packet(manifest, '1' * 64, [{'id': x, 'text': 'synthetic ' + x} for x in 'abcd']) == packet


def test_signed_full_coverage_and_tampering(example):
    _, packet, people, records, _, _ = example
    assert review.validate_reviews(packet, records, people) == ([], set())
    for bad in (records[:-1], records + [records[0]]):
        with pytest.raises(ValueError):
            review.validate_reviews(packet, bad, people)
    for field in ('reviewer_id', 'rationale', 'decision'):
        changed = copy.deepcopy(records)
        changed[0]['payload'][field] = 'tampered'
        with pytest.raises(ValueError):
            review.validate_reviews(packet, changed, people)
    modified_packet = copy.deepcopy(packet)
    modified_packet['corpus'][0]['text'] += ' changed'
    with pytest.raises(ValueError, match='packet mismatch'):
        review.validate_reviews(modified_packet, records, people)


def test_disagreement_unsure_independent_adjudication(example):
    _, packet, people, records, signed, _ = example
    pid = packet['selected_cross_split_pairs'][0]['pair_id']
    base = {'task_type': 'pair', 'task_id': pid, 'stage': 'initial', 'decision': 'unsure', 'relation_kind': 'other'}
    records[0] = signed(base, 'alice')
    with pytest.raises(ValueError, match='adjudication'):
        review.validate_reviews(packet, records, people)
    adjudicate = dict(base, stage='adjudication', decision='related', relation_kind='shared_object')
    with pytest.raises(ValueError, match='independent adjudication'):
        review.validate_reviews(packet, records + [signed(adjudicate, 'alice')], people)
    assert review.validate_reviews(packet, records + [signed(adjudicate, 'chris')], people) == ([], set())


def test_block_attribute_swaps_and_transitive_unselected_bridge(example):
    manifest, packet, people, records, signed, _ = example
    pid = packet['selected_cross_split_pairs'][0]['pair_id']
    for i, name in enumerate(('alice', 'bob')):
        records[i] = signed({'task_type': 'pair', 'task_id': pid, 'stage': 'initial', 'decision': 'related', 'relation_kind': 'attribute_swap'}, name)
    blocked, _ = review.validate_reviews(packet, records, people)
    assert blocked == [pid]
    with pytest.raises(ValueError, match='bridge'):
        review.check_bridges(manifest, {('a', 'd'), ('b', 'd')})
    review.check_bridges(manifest, {('a', 'd')})


def test_bridge_disagreement_and_unresolved(example):
    _, packet, people, records, signed, _ = example
    records[-1] = signed({'task_type': 'bridge', 'task_id': 'd', 'stage': 'initial', 'equivalent_ids': ['a'], 'unsure': False}, 'bob')
    with pytest.raises(ValueError, match='adjudication'):
        review.validate_reviews(packet, records, people)
    adjudication = signed({'task_type': 'bridge', 'task_id': 'd', 'stage': 'adjudication', 'equivalent_ids': ['a'], 'unsure': True}, 'chris')
    with pytest.raises(ValueError, match='Unresolved'):
        review.validate_reviews(packet, records + [adjudication], people)


def test_registry_hash_and_duplicate_keys(example, tmp_path):
    with pytest.raises(ValueError, match='Duplicate JSON'):
        review.strict_json('{"x":1,"x":2}')
    path = tmp_path / 'registry'
    path.write_text('{}')
    with pytest.raises(ValueError, match='registry hash'):
        review.trusted_registry(path, '0' * 64)


def test_full_validation_and_explicit_test_gate(example, monkeypatch, tmp_path):
    manifest, packet, people, records, signed, _ = example
    monkeypatch.setattr(review, 'load_verified', lambda *args: (manifest, '1' * 64, [{'id': x, 'text': 'synthetic ' + x} for x in 'abcd']))
    monkeypatch.setattr(review, 'trusted_registry', lambda *args: people)
    packet_file = tmp_path / 'packet.json'
    packet_file.write_text(json.dumps(packet))
    reviews_file = tmp_path / 'reviews.jsonl'
    reviews_file.write_text(''.join(json.dumps(r) + '\n' for r in records))
    common = ['--manifest', 'unused', '--source', 'unused', '--packet', str(packet_file), '--reviews', str(reviews_file), '--registry', 'unused', '--registry-sha256', 'fixture']
    out = tmp_path / 'frozen'
    assert review.main(['freeze', *common, '--output', str(out)]) == 0
    assert (out / 'train' / 'prompts.json').exists()
    assert (out / 'validation' / 'prompts.json').exists()
    assert not (out / 'test').exists()
    receipt = review.read_json(out / 'freeze_receipt.json')
    gate = signed({'freeze_receipt_sha256': review.object_hash(receipt), 'action': 'release_test'}, 'authority')
    gate_path = tmp_path / 'gate.json'
    gate_path.write_text(json.dumps(gate))
    target = tmp_path / 'test.json'
    args = ['test-export', *common, '--receipt', str(out / 'freeze_receipt.json'), '--gate', str(gate_path), '--output', str(target)]
    bad_gate = copy.deepcopy(gate)
    bad_gate['payload']['action'] = 'other'
    gate_path.write_text(json.dumps(bad_gate))
    assert review.main(args) == 1 and not target.exists()
    gate_path.write_text(json.dumps(gate))
    assert review.main(args) == 0
    assert {r['split'] for r in review.read_json(target)['prompts']} == {'test'}
    assert review.main(args) == 1
    pid = packet['selected_cross_split_pairs'][0]['pair_id']
    for i, name in enumerate(('alice', 'bob')):
        records[i] = signed({'task_type': 'pair', 'task_id': pid, 'stage': 'initial', 'decision': 'equivalent', 'relation_kind': 'paraphrase'}, name)
    reviews_file.write_text(''.join(json.dumps(r) + '\n' for r in records))
    blocked = tmp_path / 'blocked'
    assert review.main(['freeze', *common, '--output', str(blocked)]) == 1
    assert not blocked.exists()
    reviews_file.write_text('')
    assert review.main(['freeze', *common, '--output', str(blocked)]) == 1
    assert not blocked.exists()
    changed = copy.deepcopy(packet)
    changed['selected_cross_split_pairs'].pop()
    packet_file.write_text(json.dumps(changed))
    assert review.main(['freeze', *common, '--output', str(blocked)]) == 1
    assert not blocked.exists()
