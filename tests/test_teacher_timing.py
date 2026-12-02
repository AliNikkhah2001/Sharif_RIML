import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src import real_teacher_dataset as real
from src import teacher_timing as timing
from src.reno_teacher import REWARD_WEIGHTS


class Clock:
    def __init__(self):
        self.events = []
        self.t = 0

    def sync(self):
        self.events.append('sync')

    def now(self):
        self.events.append('clock')
        self.t += 1
        return self.t


@pytest.fixture
def setup(tmp_path):
    manifest = {'prompts': [{'id': 'p', 'text': 'red cube', 'split': 'test', 'noise_seeds': ['5']}]}
    mp = tmp_path / 'manifest.json'
    mp.write_bytes(real.canonical(manifest))
    provenance = {'manifest_raw_sha256': real.digest(mp.read_bytes()), 'model_revisions': {'sd': 'rev'},
                  'model_hashes': {'sd': {'weight': 'hash'}},
                  'settings': {'mode': 'joint', 'reward_weights': dict(REWARD_WEIGHTS), 'points': 50,
                               'updates': 49, 'pipeline_seed': 2718, 'steps': 1, 'guidance_scale': 0.0,
                               'resolution': 512, 'initial_noise': 'CPU torch.randn float32 seeded by manifest uint64; cast CUDA float16'}}
    pp = tmp_path / 'provenance.json'
    pp.write_bytes(real.canonical(provenance))
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(5)).half().float()
    trace = [{'index': i, 'weighted_reward_loss': float(i)} for i in range(50)]
    result = SimpleNamespace(initial_latent=z.clone(), best_latent=z.clone() * 0.5,
                             trace=trace, updates=49, best_index=0)
    image = torch.full((1, 3, 512, 512), 0.5)
    clock = Clock()
    def trajectory(latent, prompt, generate, preprocess, rewards, *, mode, on_point):
        clock.events.append('trajectory')
        assert prompt == 'red cube' and mode == 'joint'
        assert torch.equal(latent, z)
        return result
    def render(latent, prompt):
        clock.events.append('render')
        assert torch.equal(latent, result.best_latent) and prompt == 'red cube'
        return image
    def persist(r, im):
        clock.events.append('persist')
        real.create_record(tmp_path, manifest, ('p', '5'), r, torch.ones(1, 3), provenance)
        paths = {'record': tmp_path / real.key_name(('p', '5'))}
        for name, value in [('initial', z), ('teacher', r.best_latent), ('output', r.best_latent)]:
            path = tmp_path / (name + '.npy')
            np.save(path, value.numpy()[0], allow_pickle=False)
            paths[name] = path
        path = tmp_path / 'image.png'
        pixels = (im[0].permute(1, 2, 0).numpy() * 255).round().astype('uint8')
        Image.fromarray(pixels).save(path)
        paths['image'] = path
        return paths
    kwargs = dict(manifest_path=mp, provenance_path=pp, key=('p', '5'), initial_latent=z,
                  generate=lambda *_: None, preprocess=lambda x: x, rewards={}, render=render,
                  persist=persist, evidence_path=tmp_path / 'timing.json', kind='synthetic', device='cpu',
                  thermal_state='cold_first_trajectory', prior_trajectories=0,
                  clock=clock.now, sync=clock.sync, synthetic_trajectory=trajectory)
    return SimpleNamespace(kwargs=kwargs, clock=clock, manifest=manifest, provenance=provenance, root=tmp_path)


def test_synthetic_pair_binds_measured_artifacts_and_scope(setup):
    result = timing.capture_pair(**setup.kwargs)
    assert setup.clock.events == ['sync', 'clock', 'trajectory', 'sync', 'clock', 'render', 'sync', 'clock', 'persist']
    assert result['seconds'] == {'optimization': 1, 'final_image_generation': 1, 'end_to_end': 2}
    assert result['kind'] == 'synthetic' and result['synthetic'] is True
    assert result['pair'] == {'prompt_id': 'p', 'prompt': 'red cube', 'split': 'test', 'seed': '5'}
    assert result['artifacts_sha256']['record'] == real.digest((setup.root / real.key_name(('p', '5'))).read_bytes())
    assert result == json.loads((setup.root / 'timing.json').read_bytes())


def test_separate_model_load_and_warm_state(setup):
    clock = Clock()
    value, load = timing.measure_model_load(lambda: 'model', kind='synthetic', device='cpu', clock=clock.now, sync=clock.sync)
    assert value == 'model' and load['seconds'] == 1
    assert clock.events == ['sync', 'clock', 'sync', 'clock']
    path = setup.root / 'load.json'
    path.write_bytes(real.canonical(load))
    setup.kwargs.update(model_load_evidence=path, thermal_state='warm', prior_trajectories=2)
    ev = timing.capture_pair(**setup.kwargs)
    assert ev['thermal_state'] == 'warm' and ev['model_load_evidence_sha256'] == real.digest(path.read_bytes())
    assert ev['seconds']['end_to_end'] == 2


@pytest.mark.parametrize('mutation, message', [
    (lambda k: k.update(key=('p', '6')), 'manifest or pair'),
    (lambda k: k.update(initial_latent=torch.zeros_like(k['initial_latent'])), 'initial noise'),
    (lambda k: k.update(thermal_state='warm'), 'conflicts'),
    (lambda k: k.update(kind='measured'), 'real CUDA clock'),
])
def test_rejects_identity_and_kind_errors(setup, mutation, message):
    mutation(setup.kwargs)
    with pytest.raises((ValueError, RuntimeError), match=message):
        timing.capture_pair(**setup.kwargs)
    assert not (setup.root / 'timing.json').exists()


def test_rejects_provenance_and_weights_mismatch(setup):
    p = copy.deepcopy(setup.provenance)
    p['settings']['reward_weights']['HPS'] = 99
    setup.kwargs['provenance_path'].write_bytes(real.canonical(p))
    with pytest.raises(ValueError, match='settings or reward weights'):
        timing.capture_pair(**setup.kwargs)
    assert not (setup.root / 'timing.json').exists()


def test_rejects_mismatched_output_and_does_not_write_evidence(setup):
    original = setup.kwargs['persist']
    def wrong(result, image):
        paths = original(result, image)
        np.save(paths['output'], np.zeros((4, 64, 64), dtype=np.float32))
        return paths
    setup.kwargs['persist'] = wrong
    with pytest.raises(ValueError, match='saved latent'):
        timing.capture_pair(**setup.kwargs)
    assert not (setup.root / 'timing.json').exists()


def test_rejects_wrong_png(setup):
    original = setup.kwargs['persist']
    def wrong(result, image):
        paths = original(result, image)
        Image.new('RGB', (512, 512), 'black').save(paths['image'])
        return paths
    setup.kwargs['persist'] = wrong
    with pytest.raises(ValueError, match='saved PNG'):
        timing.capture_pair(**setup.kwargs)
    assert not (setup.root / 'timing.json').exists()


def test_failure_does_not_write_evidence(setup):
    def fail(*args, **kwargs):
        raise RuntimeError('trajectory failed')
    setup.kwargs['synthetic_trajectory'] = fail
    with pytest.raises(RuntimeError, match='trajectory failed'):
        timing.capture_pair(**setup.kwargs)
    assert not (setup.root / 'timing.json').exists()


def test_real_trajectory_on_cpu_is_still_synthetic(setup):
    clock = setup.clock
    def generate(z, prompt):
        return z * 0.01
    rewards = {name: (lambda x, prompt: (x ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    def persist(result, image):
        real.create_record(setup.root, setup.manifest, ('p', '5'), result, torch.ones(1, 3), setup.provenance)
        paths = {'record': setup.root / real.key_name(('p', '5'))}
        for name, tensor in [('initial', result.initial_latent), ('teacher', result.best_latent), ('output', result.best_latent)]:
            paths[name] = setup.root / (name + '.npy')
            np.save(paths[name], tensor.float().numpy()[0], allow_pickle=False)
        paths['image'] = setup.root / 'image.png'
        Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8)).save(paths['image'])
        return paths
    setup.kwargs.update(synthetic_trajectory=None, generate=generate, rewards=rewards, persist=persist,
                        render=lambda z, prompt: torch.zeros(1, 3, 512, 512))
    evidence = timing.capture_pair(**setup.kwargs)
    assert evidence['synthetic'] and evidence['seconds']['end_to_end'] == 2
    assert clock.events == ['sync', 'clock', 'sync', 'clock', 'sync', 'clock']


def test_generation_integration_resume_and_render_contract(setup, monkeypatch):
    import shutil
    root = setup.root / 'dataset'
    (root / 'records').mkdir(parents=True)
    shutil.copyfile(setup.kwargs['manifest_path'], root / 'manifest.json')
    shutil.copyfile(setup.kwargs['provenance_path'], root / 'provenance.json')
    key = ('p', '5')
    calls = []
    class Pipeline:
        def apply(self, **kwargs):
            calls.append(kwargs)
            assert not torch.is_grad_enabled()
            assert kwargs['latents'].dtype == torch.float16
            assert kwargs['generator'].initial_seed() == 2718
            assert (kwargs['num_inference_steps'], kwargs['guidance_scale'], kwargs['height'], kwargs['width']) == (1, 0.0, 512, 512)
            return torch.zeros((1, 3, 512, 512))
    def generate(z, prompt):
        return z * 0.01
    rewards = {name: (lambda x, prompt: (x ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    original = real.atomic
    def crash(path, data, **kwargs):
        if path == root / 'records' / real.key_name(key):
            raise OSError('simulated interruption')
        return original(path, data, **kwargs)
    monkeypatch.setattr(real, 'atomic', crash)
    with pytest.raises(OSError, match='interruption'):
        real.capture_generated_pair(root, setup.manifest, setup.provenance, key, setup.kwargs['initial_latent'],
            torch.ones(1, 3), Pipeline(), generate, lambda x: x, rewards, device='cpu', prior_trajectories=0,
            kind='synthetic', clock=setup.clock.now, sync=setup.clock.sync)
    monkeypatch.setattr(real, 'atomic', original)
    bundle = root / 'pairs' / real._bundle_name(key)
    assert set(p.name for p in bundle.iterdir()) == {'record.json', 'initial.npy', 'teacher.npy', 'output.npy', 'image.png', 'timing.json'}
    assert len(calls) == 1
    evidence = json.loads((bundle / 'timing.json').read_bytes())
    assert evidence['synthetic'] and evidence['seconds']['end_to_end'] == 2
    real._restore_bundles(root, root, setup.manifest, setup.provenance, {key})
    tensors, _ = real.read_record(root / 'records' / real.key_name(key), setup.manifest, key, setup.provenance)
    assert torch.equal(calls[0]['latents'].float(), tensors['optimized_latent'])
    restored = setup.root / 'restored'
    (restored / 'records').mkdir(parents=True)
    real._restore_bundles(root, restored, setup.manifest, setup.provenance, {key})
    assert (restored / 'records' / real.key_name(key)).read_bytes() == (bundle / 'record.json').read_bytes()
    (bundle / 'output.npy').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        real._restore_bundles(root, restored, setup.manifest, setup.provenance, {key})


def test_no_overwrite_and_cpu_measured_rejected(setup):
    setup.kwargs['evidence_path'].write_text('old')
    with pytest.raises(FileExistsError):
        timing.capture_pair(**setup.kwargs)
    assert setup.kwargs['evidence_path'].read_text() == 'old'
    with pytest.raises(RuntimeError, match='requires CUDA'):
        timing.measure_model_load(lambda: None, kind='measured', device='cpu')
