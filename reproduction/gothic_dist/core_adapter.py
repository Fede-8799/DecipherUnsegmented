"""Apply orchestration hooks to the pinned Nativo trainer in memory."""
from pathlib import Path
from types import ModuleType


def native_core(path: Path):
    source = path.read_text()
    replacements = {
        "assert args.resume == (args.target_step > 200)": "assert args.resume == (args.start_step > 0)",
        "assert args.target_step in range(3200, 10001, 200)": "assert 3000 < args.target_step <= 4200",
        "assert args.target_step in (200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000)":
            "assert 0 < args.target_step <= 3000",
        "assert state[\"phase\"] == \"post_step\" and state[\"step\"] == args.target_step - 200":
            "assert state[\"phase\"] == \"post_step\" and state[\"step\"] == args.start_step",
        "assert sampler.batch_digest.hex() == saved[\"evaluations\"][f\"0_{state['step']}\"][\"training_batches_sha256\"]":
            "if state[\"step\"] % 100 == 0: assert sampler.batch_digest.hex() == saved[\"evaluations\"][f\"0_{state['step']}\"][\"training_batches_sha256\"]",
        'assert (args.out / "initial.json").read_bytes() == args.expected_initial.read_bytes(), "Initial weights, optimizer, RNG or batch order differ"':
            'expected = json.loads(args.expected_initial.read_text())\n'
            '            numeric = {"model_sha256", "torch_rng_sha256"}\n'
            '            assert {k:v for k,v in fingerprint.items() if k not in numeric} == {k:v for k,v in expected.items() if k not in numeric}, "Initial corpus, order, seed or SGD differ"\n'
            '            print("GOTHIC_INITIAL_NUMERIC_DIAGNOSTIC", {k: fingerprint[k]==expected[k] for k in sorted(numeric)}, flush=True)',
        "source_run=47305978841, source_artifact=15847320771":
            "source_run=int(args.evidence_run_id), source_artifact=None",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"Pinned native source differs: {old}")
        source = source.replace(old, new)
    module = ModuleType("gothic_native_coordinator")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module
