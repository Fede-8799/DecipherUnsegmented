"""Record the original suite verbatim and fail if the documented exception set drifts."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
FAILURES = {
    ("aligned_corpus/corpus_test.py::TestUnsegmentedSentence::test_basic", "segmented_content"),
    ("aligned_corpus/corpus_test.py::TestAlignedSentence::test_to_unsegmented", "unexpected keyword argument 'is_ipa'"),
    ("aligned_corpus/ipa_sequence_test.py::TestIpaSequence::test_basic", "0 != 3"),
    ("model/modules_test.py::TestPredictor::test_predictor_new_style", 'Name("'),
}
FAILURES.update((f"ipa/process_test.py::TestSegment::{name}", "KeyError: 'use_atomic_ipa'")
                for name in ("test_basic", "test_broken_segment", "test_cv_list", "test_getitem",
                             "test_gold_tag_seq", "test_noisy", "test_str", "test_to_span"))
FAILURES.add(("ipa/process_test.py::TestSegmentX::test_basic", "KeyError: 'use_atomic_ipa'"))
FAILURES.update((f"ipa/process_test.py::TestSegmentWindow::{name}", "KeyError: 'use_atomic_ipa'")
                for name in ("test_basic", "test_broken_segment", "test_cv_list",
                             "test_get_segmentation_from_tags", "test_getitem", "test_gold_tag_seq",
                             "test_noisy", "test_perturb_n_times", "test_perturb_shift",
                             "test_perturb_swap", "test_to_segmentation"))


def record(command, directory, env, log):
    process = subprocess.run([sys.executable, *command], cwd=directory, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write_text(process.stdout, encoding="utf-8")
    print(f"{log.name} exit code {process.returncode}", flush=True)
    return process


def check_original(process):
    output = process.stdout
    failed = set(re.findall(r"(?m)^FAILED xib/(\S+)", output))
    errors = re.findall(r"(?m)^ERROR xib/(\S+)", output)
    assert process.returncode == 1 or process.returncode == 2
    assert failed == {test for test, _ in FAILURES}, output
    assert errors == ["data_loader_test.py"], output
    assert "No module named 'xib.data_loader'" in output, output
    for test, reason in FAILURES:
        filename, class_name, method = test.split("::")
        label = re.escape(f"{class_name}.{method}")
        result = re.search(r"(?ms)^_+ " + label + r" _+\n(.*?)(?=^_+ |^=+|\Z)", output)
        assert result and reason in result.group(1), (filename, test, reason)
    assert re.search(r"24 failed, 13 passed, (?:\d+ warnings?, )?1 error", output), output


def main(work, out):
    out.mkdir()
    roots = {"original": work / "upstream/xib", "patched": work / "xib"}
    dep = work / "upstream/dev_misc"
    for label, source in roots.items():
        env = dict(os.environ, PYTHONPATH=f"{source}{os.pathsep}{dep}", PYTHONHASHSEED="0",
                   CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2")
        upstream = record(["-m", "pytest", "-q", "--tb=short", "--continue-on-collection-errors", "xib"],
                          source, env, out / f"{label}-original-suite.log")
        check_original(upstream)
        audit = record([str(HERE / "audit_api.py")], source, env, out / f"{label}-api-audit.log")
        if label == "original":
            assert audit.returncode == 1
            assert "FAILED (errors=2)" in audit.stdout
            assert "unhashable type: 'set'" in audit.stdout and "name 'lang' is not defined" in audit.stdout
            continue
        assert audit.returncode == 0 and "Ran 5 tests" in audit.stdout, audit.stdout
        patches = record(["-m", "pytest", "-q", str(HERE / "test_tacl_patches.py")],
                         source, env, out / "patch-regressions.log")
        assert patches.returncode == 0 and "3 passed" in patches.stdout, patches.stdout
        pilot_metric = record(["-m", "pytest", "-q", str(HERE / "test_gothic_pilot_metric.py")],
                              source, env, out / "pilot-metric-regression.log")
        assert pilot_metric.returncode == 0 and "1 passed" in pilot_metric.stdout, pilot_metric.stdout
        for name, extra in (("smoke", []), ("smoke-permuted", ["--permute-gold"])):
            smoke = record([str(HERE / "smoke_final_pgm.py"), str(out / name), *extra],
                           source, env, out / f"{name}.log")
            assert smoke.returncode == 0, smoke.stdout

    def validate_isolation():
        def run(name):
            path = out / name
            result = json.loads((path / "result.json").read_text(encoding="utf-8"))
            state = torch.load(path / "run/saved.0_1.latest", map_location="cpu")["model"]
            return result["training"], state

        a_metrics, a_state = run("smoke")
        b_metrics, b_state = run("smoke-permuted")
        assert a_metrics == b_metrics and a_state.keys() == b_state.keys()
        assert all(torch.equal(a_state[k], b_state[k]) for k in a_state)
        a_gold = (out / "smoke/fixture/synthetic.tsv").read_bytes()
        b_gold = (out / "smoke-permuted/fixture/synthetic.tsv").read_bytes()
        assert a_gold != b_gold
        return len(a_state)

    original_test_hashes = subprocess.check_output(
        ["git", "-C", str(roots["patched"]), "diff", "--name-only", "HEAD"], text=True).splitlines()
    assert set(original_test_hashes) == {"xib/aligned_corpus/corpus.py", "xib/aligned_corpus/ipa_sequence.py"}
    report = {"status": "passed",
              "original_suite": {"passed": 13, "failed": 24, "collection_errors": 1,
                                 "same_failures_before_and_after": True},
              "independent_api_checks_passed": 5, "patch_regression_checks_passed": 3,
              "pilot_metric_regression_checks_passed": 1,
              "gold_permutation_bitwise_identical_model_tensors": validate_isolation(),
              "changed_upstream_paths": sorted(original_test_hashes)}
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    (out / "validation.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} WORK_DIR OUTPUT_DIR")
    main(*(Path(value).resolve() for value in sys.argv[1:]))
