"""CLI-level safeguards for the cost/tuning phases; no CUDA allocation."""
import importlib.util
from pathlib import Path
import sys
import pytest

ROOT=Path('/data1/mlhomework')


@pytest.mark.parametrize('purpose',['pilot','tune','formal'])
def test_full_dataset_phases_reject_truncated_training(monkeypatch,purpose):
    spec=importlib.util.spec_from_file_location('stage3_entry',ROOT/'scripts/run_experiment.py')
    entry=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(sys,'argv',['run_experiment.py','--model','SASRecCE','--run_id','must_not_be_created',
                                   '--purpose',purpose,'--max_train_samples','128'])
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code==2
    assert not (ROOT/'runs/must_not_be_created').exists()


@pytest.mark.parametrize('purpose',['smoke','pilot','tune'])
def test_nonformal_phases_reject_test_evaluation(monkeypatch,purpose):
    spec=importlib.util.spec_from_file_location('stage3_entry',ROOT/'scripts/run_experiment.py')
    entry=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(sys,'argv',['run_experiment.py','--model','SASRecCE','--run_id','must_not_be_created',
                                   '--purpose',purpose,'--evaluate_test'])
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code==2
    assert not (ROOT/'runs/must_not_be_created').exists()
