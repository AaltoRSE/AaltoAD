from AaltoAD import run_experiment
import torch
import csv
import json
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
import pandas as pd


def test_save_and_load_model(tmp_path):
    """ Test saving and loading a model works correctly.
    """
    dataset_name = 'synthetic'
    model_name = 'LSTM_Univariate'
    model, optimizer, scheduler, epoch, accuracy_list, applied_hyperparams, _ = run_experiment.load_model(
        model_name, 1, dataset_name, retrain=True, test=False, root_path=str(tmp_path)+'/'
    )
    # Save the model
    run_experiment.save_model(model, optimizer, scheduler, epoch, accuracy_list, model_name, dataset_name, root_path=str(tmp_path)+'/')

    print(f"Files in tmp_path: {list(tmp_path.rglob('*'))}")

    # Load the model again
    loaded_model, loaded_optimizer, loaded_scheduler, loaded_epoch, loaded_accuracy_list, _, _ = run_experiment.load_model(
        model_name, 1, dataset_name, retrain=False, test=True, root_path=str(tmp_path)+'/'
    )

    # Check that the loaded model has the same state_dict as the original
    for param_tensor in model.state_dict():
        assert torch.equal(model.state_dict()[param_tensor], loaded_model.state_dict()[param_tensor])

    # Check that other components are also correctly loaded
    assert epoch == loaded_epoch
    assert accuracy_list == loaded_accuracy_list


def test_load_model_retrain_flag(tmp_path):
    """Test that retrain flag prevents loading existing checkpoint."""
    dataset_name = 'synthetic'
    model_name = 'LSTM_Univariate'

    # Create and save a model
    model, optimizer, scheduler, epoch, accuracy_list, _, _ = run_experiment.load_model(
        model_name, 1, dataset_name, retrain=True, test=False, root_path=str(tmp_path)+'/'
    )
    run_experiment.save_model(model, optimizer, scheduler, 5, [(0.1, 0.001)], model_name, dataset_name, root_path=str(tmp_path)+'/')

    # Load with retrain=True should create new model (epoch=-1)
    model_retrain, _, _, epoch_retrain, acc_retrain, _, _ = run_experiment.load_model(
        model_name, 1, dataset_name, retrain=True, test=False, root_path=str(tmp_path)+'/'
    )
    assert epoch_retrain == -1
    assert acc_retrain == []


def test_load_model_with_hyperparameters():
    """Test that hyperparameters are applied when loading model."""
    dataset_name = 'synthetic'
    model_name = 'TranAD'

    # Create hyperparams JSON string
    hyperparams = json.dumps({
        'learning_rate': 0.005,
        'batch_size': 64
    })

    model, optimizer, scheduler, epoch, accuracy_list, applied_hyperparams, _ = run_experiment.load_model(
        model_name, 5, dataset_name, retrain=True, test=False, hyperparams_str=hyperparams
    )

    # Verify hyperparameters were applied
    assert 'learning_rate' in applied_hyperparams
    assert 'batch_size' in applied_hyperparams
    assert model.lr == 0.005
    assert model.batch == 64


def test_append_benchmark_row_creates_file(tmp_path):
    """Test that append_benchmark_row creates CSV file with header."""
    bench_path = tmp_path / 'benchmarks.csv'

    result_dict = {
        'pot': {'precision': 0.85, 'recall': 0.90, 'ROC/AUC': 0.95, 'F1': 0.87},
        'oracle': {'precision': 0.88, 'recall': 0.93, 'F1': 0.90, 'threshold': 0.42},
    }

    run_experiment.append_benchmark_row('TranAD', 'TOL', result_dict, bench_path=str(bench_path))

    # Verify file exists
    assert bench_path.exists()

    # Verify contents
    with open(bench_path, 'r') as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert len(rows) == 2  # header + 1 data row
        assert rows[0] == ['model', 'dataset',
                           'pot_precision', 'pot_recall', 'pot_AUC', 'pot_f1',
                           'oracle_precision', 'oracle_recall', 'oracle_f1', 'oracle_threshold']
        assert rows[1] == ['TranAD', 'TOL', '0.85', '0.9', '0.95', '0.87',
                           '0.88', '0.93', '0.9', '0.42']


def test_append_benchmark_row_appends_to_existing(tmp_path):
    """Test that append_benchmark_row appends to existing file without duplicating header."""
    bench_path = tmp_path / 'benchmarks.csv'

    # Create first entry
    result1 = {'pot': {'precision': 0.85, 'recall': 0.90, 'ROC/AUC': 0.95, 'F1': 0.87},
               'oracle': {'precision': 0.86, 'recall': 0.91, 'F1': 0.88, 'threshold': 0.5}}
    run_experiment.append_benchmark_row('TranAD', 'TOL', result1, bench_path=str(bench_path))

    # Append second entry
    result2 = {'pot': {'precision': 0.88, 'recall': 0.92, 'ROC/AUC': 0.96, 'F1': 0.90},
               'oracle': {'precision': 0.89, 'recall': 0.93, 'F1': 0.91, 'threshold': 0.6}}
    run_experiment.append_benchmark_row('USAD', 'MSL', result2, bench_path=str(bench_path))

    # Verify contents
    with open(bench_path, 'r') as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert len(rows) == 3  # header + 2 data rows
        assert rows[0][:2] == ['model', 'dataset']
        assert rows[1][0] == 'TranAD'
        assert rows[2][0] == 'USAD'


def test_append_benchmark_row_handles_missing_values(tmp_path):
    """Test that append_benchmark_row handles missing values gracefully."""
    bench_path = tmp_path / 'benchmarks.csv'

    result_dict = {
        'pot': {'precision': 0.85},  # missing recall, ROC/AUC, f1; oracle absent entirely
    }

    run_experiment.append_benchmark_row('TranAD', 'TOL', result_dict, bench_path=str(bench_path))

    # Verify file exists and handles None values
    assert bench_path.exists()
    with open(bench_path, 'r') as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert len(rows) == 2
        assert rows[1][2] == '0.85'  # pot_precision
        assert rows[1][3] == ''      # pot_recall missing


@patch('AaltoAD.run_experiment.load_model')
@patch('AaltoAD.utils.load_dataset')
@patch('AaltoAD.utils.convert_to_windows')
@patch('AaltoAD.utils.load_timestamps')
@patch('AaltoAD.diagnosis.hit_att')
@patch('AaltoAD.diagnosis.ndcg')
@patch('AaltoAD.utils.get_git_hash')
def test_run_experiment_basic(mock_git_hash, mock_ndcg, mock_hit_att,
                               mock_load_timestamps, mock_convert_to_windows, mock_load_dataset, mock_load_model, tmp_path, monkeypatch):
    """Test run_experiment function with mocked models."""
    monkeypatch.chdir(tmp_path)

    # Setup mocks
    mock_git_hash.return_value = 'abc123'
    # run_experiment trims timestamps by n_window and calls reset_index, so return a Series
    mock_load_timestamps.return_value = pd.Series(np.arange(50))

    # Create mock model
    mock_model = Mock(spec=['name', 'lr', 'batch', 'n_window', 'eval', 'eval_step', 'epochs', 'weight_decay'])
    mock_model.name = 'AaltoAD'
    mock_model.lr = 0.001
    mock_model.batch = 128
    mock_model.n_window = 10
    mock_optimizer = Mock()
    mock_scheduler = Mock()

    mock_load_model.return_value = (mock_model, mock_optimizer, mock_scheduler, -1, [], {}, 'default')

    # Create mock data (load_dataset returns arrays/tensors, not loaders)
    train_data = torch.randn(100, 5).numpy()
    test_data = torch.randn(50, 5).numpy()
    labels = np.random.randint(0, 2, (50, 5))
    # The calibration scores are written for the report's threshold fitting.
    calib_data = torch.randn(100, 5).numpy()

    mock_load_dataset.return_value = (train_data, test_data, labels, calib_data)

    # Mock convert_to_windows faithfully: the real function drops the first
    # n_window positions of each split (no padding), so 50 -> 40, 100 -> 90 rows.
    mock_convert_to_windows.side_effect = lambda data, model, *args: (
        torch.from_numpy(data[model.n_window:]) if isinstance(data, np.ndarray) else data
    )

    # Mock eval_step to return loss and predictions
    # Since test=True, no training calls, only testing, train loss and calib loss.
    # Shapes match the windowed data: 50-10=40 test rows, 100-10=90 train and calib rows.
    mock_model.eval_step = Mock(side_effect=[
        (np.random.rand(40, 5), np.random.rand(40, 5)),   # test
        (np.random.rand(90, 5), np.random.rand(90, 5)),   # train loss
        (np.random.rand(90, 5), np.random.rand(90, 5)),   # calib loss
    ])

    mock_hit_att.return_value = {'hit_rate': 0.80}
    mock_ndcg.return_value = {'ndcg': 0.75}

    # Run experiment in test mode (no training)
    result = run_experiment.run_experiment('TranAD', 'TOL', test=True)

    # The main run calculates no threshold metrics; the report does.
    for block in ('pot', 'pot_expanded', 'oracle', 'oracle_expanded',
                  'conformal', 'conformal_expanded'):
        assert block not in result
    assert result['hit_rate'] == 0.80
    assert result['ndcg'] == 0.75
    assert result['git_hash'] == 'abc123'
    assert result['model'] == 'TranAD'
    assert result['dataset'] == 'TOL'

    # Verify results file was created
    results_file = tmp_path / 'results' / 'TOL' / 'TranAD_results.json'
    assert results_file.exists()

    # The labels CSV holds the scores and labels, no threshold predictions.
    labels_csv = pd.read_csv(tmp_path / 'results' / 'TOL' / 'TranAD_expNone_labels.csv')
    assert list(labels_csv.columns) == ['timestamp', 'ground_truth', 'prediction_error']


@patch('AaltoAD.run_experiment.load_model')
@patch('AaltoAD.utils.load_dataset')
@patch('AaltoAD.utils.convert_to_windows')
@patch('AaltoAD.utils.load_timestamps')
@patch('AaltoAD.run_experiment.save_model')
@patch('AaltoAD.diagnosis.hit_att')
@patch('AaltoAD.diagnosis.ndcg')
@patch('AaltoAD.utils.get_git_hash')
def test_run_experiment_withtrain_steping(mock_git_hash, mock_ndcg, mock_hit_att,
                                      mock_save_model, mock_load_timestamps,
                                      mock_convert_to_windows, mock_load_dataset, mock_load_model, tmp_path, monkeypatch):
    """Test run_experiment with training enabled."""
    monkeypatch.chdir(tmp_path)

    # Setup mocks
    mock_git_hash.return_value = 'def456'
    # run_experiment trims timestamps by n_window and calls reset_index, so return a Series
    mock_load_timestamps.return_value = pd.Series(np.arange(50))

    mock_model = Mock(spec=['name', 'lr', 'n_window', 'train_step', 'train', 'eval', 'eval_step', 'epochs', 'weight_decay'])
    mock_model.name = 'USAD'
    mock_model.lr = 0.001
    mock_model.n_window = 10
    mock_model.epochs = 5
    mock_model.weight_decay = 1e-5
    mock_optimizer = Mock()
    # The training loop reads the current learning rate from the optimizer each epoch.
    mock_optimizer.param_groups = [{'lr': 0.001}]
    mock_scheduler = Mock()

    mock_load_model.return_value = (mock_model, mock_optimizer, mock_scheduler, -1, [], {'lr': 0.001}, 'default')

    train_data = torch.randn(100, 5).numpy()
    test_data = torch.randn(50, 5).numpy()
    labels = np.random.randint(0, 2, (50, 5))
    # The calibration scores are written for the report's threshold fitting.
    calib_data = torch.randn(100, 5).numpy()

    mock_load_dataset.return_value = (train_data, test_data, labels, calib_data)

    # Mock convert_to_windows faithfully: the real function drops the first
    # n_window positions of each split (no padding), so 50 -> 40, 100 -> 90 rows.
    mock_convert_to_windows.side_effect = lambda data, model, *args: (
        torch.from_numpy(data[model.n_window:]) if isinstance(data, np.ndarray) else data
    )

    # Mock train_step for training (5 epochs). eval_step is called for the calib
    # loss after every epoch and then for test, train and calib loss, so it
    # returns arrays sized to the windowed segment it is given.
    training_returns = [(0.5 - i*0.1, 0.001 - i*0.0001) for i in range(5)]
    mock_model.train_step = Mock(side_effect=training_returns)
    mock_model.eval_step = Mock(side_effect=lambda epoch, segment, *args: (
        np.random.rand(len(segment), 5), np.random.rand(len(segment), 5)
    ))

    mock_hit_att.return_value = {'hit_rate': 0.85}
    mock_ndcg.return_value = {'ndcg': 0.78}

    # Run experiment with training
    result = run_experiment.run_experiment('USAD', 'MSL', test=False)

    # Verify training was performed
    assert mock_model.train_step.call_count >= 5  # at least 5 training epochs
    assert mock_save_model.called

    # Verify results schema
    assert 'pot' not in result
    assert result['git_hash'] == 'def456'
    assert result['applied_hyperparameters'] == {'lr': 0.001}


@patch('AaltoAD.merlin.run_merlin')
@patch('AaltoAD.utils.load_dataset')
@patch('AaltoAD.run_experiment.append_benchmark_row')
def test_run_experiment_merlin(mock_append, mock_load_dataset, mock_run_merlin, tmp_path, monkeypatch):
    """Test run_experiment with MERLIN model (special case)."""
    monkeypatch.chdir(tmp_path)

    # Setup mocks
    train_data = torch.randn(100, 5).numpy()
    test_data = torch.randn(50, 5).numpy()
    labels = np.random.randint(0, 2, (50, 5))

    mock_load_dataset.return_value = (train_data, test_data, labels, None)

    merlin_result = {'precision': 0.82, 'recall': 0.88, 'ROC/AUC': 0.91, 'F1': 0.85}
    mock_run_merlin.return_value = merlin_result

    # Run experiment with MERLIN
    result = run_experiment.run_experiment('MERLIN', 'TOL')

    # Verify MERLIN was called
    assert mock_run_merlin.called
    assert result == merlin_result
    assert mock_append.called


@patch('AaltoAD.run_experiment.load_model')
@patch('AaltoAD.utils.load_dataset')
@patch('AaltoAD.utils.convert_to_windows')
@patch('AaltoAD.utils.load_timestamps')
@patch('AaltoAD.diagnosis.hit_att')
@patch('AaltoAD.diagnosis.ndcg')
@patch('AaltoAD.utils.get_git_hash')
def test_run_experiment_with_experiment_index(mock_git_hash, mock_ndcg, mock_hit_att,
                                              mock_load_timestamps, mock_convert_to_windows, mock_load_dataset, mock_load_model,
                                              tmp_path, monkeypatch):
    """Test run_experiment with experiment_index parameter."""
    monkeypatch.chdir(tmp_path)

    # Setup mocks (simplified)
    mock_git_hash.return_value = 'xyz789'
    mock_model = Mock(spec=['name', 'n_window', 'eval', 'eval_step', 'epochs', 'weight_decay'])
    mock_model.name = 'AaltoAD'
    mock_model.n_window = 10
    mock_load_model.return_value = (mock_model, Mock(), Mock(), -1, [], {}, 'default')
    # run_experiment trims timestamps by n_window and calls reset_index, so return a Series
    mock_load_timestamps.return_value = pd.Series(np.arange(50))

    train_data = torch.randn(100, 5).numpy()
    test_data = torch.randn(50, 5).numpy()
    labels = np.random.randint(0, 2, (50, 5))
    # The calibration scores are written for the report's threshold fitting.
    calib_data = torch.randn(100, 5).numpy()
    mock_load_dataset.return_value = (train_data, test_data, labels, calib_data)

    # Mock convert_to_windows faithfully: the real function drops the first
    # n_window positions of each split (no padding), so 50 -> 40, 100 -> 90 rows.
    mock_convert_to_windows.side_effect = lambda data, model, *args: (
        torch.from_numpy(data[model.n_window:]) if isinstance(data, np.ndarray) else data
    )

    # eval_step shapes match the windowed data: 50-10=40 test, 100-10=90 train and calib rows.
    mock_model.eval_step = Mock(side_effect=[
        (np.random.rand(40, 5), np.random.rand(40, 5)),   # test
        (np.random.rand(90, 5), np.random.rand(90, 5)),   # train loss
        (np.random.rand(90, 5), np.random.rand(90, 5)),   # calib loss
    ])

    mock_hit_att.return_value = {'hit_rate': 0.80}
    mock_ndcg.return_value = {'ndcg': 0.75}

    # Run with experiment_id
    result = run_experiment.run_experiment('TranAD', 'TOL', experiment_id=42, test=True)

    # Verify experiment_id is in result
    assert result['experiment_id'] == 42

    # Verify results file includes experiment index in filename
    results_file = tmp_path / 'results' / 'TOL' / 'TranAD_exp42_results.json'
    assert results_file.exists()


@patch('AaltoAD.run_experiment.run_experiment')
@patch('AaltoAD.constants.initialize')
@patch('importlib.reload')
def test_run_all_basic(mock_reload, mock_init, mock_run_experiment, tmp_path, monkeypatch):
    """Test run_all function with basic setup."""
    monkeypatch.chdir(tmp_path)

    # Create processed data directory structure
    processed_dir = tmp_path / 'processed'
    (processed_dir / 'TOL').mkdir(parents=True)
    (processed_dir / 'MSL').mkdir(parents=True)

    # Mock run_experiment to return results
    mock_run_experiment.side_effect = [
        {'precision': 0.85, 'recall': 0.90, 'ROC/AUC': 0.95, 'F1': 0.87},
        {'precision': 0.88, 'recall': 0.92, 'ROC/AUC': 0.96, 'F1': 0.90},
    ]

    # Run all with specific models and datasets
    summary, report = run_experiment.run_all(
        models_list=['TranAD'],
        datasets_list=['TOL', 'MSL']
    )

    # Verify experiments were run
    assert len(summary) == 2
    assert ('TranAD', 'TOL') in summary
    assert ('TranAD', 'MSL') in summary

    # Verify report DataFrame
    assert len(report) == 2
    assert 'model' in report.columns
    assert 'dataset' in report.columns
    assert 'precision' in report.columns


@patch('AaltoAD.run_experiment.run_experiment')
@patch('AaltoAD.constants.initialize')
@patch('importlib.reload')
def test_run_all_skip_existing(mock_reload, mock_init, mock_run_experiment, tmp_path, monkeypatch):
    """Test run_all skips experiments already in benchmarks.csv."""
    monkeypatch.chdir(tmp_path)

    # Create processed data directory
    processed_dir = tmp_path / 'processed'
    (processed_dir / 'TOL').mkdir(parents=True)

    # Create existing benchmarks.csv with one entry
    results_dir = tmp_path / 'results'
    results_dir.mkdir()
    bench_file = results_dir / 'benchmarks.csv'
    with open(bench_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'dataset', 'precision', 'recall', 'AUC', 'f1'])
        writer.writerow(['TranAD', 'TOL', '0.85', '0.90', '0.95', '0.87'])

    # Run all - should skip TranAD on TOL
    summary, report = run_experiment.run_all(
        models_list=['TranAD'],
        datasets_list=['TOL']
    )

    # Verify experiment was skipped (run_experiment not called)
    assert not mock_run_experiment.called
    assert len(summary) == 0


@patch('AaltoAD.run_experiment.run_experiment')
@patch('AaltoAD.constants.initialize')
@patch('importlib.reload')
def test_run_all_with_retrain(mock_reload, mock_init, mock_run_experiment, tmp_path, monkeypatch):
    """Test run_all with retrain flag ignores existing benchmarks."""
    monkeypatch.chdir(tmp_path)

    # Create processed data directory
    processed_dir = tmp_path / 'processed'
    (processed_dir / 'TOL').mkdir(parents=True)

    # Create existing benchmarks.csv
    results_dir = tmp_path / 'results'
    results_dir.mkdir()
    bench_file = results_dir / 'benchmarks.csv'
    with open(bench_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'dataset', 'precision', 'recall', 'AUC', 'f1'])
        writer.writerow(['TranAD', 'TOL', '0.85', '0.90', '0.95', '0.87'])

    mock_run_experiment.return_value = {'precision': 0.88, 'recall': 0.92, 'ROC/AUC': 0.96, 'F1': 0.90}

    # Create mock args object with retrain=True
    args_obj = SimpleNamespace(retrain=True)

    # Run all with retrain flag
    summary, report = run_experiment.run_all(
        models_list=['TranAD'],
        datasets_list=['TOL'],
        args_obj=args_obj
    )

    # Verify experiment was NOT skipped
    assert mock_run_experiment.called
    assert len(summary) == 1


@patch('AaltoAD.run_experiment.run_experiment')
@patch('AaltoAD.constants.initialize')
@patch('importlib.reload')
def test_run_all_handles_errors(mock_reload, mock_init, mock_run_experiment, tmp_path, monkeypatch):
    """Test run_all handles exceptions in run_experiment."""
    monkeypatch.chdir(tmp_path)

    # Create processed data directory
    processed_dir = tmp_path / 'processed'
    (processed_dir / 'TOL').mkdir(parents=True)

    # Mock run_experiment to raise exception
    mock_run_experiment.side_effect = ValueError("Test error")

    # Run all - should not crash
    summary, report = run_experiment.run_all(
        models_list=['TranAD'],
        datasets_list=['TOL']
    )

    # Verify error was captured
    assert ('TranAD', 'TOL') in summary
    assert 'error' in summary[('TranAD', 'TOL')]
    assert 'Test error' in str(summary[('TranAD', 'TOL')])


# ---------------------------------------------------------------------------
# worker child processes
# ---------------------------------------------------------------------------

class _FakeProcess:
    """Stands in for a multiprocessing.Process that ends with a given exit code."""

    def __init__(self, exitcode):
        self.exitcode = exitcode

    def start(self):
        pass

    def join(self):
        pass


def _fake_context(exitcode):
    return SimpleNamespace(Process=lambda target, args: _FakeProcess(exitcode))


def test_run_in_child_process_records_killed_child(tmp_path, monkeypatch):
    from AaltoAD import experiments
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiments.multiprocessing, "get_context",
                        lambda method: _fake_context(-9))
    assert not experiments._run_in_child_process("ds", "Model", "1.0", {"lr": 1}, False)
    with open(experiments.get_result_path("ds", "Model", "1.0")) as f:
        marker = json.load(f)
    assert marker["status"] == "failed"
    assert "SIGKILL" in marker["error"] and "out of memory" in marker["error"]


def test_run_in_child_process_success_writes_no_marker(tmp_path, monkeypatch):
    from AaltoAD import experiments
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiments.multiprocessing, "get_context",
                        lambda method: _fake_context(0))
    assert experiments._run_in_child_process("ds", "Model", "1.0", {}, False)
    assert experiments.has_matching_result("ds", "Model", "1.0") is None
