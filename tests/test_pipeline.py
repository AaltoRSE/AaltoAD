"""Full-pipeline check: every model and the report on the small generated dataset.

Each model is run once on `pipeline_check` (see
`AaltoAD.preprocessing.pipeline_check`) through `experiments.run_single_experiment`,
which trains, checkpoints, tests and writes the result files, and the report
is then generated from all results. This runs every code path once with the
data types and hyperparameter types a real sweep uses; it checks that nothing
breaks, not how well the models detect anything.
"""

import os

import pytest

from AaltoAD import constants, experiments, models
from AaltoAD.parser import parser
from AaltoAD.preprocessing.pipeline_check import NAME, load_pipeline_check
from AaltoAD.report import generate_report

# Small sizes so every model fits the short segments and runs in seconds;
# two epochs so epoch-dependent code (loss weights, the scheduler) runs.
# Every model in AaltoAD.models needs an entry.
SMALL = {"epochs": 2}
HYPERPARAMS = {
    "LSTM_Univariate": {**SMALL, "batch_size": 32},
    "Attention": {**SMALL, "n_window": 5},
    "LSTM_AE": {**SMALL, "n_hidden": 4, "sequence_length": 5, "batch_size": 32},
    "LSTM_AD": {**SMALL, "n_hidden": 4, "sequence_length": 5, "batch_size": 32},
    "DAGMM": {**SMALL, "n_window": 5},
    "OmniAnomaly": {**SMALL, "n_hidden": 8, "n_latent": 4},
    "USAD": {**SMALL, "n_window": 5},
    "MSCRED": {**SMALL, "n_window": 5},
    "CAE_M": {**SMALL, "n_window": 5},
    "MTAD_GAT": SMALL,
    "GDN": {**SMALL, "n_window": 5},
    "MAD_GAN": {**SMALL, "n_window": 5},
    "TranAD_Basic": {**SMALL, "n_window": 5, "batch_size": 32},
    "TranAD_Transformer": {**SMALL, "n_window": 5, "batch_size": 32},
    "TranAD_Adversarial": {**SMALL, "n_window": 5, "batch_size": 32},
    "TranAD_SelfConditioning": {**SMALL, "n_window": 5, "batch_size": 32},
    "TranAD": {**SMALL, "n_window": 5, "batch_size": 32},
    "STAGNN": {**SMALL, "n_window": 5, "batch_size": 32, "embed_dim": 8, "topk": 2,
               "graph_num_heads": 1},
    "SVM": {"nu": 0.1},
}
MODELS = [name for name in models.__all__ if name not in ("BaseModel", "TranADBase")]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run every model and the report in a temporary folder; yield {model: success}.

    The processed data, results, checkpoints and reports all go under the
    temporary folder: the working directory and `constants.output_folder`
    point there while the module runs.
    """
    root = tmp_path_factory.mktemp("pipeline")
    old_cwd, old_output = os.getcwd(), constants.output_folder
    os.chdir(root)
    constants.output_folder = str(root / "processed")
    try:
        load_pipeline_check(os.path.join(constants.output_folder, NAME))
        success = {
            model: experiments.run_single_experiment(
                NAME, model, "1.0", HYPERPARAMS.get(model, {})
            )
            for model in MODELS
            if model in HYPERPARAMS
        }
        generate_report(parser.parse_args(["--report", "--dataset", NAME]))
        yield root, success
    finally:
        os.chdir(old_cwd)
        constants.output_folder = old_output


def test_every_model_has_small_hyperparameters():
    assert sorted(set(MODELS) - set(HYPERPARAMS)) == []


@pytest.mark.parametrize("model", MODELS)
def test_model_runs_through_the_pipeline(pipeline, model):
    root, success = pipeline
    assert success.get(model), f"{model} failed; see the captured output"
    assert (root / "results" / NAME / f"{model}_exp1.0_labels.csv").exists()


def test_report_is_written(pipeline):
    root, _ = pipeline
    report = root / "reports" / NAME
    for name in ("report.html", "summary.csv", "prediction_errors.png", "plots/all_models.png"):
        assert (report / name).exists(), name
