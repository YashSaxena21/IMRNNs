import json

from imrnns import __version__
from imrnns.cli import build_parser, main


def test_cli_exposes_public_commands(capsys):
    parser = build_parser()
    help_text = parser.format_help()
    for command in ("info", "download", "upload", "cache", "train", "evaluate", "run"):
        assert command in help_text
    assert "reproduce" not in help_text
    assert "convert-checkpoint" not in help_text
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert f'"version": "{__version__}"' in output
    assert '"objective": "improvement-margin"' in output


def test_cli_training_defaults_match_validated_recipe():
    args = build_parser().parse_args(["train", "--dataset", "scifact", "--encoder", "minilm"])
    assert args.improvement_margin == 0.05
    assert args.num_negatives == 63
    assert args.epochs == 30
    assert args.patience == 7
    assert not hasattr(args, "loss")
    assert not hasattr(args, "modulation_mode")
    assert not hasattr(args, "optimizer")

    cache_args = build_parser().parse_args(["cache", "--dataset", "scifact", "--encoder", "minilm"])
    assert cache_args.num_negatives == 63
    assert not hasattr(cache_args, "negative_method")


def test_upload_command_forwards_options_without_interactive_login(monkeypatch, capsys):
    calls = []

    def upload(path, **kwargs):
        calls.append((str(path), kwargs))
        return {"status": "dry_run"}

    monkeypatch.setattr("imrnns.cli.upload_checkpoint", upload)
    assert main(["upload", "model.pt", "--dry-run", "--no-input", "--license", "apache-2.0", "--json"]) == 0
    assert calls[0][0] == "model.pt"
    assert calls[0][1]["dry_run"] is True
    assert calls[0][1]["interactive"] is False
    assert calls[0][1]["license"] == "apache-2.0"
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"


def test_training_upload_failure_preserves_completed_checkpoint(monkeypatch, tmp_path, capsys):
    checkpoint = tmp_path / "trained.pt"
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        checkpoint.write_bytes(b"saved checkpoint")
        return {"checkpoint": checkpoint, "evaluation": {"NDCG@10": 0.7}}

    def upload(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr("imrnns.cli.run", run)
    monkeypatch.setattr("imrnns.cli.upload_checkpoint", upload)
    assert main(["run", "--dataset", "scifact", "--encoder", "minilm", "--upload", "--no-input"]) == 2
    captured = capsys.readouterr()
    assert "no retraining is needed" in captured.err
    assert json.loads(captured.out)["checkpoint"] == str(checkpoint)
    assert checkpoint.read_bytes() == b"saved checkpoint"
    assert len(calls) == 1
    assert "upload" not in calls[0]


def test_training_upload_is_opt_in_and_returns_submission(monkeypatch, capsys):
    monkeypatch.setattr("imrnns.cli.train", lambda **kwargs: {"checkpoint": "model.pt"})
    calls = []

    def upload(*args, **kwargs):
        calls.append(kwargs)
        return {
            "status": "pending_review", "license": "cc-by-4.0",
            "pr_url": "https://huggingface.co/example/models/discussions/1",
            "load_example": "from imrnns import IMRNNAdapter\n\nadapter = ...",
        }

    monkeypatch.setattr("imrnns.cli.upload_checkpoint", upload)
    assert main(["train", "--dataset", "scifact", "--encoder", "minilm"]) == 0
    assert calls == []
    capsys.readouterr()
    assert main(["train", "--dataset", "scifact", "--encoder", "minilm", "--upload", "--no-input"]) == 0
    assert json.loads(capsys.readouterr().out)["upload"]["pr_url"]
    assert len(calls) == 1


def test_upload_default_output_has_a_copyable_loading_example(monkeypatch, capsys):
    example = 'from imrnns import IMRNNAdapter\n\nadapter = IMRNNAdapter.from_pretrained(filename="model.pt")'
    monkeypatch.setattr("imrnns.cli.upload_checkpoint", lambda *args, **kwargs: {
        "status": "pending_review", "license": "cc-by-4.0",
        "pr_url": "https://huggingface.co/example/models/discussions/1", "load_example": example,
    })
    assert main(["upload", "model.pt", "--no-input"]) == 0
    output = capsys.readouterr().out
    assert "Submission awaiting maintainer review:" in output
    assert example in output
    assert "\\n" not in output
