from devagent.cli import main


def test_cli_without_task(capsys):
    # run the cli without arguments
    main([])

    # capture terminal output
    captured = capsys.readouterr()

    assert "DevAgent is ready." in captured.out


def test_cli_with_task(capsys):
    # run the cli with a task
    main(["Fix the login bug"])

    # capture terminal output
    captured = capsys.readouterr()

    assert "Task received: Fix the login bug" in captured.out