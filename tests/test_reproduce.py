from hwm.reproduce import BenchmarkConfig, run


def test_quick_reproduction_runs_through_stable_worldmodel():
    result = run(
        BenchmarkConfig(
            trials=2,
            max_steps=3,
            execute=1,
            flat_samples=8,
            high_samples=8,
            low_samples=8,
            iterations=1,
        ),
        "cpu",
    )

    assert result["device"] == "cpu"
    assert result["flat"]["trials"] == 2
    assert result["hierarchical"]["trials"] == 2
    assert 0 <= result["flat"]["success_rate"] <= 1
    assert 0 <= result["hierarchical"]["success_rate"] <= 1
