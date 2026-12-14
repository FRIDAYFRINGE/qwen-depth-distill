"""Unit tests for raw training stdout log parsing."""

from pathlib import Path

from parse_logs import parse_log_text, write_parsed_logs


def test_parse_ce_muon_log_pairs_val_and_detects_gaps(tmp_path: Path):
    sample = "\n".join(
        [
            "val ce: 14.9700 | val ppl: 3172368.46",
            "['love'] sample 0: love gibberish",
            "step:0 | ce: 15.0014 | gnorm_adam: 54.750 | gnorm_muon: 388.000 | lr_muon 8.0000e-06 | lr_adam 6.0000e-07 | time: 4806.02ms | tok/sec: 51135.89",
            "step:1 | ce: 14.8216 | gnorm_adam: 55.750 | gnorm_muon: 386.000 | lr_muon 1.6000e-05 | lr_adam 1.2000e-06 | time: 2843.73ms | tok/sec: 86421.74",
            "val ce: 6.5014 | val ppl: 666.07",
            "step:50 | ce: 6.4100 | gnorm_adam: 4.100 | gnorm_muon: 2.200 | lr_muon 1.0000e-03 | lr_adam 7.5000e-05 | time: 2830.00ms | tok/sec: 86840.00",
        ]
    )
    parsed = parse_log_text(sample)
    assert parsed["kind"] == "ce_muon"
    assert len(parsed["train_rows"]) == 3
    assert [(r["step"], r["val_ce"]) for r in parsed["val_rows"]] == [("0", "14.9700"), ("50", "6.5014")]
    assert len(parsed["missing_steps"]) == 48  # steps 2..49

    train_p, val_p = write_parsed_logs(parsed, tmp_path)
    assert train_p.exists() and val_p.exists()


def test_parse_kd_log():
    sample = "\n".join(
        [
            "val ce: 14.9796 | val kl: 12.3306 | val total: 27.3102",
            "step:0 | ce: 14.9364 | kl: 12.3209 | total: 27.2574 | gnorm: 773.365 | lr 1.5000e-06 | time: 12595.17ms | tok/sec: 10406.53",
            "step:1 | ce: 14.7000 | kl: 12.1000 | total: 26.8000 | gnorm: 400.000 | lr 3.0000e-06 | time: 2612.00ms | tok/sec: 50180.00",
        ]
    )
    parsed = parse_log_text(sample)
    assert parsed["kind"] == "kd"
    assert parsed["missing_steps"] == []
    assert parsed["val_rows"] == [
        {"step": "0", "val_ce": "14.9796", "val_kl": "12.3306", "val_total": "27.3102"}
    ]
