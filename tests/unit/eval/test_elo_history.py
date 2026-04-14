from pathlib import Path

import pytest

from neuralchessengine.eval.elo_history import (
    MatchResultRecord,
    RatingPoint,
    append_match_records,
    append_rating_point,
    load_match_records,
    load_rating_points,
    write_elo_curve,
)


def test_append_match_records_preserves_existing_games(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "match_results.jsonl"
    append_match_records(
        jsonl_path,
        [
            MatchResultRecord(
                run_id="demo",
                round_index=1,
                opponent_kind="round0_anchor",
                candidate_checkpoint="planner-round-0001.pt",
                opponent_checkpoint="planner-round-0000.pt",
                start_fen="startpos",
                candidate_color="white",
                result="1-0",
                termination="checkmate",
                ply_count=17,
            )
        ],
    )
    append_match_records(
        jsonl_path,
        [
            MatchResultRecord(
                run_id="demo",
                round_index=1,
                opponent_kind="round0_anchor",
                candidate_checkpoint="planner-round-0001.pt",
                opponent_checkpoint="planner-round-0000.pt",
                start_fen="startpos",
                candidate_color="black",
                result="1/2-1/2",
                termination="stalemate",
                ply_count=42,
            )
        ],
    )

    records = load_match_records(jsonl_path)

    assert len(records) == 2
    assert {record.candidate_color for record in records} == {"white", "black"}


def test_load_match_records_ignores_blank_lines(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "match_results.jsonl"
    jsonl_path.write_text(
        '{"candidate_checkpoint":"planner-round-0001.pt","candidate_color":"white","opponent_checkpoint":"planner-round-0000.pt","opponent_kind":"round0_anchor","ply_count":17,"result":"1-0","round_index":1,"run_id":"demo","start_fen":"startpos","termination":"checkmate"}\n'
        "\n"
        '{"candidate_checkpoint":"planner-round-0001.pt","candidate_color":"black","opponent_checkpoint":"planner-round-0000.pt","opponent_kind":"round0_anchor","ply_count":42,"result":"1/2-1/2","round_index":1,"run_id":"demo","start_fen":"startpos","termination":"stalemate"}\n',
        encoding="utf-8",
    )

    records = load_match_records(jsonl_path)

    assert len(records) == 2
    assert records[1].candidate_color == "black"


def test_append_rating_point_preserves_existing_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "ratings.csv"
    append_rating_point(
        csv_path,
        RatingPoint(
            run_id="demo",
            round_index=0,
            checkpoint_path="planner-round-0000.pt",
            anchor_checkpoint_path="planner-round-0000.pt",
            metric_name="relative_elo_vs_round0",
            relative_elo_vs_round0=0.0,
            wins=0,
            draws=0,
            losses=0,
            games=0,
            score=0.5,
            opening_suite_name="default",
            device="cpu",
            steps=2,
        ),
    )
    append_rating_point(
        csv_path,
        RatingPoint(
            run_id="demo",
            round_index=1,
            checkpoint_path="planner-round-0001.pt",
            anchor_checkpoint_path="planner-round-0000.pt",
            metric_name="relative_elo_vs_round0",
            relative_elo_vs_round0=32.0,
            wins=3,
            draws=1,
            losses=2,
            games=6,
            score=3.5 / 6.0,
            opening_suite_name="default",
            device="cpu",
            steps=2,
        ),
    )

    rows = load_rating_points(csv_path)

    assert [row.round_index for row in rows] == [0, 1]
    assert rows[-1].relative_elo_vs_round0 == 32.0


def test_write_elo_curve_creates_png_from_csv_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "ratings.csv"
    png_path = tmp_path / "elo_curve.png"
    append_rating_point(
        csv_path,
        RatingPoint("demo", 0, "planner-round-0000.pt", "planner-round-0000.pt", "relative_elo_vs_round0", 0.0, 0, 0, 0, 0, 0.5, "default", "cpu", 2),
    )
    append_rating_point(
        csv_path,
        RatingPoint("demo", 1, "planner-round-0001.pt", "planner-round-0000.pt", "relative_elo_vs_round0", 48.5, 4, 0, 2, 6, 4 / 6, "default", "cpu", 2),
    )

    write_elo_curve(csv_path, png_path)

    assert png_path.is_file()
    assert png_path.stat().st_size > 0


def test_write_elo_curve_rejects_missing_points(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot plot Elo curve without rating points"):
        write_elo_curve(tmp_path / "ratings.csv", tmp_path / "elo_curve.png")
