import math
import os
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import List

from modules.Evaluation.TestRun import TestRun
from modules.console_colors import ULTRASINGER_HEAD, red_highlighted

test_output_folder = os.path.normpath(os.path.abspath(__file__ + "/../../evaluation/output"))

METRICS = (
    (
        "input_match_ratio",
        "Reference pitches matched",
        "Percent of pitched reference points reproduced at the same pitch.",
    ),
    (
        "output_match_ratio",
        "Generated pitches matching reference",
        "Percent of generated pitched points that match the reference.",
    ),
    (
        "no_pitch_where_should_be_pitch_ratio",
        "Missing output pitch",
        "Reference has a pitch, but the generated output does not.",
    ),
    (
        "pitch_where_should_be_no_pitch_ratio",
        "Unexpected output pitch",
        "Generated output has a pitch where the reference does not.",
    ),
)


def format_percentage(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.1%}"


def format_markdown_table(
    headers: tuple[str, ...],
    rows: List[tuple[str, ...]],
    right_aligned_columns: tuple[int, ...] = (),
) -> List[str]:
    cells = [
        tuple(cell.replace("|", r"\|").replace("\n", " ") for cell in row)
        for row in (headers, *rows)
    ]
    widths = [
        max([3] + [len(row[index]) for row in cells])
        for index in range(len(headers))
    ]

    def format_row(row: tuple[str, ...]) -> str:
        formatted_cells = [
            cell.rjust(widths[index])
            if index in right_aligned_columns
            else cell.ljust(widths[index])
            for index, cell in enumerate(row)
        ]
        return "| " + " | ".join(formatted_cells) + " |"

    separator = [
        "-" * (width - 1) + ":"
        if index in right_aligned_columns
        else "-" * width
        for index, width in enumerate(widths)
    ]
    return [
        format_row(cells[0]),
        format_row(tuple(separator)),
        *(format_row(row) for row in cells[1:]),
    ]


def main() -> None:
    """Main function"""
    Path(test_output_folder).mkdir(parents=True, exist_ok=True)

    test_runs: List[TestRun] = []
    for dir_entry in os.listdir(test_output_folder):
        test_run_folder = os.path.join(test_output_folder, dir_entry)
        test_run = find_test_run_result(test_run_folder)
        if test_run is None:
            continue

        test_runs.append(test_run)

    if len(test_runs) == 0:
        print(
            f"{ULTRASINGER_HEAD} {red_highlighted('Error!')} No test runs found in {test_output_folder}."
        )
        exit(1)

    print(f"{ULTRASINGER_HEAD} Running meta evaluation for {len(test_runs)} test runs")

    test_runs.sort(key=lambda run: run.name)
    successful_test_run_count = 0
    successful_song_count = 0
    total_song_count = 0
    report_lines = [
        "# UltraSinger Meta-Evaluation",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Runs found: {len(test_runs)}",
    ]
    report_lines.extend(["", "## Metrics", ""])
    report_lines.extend(
        format_markdown_table(
            ("Metric", "Meaning"),
            [(label, description) for _, label, description in METRICS],
        )
    )
    report_lines.extend(
        [
            "",
            "Percentages are averaged equally across successfully processed songs within each run.",
            "Transposition-adjusted metrics are omitted because the stored values are not currently reliable.",
            "",
            "## Runs",
            "",
        ]
    )
    console_run_summaries = []

    for test_run in test_runs:
        all_songs = test_run.tested_songs
        successful_songs = [song for song in test_run.tested_songs if song.success]
        failed_songs = [song for song in all_songs if not song.success]
        successful_song_count += len(successful_songs)
        total_song_count += len(all_songs)

        report_lines.extend(
            [
                f"### {test_run.name}",
                "",
                f"Successful songs: {len(successful_songs)}/{len(all_songs)}",
                "",
            ]
        )

        if not successful_songs:
            report_lines.extend(["No pitch metrics: every song in this run failed.", ""])
            console_run_summaries.append(
                f"{test_run.name}: 0/{len(all_songs)} songs succeeded (skipped)"
            )
            if failed_songs:
                report_lines.extend(
                    [
                        "Failed songs:",
                        *(
                            f"- {os.path.basename(song.input_path)}"
                            for song in failed_songs
                        ),
                        "",
                        "Failure details are in the UltraSingerEvaluation console output.",
                        "",
                    ]
                )
            continue

        successful_test_run_count += 1
        averages = {
            field: fmean(getattr(song, field) for song in successful_songs)
            for field, _, _ in METRICS
        }
        console_run_summaries.append(
            f"{test_run.name}: {len(successful_songs)}/{len(all_songs)} songs; "
            f"reference pitches matched: "
            f"{format_percentage(averages['input_match_ratio'])}; "
            f"generated pitches matching reference: "
            f"{format_percentage(averages['output_match_ratio'])}"
        )

        song_rows = []
        for song in successful_songs:
            song_rows.append(
                (
                    os.path.basename(song.input_path),
                    format_percentage(song.input_match_ratio),
                    format_percentage(song.output_match_ratio),
                    format_percentage(song.no_pitch_where_should_be_pitch_ratio),
                    format_percentage(song.pitch_where_should_be_no_pitch_ratio),
                )
            )
        song_rows.append(
            (
                "Average",
                format_percentage(averages["input_match_ratio"]),
                format_percentage(averages["output_match_ratio"]),
                format_percentage(averages["no_pitch_where_should_be_pitch_ratio"]),
                format_percentage(averages["pitch_where_should_be_no_pitch_ratio"]),
            )
        )
        report_lines.extend(
            format_markdown_table(
                (
                    "Song",
                    "Reference matched",
                    "Generated matched",
                    "Missing pitch",
                    "Unexpected pitch",
                ),
                song_rows,
                right_aligned_columns=(1, 2, 3, 4),
            )
        )
        report_lines.append("")

        if failed_songs:
            report_lines.extend(
                [
                    "Failed songs:",
                    *(
                        f"- {os.path.basename(song.input_path)}"
                        for song in failed_songs
                    ),
                    "",
                    "Failure details are in the UltraSingerEvaluation console output.",
                    "",
                ]
            )

    report_path = os.path.join(test_output_folder, "meta_evaluation.md")
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(report_lines))
        report_file.write("\n")

    print(
        f"{ULTRASINGER_HEAD} {successful_song_count}/{total_song_count} "
        f"song evaluations succeeded across {len(test_runs)} runs."
    )
    for summary in console_run_summaries:
        print(f"{ULTRASINGER_HEAD} {summary}")
    print(f"{ULTRASINGER_HEAD} Readable report saved to: {report_path}")

    if successful_test_run_count == 0:
        print(
            f"{ULTRASINGER_HEAD} {red_highlighted('Error!')} "
            "No successful test runs found."
        )
        exit(1)

    print("Done")


def find_test_run_result(test_run_folder) -> TestRun:
    if os.path.isdir(test_run_folder):
        for test_run_folder_item in os.listdir(test_run_folder):
            test_run_folder_item_path = os.path.join(
                test_run_folder, test_run_folder_item
            )
            if (
                os.path.isfile(test_run_folder_item_path)
                and test_run_folder_item == "run.json"
            ):
                test_run = None
                with open(test_run_folder_item_path) as file:
                    json = file.read()
                    test_run = TestRun.from_json(json)
                return test_run


if __name__ == "__main__":
    main()
