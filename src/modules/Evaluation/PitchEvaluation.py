"""Pitch comparison helpers used by the evaluation workflow."""

from modules.Ultrastar.converter.ultrastar_converter import (
    get_end_time_from_ultrastar,
    get_start_time_from_ultrastar,
)
from modules.Ultrastar.ultrastar_txt import UltrastarTxtNoteTypeTag, UltrastarTxtValue

NO_PITCH = -1000
FREESTYLE = -1001


def map_to_datapoints(
    ultrastar_class: UltrastarTxtValue, step_size: int = 10
) -> list[int]:
    """Map UltraStar pitches to fixed-size time datapoints for comparison."""
    data = []

    previous_end_step = 0
    for pos, note_line in enumerate(ultrastar_class.UltrastarNoteLines):
        start_time = int(get_start_time_from_ultrastar(ultrastar_class, pos) * 1000)
        end_time = int(get_end_time_from_ultrastar(ultrastar_class, pos) * 1000)

        start_nearest_step = (start_time + step_size - 1) // step_size * step_size
        end_nearest_step = (end_time + step_size - 1) // step_size * step_size
        effective_start_step = max(start_nearest_step, previous_end_step)
        if end_nearest_step - effective_start_step < step_size:
            continue

        gap_steps_count = (effective_start_step - previous_end_step) // step_size
        data += [NO_PITCH] * gap_steps_count

        pitch_steps_count = (end_nearest_step - effective_start_step) // step_size
        if note_line.noteType == UltrastarTxtNoteTypeTag.FREESTYLE:
            data += [FREESTYLE] * pitch_steps_count
        else:
            data += [int(note_line.pitch)] * pitch_steps_count

        previous_end_step = end_nearest_step

    return data


def compare_pitches(
    input_ultrastar_class: UltrastarTxtValue,
    output_ultrastar_class: UltrastarTxtValue,
) -> tuple[float, float, dict[int, float], dict[int, float], float, float]:
    """Compare reference and generated pitches at 10 ms intervals."""
    step_size = 10

    input_datapoints = map_to_datapoints(input_ultrastar_class, step_size)
    output_datapoints = map_to_datapoints(output_ultrastar_class, step_size)

    longest = max(len(input_datapoints), len(output_datapoints))
    for datapoints in [input_datapoints, output_datapoints]:
        length = len(datapoints)
        if length < longest:
            gap_steps_count = longest - length
            datapoints += [NO_PITCH] * gap_steps_count

    input_pitched_datapoints = len([x for x in input_datapoints if x != NO_PITCH])
    output_pitched_datapoints = len([x for x in output_datapoints if x != NO_PITCH])
    if input_pitched_datapoints == 0:
        raise ValueError("Reference contains no pitch datapoints to compare.")

    matches = 0
    pitch_shift_matches = [0] * 12
    pitch_where_should_be_no_pitch = 0
    no_pitch_where_should_be_pitch = 0
    for input_pitch, output_pitch in zip(input_datapoints, output_datapoints):
        if input_pitch == NO_PITCH and output_pitch == NO_PITCH:
            continue

        if input_pitch == output_pitch or (
            input_pitch == FREESTYLE and output_pitch != NO_PITCH
        ):
            matches += 1
        elif input_pitch == NO_PITCH:
            pitch_where_should_be_no_pitch += 1
        elif output_pitch == NO_PITCH:
            no_pitch_where_should_be_pitch += 1
        else:
            _, input_pitch_remainder = divmod(input_pitch, 12)
            _, output_pitch_remainder = divmod(output_pitch, 12)
            pitch_difference = abs(input_pitch_remainder - output_pitch_remainder)
            pitch_shift_matches[pitch_difference] += 1

    input_match_ratio = matches / input_pitched_datapoints
    output_match_ratio = (
        matches / output_pitched_datapoints if output_pitched_datapoints else 0.0
    )

    input_pitch_shift_match_ratios = {}
    output_pitch_shift_match_ratios = {}
    for index, pitch_shift_matches_item in enumerate(pitch_shift_matches):
        pitch_shift_matches_count = pitch_shift_matches_item
        if index == 0:
            pitch_shift_matches_count += matches
        input_pitch_shift_match_ratios[index] = (
            pitch_shift_matches_count / input_pitched_datapoints
        )
        output_pitch_shift_match_ratios[index] = (
            pitch_shift_matches_count / output_pitched_datapoints
            if output_pitched_datapoints
            else 0.0
        )

    output_pitch_where_should_be_no_pitch_ratio = (
        pitch_where_should_be_no_pitch / output_pitched_datapoints
        if output_pitched_datapoints
        else 0.0
    )
    output_no_pitch_where_should_be_pitch_ratio = (
        no_pitch_where_should_be_pitch / input_pitched_datapoints
    )

    return (
        input_match_ratio,
        output_match_ratio,
        input_pitch_shift_match_ratios,
        output_pitch_shift_match_ratios,
        output_pitch_where_should_be_no_pitch_ratio,
        output_no_pitch_where_should_be_pitch_ratio,
    )
