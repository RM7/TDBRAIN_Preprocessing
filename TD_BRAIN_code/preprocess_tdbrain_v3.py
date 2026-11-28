from __future__ import annotations

import argparse
import csv
import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from BRAIN_code.autopreprocessing_v3 import dataset


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT: Path
OUTPUT_ROOT: Path

CONDITIONS = ("EC", "EO")

# First run with a small limit such as 5.
# Set to None when the small test succeeds.
MAX_FILES: int | None = None

OVERWRITE = False

FILTER_OPTIONS = {
    "hpfreq": 0.5,
    "lpfreq": 100,
    "notchfilt": "yes",
    "notchfreq": 50,
    "Q": 100,
}


# ============================================================
# HELPERS
# ============================================================

def find_resting_bdf_files() -> list[Path]:
    files: list[Path] = []

    for condition in CONDITIONS:
        pattern = f"sub-*/ses-*/eeg/*task-rest{condition}_eeg.bdf"
        files.extend(DATASET_ROOT.glob(pattern))

    return sorted(files)


def parse_bids_parts(bdf_path: Path) -> tuple[str, str, str]:
    participant_id = bdf_path.parents[2].name
    session_id = bdf_path.parents[1].name

    filename = bdf_path.name

    if "task-restEC" in filename:
        condition = "EC"
    elif "task-restEO" in filename:
        condition = "EO"
    else:
        raise ValueError(f"Could not identify EO/EC condition: {filename}")

    return participant_id, session_id, condition


def get_output_directory(
    participant_id: str,
    session_id: str,
) -> Path:
    return OUTPUT_ROOT / participant_id / session_id / "eeg"


def get_expected_output_path(
    participant_id: str,
    session_id: str,
    condition: str,
    duration_seconds: float,
) -> Path:
    output_dir = get_output_directory(participant_id, session_id)

    filename = (
        f"{participant_id}_{session_id}_"
        f"task-rest{condition}_preprocessed_"
        f"{duration_seconds:.1f}s.npy"
    )

    return output_dir / filename


def find_existing_output(
    participant_id: str,
    session_id: str,
    condition: str,
) -> Path | None:
    output_dir = get_output_directory(participant_id, session_id)

    if not output_dir.exists():
        return None

    matches = list(
        output_dir.glob(
            f"*{participant_id}_{session_id}_"
            f"task-rest{condition}_preprocessed_*.npy"
        )
    )

    if matches:
        return matches[0]

    return None


def compact_payload(eeg: dataset) -> dict[str, Any]:
    """
    Keep only the fields needed by Joshua's downstream pipeline.

    The data remains in the original preprocessed format:
    trials x channels x samples.
    """
    return {
        "data": np.asarray(eeg.data),
        "labels": np.asarray(eeg.labels),
        "Fs": int(eeg.Fs),
        "info": eeg.info,
        "trl": np.asarray(eeg.trl),
        "arttrl": eeg.arttrl,
        "artifacts": eeg.artifacts,
    }


def save_compact_npy(
    output_path: Path,
    payload: dict[str, Any],
) -> None:
    import pickle

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("wb") as file:
        pickle.dump(
            payload,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def artifact_summary(eeg: dataset) -> tuple[int, int, float]:
    labels = np.asarray(eeg.labels)
    artifact_indices = np.where(labels == "artifacts")[0]

    if len(artifact_indices) != 1:
        return 0, int(np.asarray(eeg.data).shape[-1]), 0.0

    data = np.asarray(eeg.data)

    if data.ndim == 3:
        artifact_channel = data[:, artifact_indices[0], :]
    elif data.ndim == 2:
        artifact_channel = data[artifact_indices[0], :]
    else:
        raise ValueError(
            f"Unexpected data shape for artifact summary: {data.shape}"
        )

    artifact_samples = int(np.sum(artifact_channel > 0))
    total_samples = int(artifact_channel.size)

    percentage = (
        100.0 * artifact_samples / total_samples
        if total_samples
        else 0.0
    )

    return artifact_samples, total_samples, percentage


def append_csv_row(
    csv_path: Path,
    row: dict[str, Any],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = csv_path.exists()

    with csv_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys()),
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# PROCESS ONE FILE
# ============================================================

def preprocess_one_file(bdf_path: Path) -> dict[str, Any]:
    participant_id, session_id, condition = parse_bids_parts(
        bdf_path
    )

    started_at = datetime.now()

    print("\n" + "=" * 80)
    print(
        f"Processing {participant_id} | "
        f"{session_id} | {condition}"
    )
    print(bdf_path)
    print("=" * 80)

    existing_output = find_existing_output(
        participant_id,
        session_id,
        condition,
    )

    if existing_output is not None and not OVERWRITE:
        print(f"Skipping existing output: {existing_output}")

        return {
            "participant_id": participant_id,
            "session_id": session_id,
            "condition": condition,
            "status": "skipped_existing",
            "input_path": str(bdf_path),
            "output_path": str(existing_output),
            "data_quality": "",
            "artifact_samples": "",
            "total_samples": "",
            "artifact_percentage": "",
            "duration_seconds": "",
            "elapsed_seconds": 0,
            "error": "",
        }

    eeg = dataset(str(bdf_path))

    print("1/11 Loading BDF")
    eeg.loaddata()

    print("2/11 Creating bipolar EOG")
    eeg.bipolarEOG()

    print("3/11 Applying filters")
    eeg.apply_filters(**FILTER_OPTIONS)

    print("4/11 Correcting EOG")
    eeg.correct_EOG()

    print("5/11 Detecting EMG")
    eeg.detect_emg()

    print("6/11 Detecting jumps")
    eeg.detect_jumps()

    print("7/11 Detecting kurtosis")
    eeg.detect_kurtosis()

    print("8/11 Detecting extreme voltage swings")
    eeg.detect_extremevoltswing()

    print("9/11 Detecting residual eyeblinks")
    eeg.residual_eyeblinks()

    print("10/11 Combining artifacts and repairing channels")
    eeg.define_artifacts()

    artifact_samples, total_samples, artifact_percentage = (
        artifact_summary(eeg)
    )

    print("11/11 Segmenting full recording")
    eeg.segment(
        trllength="all",
        remove_artifact="no",
    )

    data_quality = str(
        eeg.info.get("data quality", "unknown")
    )

    duration_seconds = (
        np.asarray(eeg.data).shape[-1] / eeg.Fs
    )

    output_path = get_expected_output_path(
        participant_id=participant_id,
        session_id=session_id,
        condition=condition,
        duration_seconds=duration_seconds,
    )

    if output_path.exists() and OVERWRITE:
        output_path.unlink()

    payload = compact_payload(eeg)
    save_compact_npy(output_path, payload)

    elapsed_seconds = (
        datetime.now() - started_at
    ).total_seconds()

    print(f"Saved: {output_path}")
    print(f"Data quality: {data_quality}")
    print(f"Artifact percentage: {artifact_percentage:.2f}%")
    print(f"Elapsed: {elapsed_seconds:.1f} seconds")

    return {
        "participant_id": participant_id,
        "session_id": session_id,
        "condition": condition,
        "status": "success",
        "input_path": str(bdf_path),
        "output_path": str(output_path),
        "data_quality": data_quality,
        "artifact_samples": artifact_samples,
        "total_samples": total_samples,
        "artifact_percentage": round(
            artifact_percentage,
            4,
        ),
        "duration_seconds": round(
            duration_seconds,
            4,
        ),
        "elapsed_seconds": round(
            elapsed_seconds,
            2,
        ),
        "error": "",
    }


# ============================================================
# MAIN BATCH PROCESS
# ============================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess EC and EO resting-state EEG recordings "
            "from the TDBRAIN V3.1 dataset."
        )
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to the TDBRAIN V3.1 dataset root directory.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory in which preprocessed files and logs will be saved.",
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help=(
            "Optional: limit the number of files to process. "
            "Useful for a small test run."
        ),
    )

    return parser.parse_args()


def main() -> None:
    global DATASET_ROOT, OUTPUT_ROOT, MAX_FILES

    args = parse_arguments()

    DATASET_ROOT = args.dataset_root.expanduser().resolve()
    OUTPUT_ROOT = args.output_root.expanduser().resolve()
    MAX_FILES = args.max_files

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist:\n{DATASET_ROOT}"
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    log_dir = OUTPUT_ROOT / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    results_csv = log_dir / "preprocessing_results.csv"
    errors_log = log_dir / "preprocessing_errors.txt"
    config_json = log_dir / "preprocessing_config.json"

    config = {
        "dataset_root": str(DATASET_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "conditions": list(CONDITIONS),
        "max_files": MAX_FILES,
        "overwrite": OVERWRITE,
        "filter_options": FILTER_OPTIONS,
        "created_at": datetime.now().isoformat(),
    }

    config_json.write_text(
        json.dumps(
            config,
            indent=2,
        ),
        encoding="utf-8",
    )

    all_files = find_resting_bdf_files()

    if not all_files:
        raise RuntimeError(
            "No restEC/restEO BDF files were found."
        )

    if MAX_FILES is not None:
        selected_files = all_files[:MAX_FILES]
    else:
        selected_files = all_files

    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Found resting BDF files: {len(all_files)}")
    print(f"Files selected for this run: {len(selected_files)}")

    success_count = 0
    skipped_count = 0
    failed_count = 0

    for index, bdf_path in enumerate(
        selected_files,
        start=1,
    ):
        print(
            f"\nFILE {index}/{len(selected_files)}"
        )

        try:
            row = preprocess_one_file(bdf_path)

            if row["status"] == "success":
                success_count += 1
            elif row["status"] == "skipped_existing":
                skipped_count += 1

        except Exception as error:
            failed_count += 1

            participant_id = "unknown"
            session_id = "unknown"
            condition = "unknown"

            try:
                participant_id, session_id, condition = (
                    parse_bids_parts(bdf_path)
                )
            except Exception:
                pass

            error_text = traceback.format_exc()

            print("\nFAILED")
            print(error_text)

            with errors_log.open(
                "a",
                encoding="utf-8",
            ) as file:
                file.write("\n" + "=" * 80 + "\n")
                file.write(
                    f"{datetime.now().isoformat()}\n"
                )
                file.write(f"{bdf_path}\n")
                file.write(error_text)
                file.write("\n")

            row = {
                "participant_id": participant_id,
                "session_id": session_id,
                "condition": condition,
                "status": "failed",
                "input_path": str(bdf_path),
                "output_path": "",
                "data_quality": "",
                "artifact_samples": "",
                "total_samples": "",
                "artifact_percentage": "",
                "duration_seconds": "",
                "elapsed_seconds": "",
                "error": str(error),
            }

        append_csv_row(results_csv, row)

    print("\n" + "=" * 80)
    print("BATCH PREPROCESSING FINISHED")
    print("=" * 80)
    print(f"Success: {success_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Failed: {failed_count}")
    print(f"Results log: {results_csv}")
    print(f"Error log: {errors_log}")


if __name__ == "__main__":
    main()
