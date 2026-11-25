#!/usr/bin/env bash
#
# organize_agc_media.sh
#
# Scans every top-level directory starting with "AGC" inside a given root
# directory, recursively walks all their subdirectories, and copies:
#   - video files (.mp4 .avi .mov .mkv)  -> <root>/Raw_video/
#   - .txt and .csv files                -> <root>/data/
#
# Usage:
#   organize_agc_media.sh [-n|--dry-run] <root_directory>
#
# Options:
#   -n, --dry-run   Show what would be copied without copying anything.
#   -h, --help      Show this help message.

set -euo pipefail

usage() {
    grep '^#' "$0" | sed '1d;s/^# \{0,1\}//'
}

dry_run=false
root_dir=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--dry-run)
            dry_run=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
        *)
            if [[ -n "$root_dir" ]]; then
                echo "Unexpected extra argument: $1" >&2
                exit 1
            fi
            root_dir="$1"
            shift
            ;;
    esac
done

if [[ -z "$root_dir" ]]; then
    echo "Error: no root directory given." >&2
    usage
    exit 1
fi

if [[ ! -d "$root_dir" ]]; then
    echo "Error: '$root_dir' is not a directory." >&2
    exit 1
fi

root_dir="${root_dir%/}"
raw_video_dir="$root_dir/Raw_video"
data_dir="$root_dir/data"

if $dry_run; then
    echo "[DRY RUN] No files will actually be copied."
fi

if $dry_run; then
    echo "[DRY RUN] Would ensure directory exists: $raw_video_dir"
    echo "[DRY RUN] Would ensure directory exists: $data_dir"
else
    mkdir -p "$raw_video_dir" "$data_dir"
fi

# Copy $1 (source file) into $2 (destination dir), avoiding overwriting an
# existing file of the same name by appending a numeric suffix.
copy_unique() {
    local src="$1" dest_dir="$2"
    local base name ext dest
    base="$(basename "$src")"
    name="${base%.*}"
    ext="${base##*.}"
    if [[ "$name" == "$ext" ]]; then
        ext=""
    else
        ext=".$ext"
    fi

    dest="$dest_dir/$base"
    local counter=1
    while [[ -e "$dest" ]]; do
        dest="$dest_dir/${name}_${counter}${ext}"
        counter=$((counter + 1))
    done

    if $dry_run; then
        echo "[DRY RUN] Would copy: $src -> $dest"
    else
        cp -p "$src" "$dest"
        echo "Copied: $src -> $dest"
    fi
}

video_count=0
data_count=0

while IFS= read -r -d '' agc_dir; do
    echo "Scanning: $agc_dir"

    while IFS= read -r -d '' video_file; do
        copy_unique "$video_file" "$raw_video_dir"
        video_count=$((video_count + 1))
    done < <(find "$agc_dir" -type f \
        \( -iname "*.mp4" -o -iname "*.avi" -o -iname "*.mov" -o -iname "*.mkv" \) \
        -print0)

    while IFS= read -r -d '' data_file; do
        copy_unique "$data_file" "$data_dir"
        data_count=$((data_count + 1))
    done < <(find "$agc_dir" -type f \
        \( -iname "*.txt" -o -iname "*.csv" \) \
        -print0)
done < <(find "$root_dir" -maxdepth 1 -mindepth 1 -type d -name "AGC*" -print0)

action="Copied"
$dry_run && action="Would copy"
echo "Done. $action $video_count video file(s) and $data_count data file(s)."
