#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(realpath -m "${1:?Pass a new work directory}")
python38=${PYTHON38:-python3.8}
"$python38" -c 'import platform, sys; assert sys.version_info[:3] == (3, 8, 20) and sys.platform == "linux" and platform.machine() == "x86_64"'
mkdir "$work"
mkdir "$work/upstream"

fetch_source() {
    local name=$1 revision=$2 destination="$work/upstream/$1"
    git init -q "$destination"
    git -C "$destination" fetch --quiet --depth 1 "https://github.com/j-luo93/$name.git" "$revision"
    git -C "$destination" checkout --quiet --detach FETCH_HEAD
    test "$(git -C "$destination" rev-parse HEAD)" = "$revision"
}

fetch_source DecipherUnsegmented 3cdd0f42572a6af5f4c386a09f322d8fbf3b8347
fetch_source xib 50dd1d4133ad154d89f37c476ad7a4adff06e970
fetch_source dev_misc 8cb3c73bebe444dd22da25e44a3fe05d13aff8c5
test "$(git -C "$work/upstream/xib" ls-tree HEAD dev_misc | awk '{print $3}')" = "$(git -C "$work/upstream/dev_misc" rev-parse HEAD)"
git -C "$work/upstream/xib" worktree add --detach "$work/xib" HEAD
for patch in "$root"/patches/*.diff; do
    git -C "$work/xib" apply --check "$patch"
    git -C "$work/xib" apply "$patch"
done
for source in "$work"/upstream/*; do
    git -C "$source" diff --exit-code HEAD
done

"$python38" -m venv "$work/venv"
py="$work/venv/bin/python"
lock="$root/requirements-linux-py38.txt"
export PIP_DISABLE_PIP_VERSION_CHECK=1
rg_pattern='^(pip|setuptools|wheel)=='
grep -E "$rg_pattern" "$lock" > "$work/build-tools.txt"
grep -E '^torch==' "$lock" > "$work/torch.txt"
grep -Ev '^(pip|setuptools|wheel|torch)==' "$lock" > "$work/pypi.txt"
"$py" -m pip install --no-deps -r "$work/build-tools.txt"
"$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu -r "$work/torch.txt"
"$py" -m pip install --no-deps --no-build-isolation -r "$work/pypi.txt"
"$py" -m pip check
"$py" -m pip freeze --all > "$work/installed.txt"
printf 'export PYTHONPATH=%q\nexport PATH=%q:"$PATH"\n' "$work/xib:$work/upstream/dev_misc" "$work/venv/bin" > "$work/activate-tacl.sh"
printf 'export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2\n' >> "$work/activate-tacl.sh"
