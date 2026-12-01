set -euo pipefail
test "$(nproc)" -eq 4
python -m pip -q install uv==0.13.9
uv python install 3.8.20
PYTHON38="$(uv python find 3.8.20)" bash reproduction/install_tacl.sh "$RUNNER_TEMP/tacl" > "$RUNNER_TEMP/install.log" 2>&1 || { tail -50 "$RUNNER_TEMP/install.log"; exit 1; }
curl -fsSL --retry 3 https://raw.githubusercontent.com/j-luo93/NeuroDecipher/480bad2487820e3737fecfdd108214efa769e34b/data/linear_b-greek.cog -o "$RUNNER_TEMP/source.cog"
PYTHONPATH=reproduction:reproduction/diagnostics python reproduction/v2/prepare.py "$RUNNER_TEMP/source.cog" "$RUNNER_TEMP/data"
rm "$RUNNER_TEMP/source.cog"
git config user.name github-actions
git config user.email github-actions@users.noreply.github.com
