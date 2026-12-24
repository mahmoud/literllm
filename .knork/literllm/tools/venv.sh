#!/bin/sh
# Prints the command that runs Python in a venv holding only the measured
# package, creating or refreshing the venv first.
#
#     sh .knork/literllm/tools/venv.sh upstream <version>
#     sh .knork/literllm/tools/venv.sh derived
#
# `upstream` installs litellm==<version>; `derived` installs this repository
# (non-editable) and reinstalls whenever src/ or pyproject.toml changed.
# Venvs live under $KNORK_CACHE. uv output goes to stderr; stdout is one line.
set -eu

usage() {
	echo "usage: venv.sh upstream <version> | venv.sh derived" >&2
	exit 2
}

if [ -z "${KNORK_CACHE:-}" ]; then
	echo "venv.sh: KNORK_CACHE is not set (knork exports it)" >&2
	exit 2
fi

root=$(cd "$(dirname "$0")/../../.." && pwd)

case "${1:-}" in
upstream)
	[ $# -eq 2 ] || usage
	version=$2
	venv="$KNORK_CACHE/venv-upstream-$version"
	if [ ! -x "$venv/bin/python" ]; then
		uv venv --python 3.12 "$venv" >&2
		uv pip install --python "$venv/bin/python" --compile-bytecode "litellm==$version" >&2
	fi
	echo "env LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=True $venv/bin/python"
	;;
derived)
	[ $# -eq 1 ] || usage
	venv="$KNORK_CACHE/venv-derived"
	stale=
	if [ ! -x "$venv/bin/python" ] || [ ! -e "$venv/.stamp" ]; then
		stale=1
	elif [ -n "$(cd "$root" && find src pyproject.toml -newer "$venv/.stamp" 2>/dev/null | head -n 1)" ]; then
		stale=1
	fi
	if [ -n "$stale" ]; then
		uv venv --python 3.12 --clear "$venv" >&2
		(cd "$root" && uv pip install --python "$venv/bin/python" --compile-bytecode . >&2)
		touch "$venv/.stamp"
	fi
	echo "$venv/bin/python"
	;;
*)
	usage
	;;
esac
