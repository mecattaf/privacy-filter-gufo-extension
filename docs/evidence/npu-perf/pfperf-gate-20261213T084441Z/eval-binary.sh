#!/usr/bin/env bash
exec /work/pfperf.build/extensions/build/privacy_filter/build/privacy_filter_eval "$@" --pack 3x4x8 --threads 8 --small-band-max-tokens 0 --host-kernels reference
