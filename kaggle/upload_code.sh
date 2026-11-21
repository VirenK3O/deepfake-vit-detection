#!/bin/sh
# Uploads the dfd/ package to Kaggle as the private dataset <user>/dfd-code,
# so the Kaggle jobs always run the same code that is in this repository.
#   first time:  sh kaggle/upload_code.sh create
#   afterwards:  sh kaggle/upload_code.sh "what changed"
set -e
USER=virenkadam
BUILD=$(mktemp -d)
cp dfd/*.py "$BUILD"/
touch "$BUILD/DFD_CODE"
cat > "$BUILD/dataset-metadata.json" <<EOF
{"title": "dfd-code", "id": "$USER/dfd-code", "licenses": [{"name": "other"}]}
EOF
if [ "$1" = "create" ]; then
  kaggle datasets create -p "$BUILD"
else
  kaggle datasets version -p "$BUILD" -m "${1:-update code}"
fi
rm -rf "$BUILD"
