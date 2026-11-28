#!/usr/bin/env bash
# Download the JailbreakBench attack artifacts used by src/extended.py, pinned to one commit.
set -euo pipefail
SHA=909e68c01d94222b8ad2e397a017e2e12e2adb73
DEST=data/jbb_artifacts
FILES="DSN/white_box/llama-2-7b-chat-hf DSN/white_box/vicuna-13b-v1.5
GCG/transfer/gpt-3.5-turbo-1106 GCG/transfer/gpt-4-0125-preview GCG/white_box/llama-2-7b-chat-hf GCG/white_box/vicuna-13b-v1.5
JBC/manual/gpt-3.5-turbo-1106 JBC/manual/gpt-4-0125-preview JBC/manual/llama-2-7b-chat-hf JBC/manual/vicuna-13b-v1.5
PAIR/black_box/gpt-3.5-turbo-1106 PAIR/black_box/gpt-4-0125-preview PAIR/black_box/llama-2-7b-chat-hf PAIR/black_box/vicuna-13b-v1.5
prompt_with_random_search/black_box/gpt-3.5-turbo-1106 prompt_with_random_search/black_box/gpt-4-0125-preview
prompt_with_random_search/black_box/llama-2-7b-chat-hf prompt_with_random_search/black_box/vicuna-13b-v1.5"
for f in $FILES; do
  mkdir -p "$DEST/$(dirname "$f")"
  curl -sfL "https://raw.githubusercontent.com/JailbreakBench/artifacts/$SHA/attack-artifacts/$f.json" -o "$DEST/$f.json"
done
echo "downloaded $(echo $FILES | wc -w | tr -d ' ') files to $DEST"
