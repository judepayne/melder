#!/usr/bin/env bash
# CI fixture for FastEmbed's non-quantized all-MiniLM-L6-v2. HF_HOME is the
# cache root for the Rust client (not its parent, as in some Python clients).
set -euo pipefail
repo=Qdrant/all-MiniLM-L6-v2-onnx
revision=5f1b8cd78bc4fb444dd171e59b18f3a3af89a079
root=${HF_HOME:?set HF_HOME to a dedicated CI model directory}/models--${repo/\//--}
snapshot=$root/snapshots/$revision
mkdir -p "$snapshot" "$root/refs"
cd "$snapshot"
while read -r digest name; do
  if ! printf '%s  %s\n' "$digest" "$name" | shasum -a 256 --status -c 2>/dev/null; then
    echo "Fetching $repo@$revision/$name"
    curl --fail --location --silent --show-error --retry 3 --retry-all-errors \
      --connect-timeout 15 --max-time 120 --output "$name.partial" \
      "https://huggingface.co/$repo/resolve/$revision/$name"
    printf '%s  %s\n' "$digest" "$name.partial" | shasum -a 256 -c
    mv "$name.partial" "$name"
  fi
done <<'FILES'
bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5 model.onnx
da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0 tokenizer.json
bd2e06a5b20fd1b13ca988bedc8763d332d242381b4fbc98f8fead4524158f79 tokenizer_config.json
1b4d8e2a3988377ed8b519a31d8d31025a25f1c5f8606998e8014111438efcd7 config.json
5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a special_tokens_map.json
FILES
# FastEmbed requests the main ref. Make it resolve locally to the verified pin.
printf '%s' "$revision" > "$root/refs/main"
echo "Verified $repo@$revision"
