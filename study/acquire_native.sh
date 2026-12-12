#!/bin/sh
set -eu
pin=8e7513a71b38b6afc4006a618bfdbc0b12afe6fe
mkdir -p sources
if [ ! -d sources/upstream/.git ]; then
 git clone --no-checkout https://github.com/RuoyanLi2002/Inverse-Attention-Agents-in-Multi-Agent-Systems.git sources/upstream
fi
git -C sources/upstream fetch origin "$pin"
git -C sources/upstream checkout --detach "$pin"
