#!/usr/bin/env bash
# Downloads the Franka Panda model (Apache-2.0) from MuJoCo Menagerie, pinned to one commit.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f assets/menagerie/franka_emika_panda/panda.xml ] && exit 0
mkdir -p assets
git clone -q --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie assets/menagerie
git -C assets/menagerie sparse-checkout set franka_emika_panda
git -C assets/menagerie checkout -q c78175e250ba36b0c131b8886bdce64eb77bb22a
