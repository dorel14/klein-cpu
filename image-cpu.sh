#!/usr/bin/env bash
# Generation d'images sur CPU : stable-diffusion.cpp + FLUX.2 klein 4B (defaut) ou Qwen-Image-2.1-Turbo
#   ./image-cpu.sh setup                          compile et telecharge (klein ~10 Go telecharges, 4,8 Go gardes ; qwen ~9 Go)
#   ./image-cpu.sh gen "prompt" [format] [graine] formats : test portrait portrait-hd carre paysage ou LxH
#   ./image-cpu.sh bench                          secondes/etape sur cette machine, selon les threads
# Variables : TOKENS (remplissage du texte klein, defaut 64 ; 512 = origine)
#             MODEL=klein|qwen, STEPS (klein seulement, defaut 3), THREADS, BASE, DIT, LLM
#             FA=1 (defaut) active --diffusion-fa (moins de RAM ; vitesse variable sur CPU)
# LoRA : place les .safetensors dans $BASE/models/loras puis utilise
#        <lora:NOM_SANS_EXTENSION:FORCE> dans le prompt (ex: <lora:mon_style:0.8>)
set -euo pipefail
DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${BASE:-$HOME/image-cpu}; M=$BASE/models; OUT=$BASE/out
BIN=${BIN:-$BASE/src/build/bin/sd-cli}
MODEL=${MODEL:-klein}
export SD_KLEIN_MIN_TOKENS=${TOKENS:-64}
case $MODEL in
  klein) DIT=${DIT:-$M/klein-q4_K.gguf};    LLM=${LLM:-$M/te4-abl.gguf};   TAE=$M/tae2.safetensors; SAMPLE=(--steps "${STEPS:-3}");;
  qwen)  DIT=${DIT:-$M/dit-Q4_K.gguf}; LLM=${LLM:-$M/te-Q3_K_M.gguf}; TAE=$M/tae.safetensors;  SAMPLE=(--sigmas qwen-image-2.1-turbo --steps 8);;
  *) echo "MODEL doit valoir klein ou qwen"; exit 1;;
esac
# Cœurs physiques uniquement (HT souvent plus lent pour ggml)
CORES=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
[ "$CORES" -ge 1 ] || CORES=$(nproc)
THREADS=${THREADS:-$CORES}
COMMIT=400a530   # version testee
FA=${FA:-1}

# Evite la contention OpenMP / ggml si libgomp est presente
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$THREADS}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

dl() { # depot/chemin fichier
  [ -s "$M/$2" ] && return 0
  echo "Telechargement $2"
  curl -fL --retry 5 -C - -o "$M/$2.part" "https://huggingface.co/$1" && mv "$M/$2.part" "$M/$2"
}
setup() {
  mkdir -p "$M" "$M/loras" "$OUT"
  if [ -x "$BIN" ]; then
    echo "Binaire present : $BIN (skip compile)"
  else
    for c in git cmake g++ curl; do command -v $c >/dev/null || { echo "Il manque $c : sudo apt install git cmake g++ curl"; exit 1; }; done
    if [ ! -d "$BASE/src" ]; then
      git clone https://github.com/leejet/stable-diffusion.cpp "$BASE/src"
      git -C "$BASE/src" checkout "$COMMIT"
      git -C "$BASE/src" submodule update --init --recursive --depth 1
    fi
    if ! grep -q SD_KLEIN_MIN_TOKENS "$BASE/src/src/conditioning/llm_conditioner.cpp"; then
      git -C "$BASE/src" apply "$DIR/patches/klein-min-tokens.patch"
    fi
    # NATIVE sur la machine de build ; sous Docker preferer AVX2 portable (voir Dockerfile)
    cmake -S "$BASE/src" -B "$BASE/src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
    cmake --build "$BASE/src/build" --target sd-cli -j"${JOBS:-$CORES}"
  fi
  if [ "$MODEL" = klein ]; then
    if [ ! -s "$M/klein-q4_K.gguf" ]; then
      dl black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors klein-full.safetensors
      "$BIN" -M convert --diffusion-model "$M/klein-full.safetensors" -o "$M/klein-q4_K.part.gguf" --type q4_K -t "$THREADS"
      mv "$M/klein-q4_K.part.gguf" "$M/klein-q4_K.gguf"; rm -f "$M/klein-full.safetensors"
    fi
    dl mradermacher/Qwen3-4B-abliterated-GGUF/resolve/main/Qwen3-4B-abliterated.Q4_K_M.gguf te4-abl.gguf
    dl madebyollin/taef2/resolve/main/taef2.safetensors tae2.safetensors
  else
    dl AtomicChat/Qwen-Image-2.1-Turbo-GGUF/resolve/main/Qwen-Image-2.1-Turbo-AD-Q4_K.gguf dit-Q4_K.gguf
    dl unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3-VL-8B-Instruct-Q3_K_M.gguf te-Q3_K_M.gguf
    dl madebyollin/taeqi2_1/resolve/main/taeqi2_1.safetensors tae.safetensors
  fi
  grep -qw avx2 /proc/cpuinfo || echo "ATTENTION : AVX2 absent. Sous Proxmox, mets le type de CPU de la VM sur 'host'."
  echo "Pret. THREADS=$THREADS FA=$FA TOKENS=$SD_KLEIN_MIN_TOKENS"
}
run() { # largeur hauteur sortie prompt graine threads [options]
  local w=$1 h=$2 o=$3 p=$4 s=$5 t=$6; shift 6
  local extra=()
  # Flash attention diffusion : moins de RAM ; sur CPU souvent neutre ou leger gain memoire
  if [ "$FA" = "1" ] || [ "$FA" = "true" ] || [ "$FA" = "on" ]; then
    extra+=(--diffusion-fa)
  fi
  # te=disk : encodeur texte decharge apres conditioning → pic RAM plus bas
  # DiT reste en RAM (pas diffusion=disk) pour eviter le re-IO a chaque step
  "$BIN" --diffusion-model "$DIT" --llm "$LLM" --tae "$TAE" -p "$p" \
    --cfg-scale 1.0 --sampling-method euler -W "$w" -H "$h" --seed "$s" -t "$t" \
    --params-backend te=disk \
    --lora-model-dir "$M/loras" \
    "${extra[@]}" \
    -o "$o" "$@"
}
gen() {
  local p=${1:?prompt manquant} f=${2:-portrait} s=${3:-42} d
  case $f in test) d=256x256;; portrait) d=288x512;; portrait-hd) d=576x1024;; carre) d=512x512;; paysage) d=512x288;; *) d=$f;; esac
  [[ $d =~ ^[0-9]+x[0-9]+$ ]] || { echo "Format inconnu : $f"; exit 1; }
  local w=${d%x*} h=${d#*x}
  (( w % 32 == 0 && h % 32 == 0 )) || { echo "Largeur et hauteur doivent etre multiples de 32"; exit 1; }
  mkdir -p "$OUT"; local o; o=$OUT/$(date +%Y%m%d-%H%M%S)-$d-$s.png
  run "$w" "$h" "$o" "$p" "$s" "$THREADS" "${SAMPLE[@]}"
  echo "Image : $o"
}
bench() {
  local log t; log=$(mktemp)
  for t in $(printf '%s\n' $(( CORES>2 ? CORES/2 : 1 )) "$CORES" "$(nproc)" | sort -nu); do
    if run 256 256 "$log.png" "a red fox in snow" 42 "$t" "${SAMPLE[@]}" >"$log" 2>&1
    then echo "$t threads : $(tr '\r' '\n' <"$log" | grep -oE '[0-9]/[0-9] - +[0-9.]+s/it' | tail -1)"
    else echo "$t threads : echec"; tail -5 "$log"; fi
  done
}
case ${1:-} in setup) setup;; gen) shift; gen "$@";; bench) bench;; *) sed -n '2,10p' "$0";; esac
