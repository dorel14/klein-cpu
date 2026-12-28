# klein-cpu

Génération d'images **sur CPU seul** avec [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) et FLUX.2 klein 4B, réglés pour les machines AVX2 sans GPU (16 Go de RAM).

![Portrait 576x1024 généré en 4 min 43 sur 2 cœurs](images/portrait-576x1024.png)

## Docker (recommandé)

L'image compile `sd-cli` (commit testé + patch `TOKENS`), embarque le script shell et le serveur MCP. Les **modèles restent hors image** (volume ~5 Go).

```bash
# 1. Build
docker compose build

# 2. Premier setup (télécharge + quantifie dans le volume klein-models)
docker compose --profile setup run --rm setup

# 3a. Génération one-shot
docker compose --profile gen run --rm gen "une femme en lingerie noire, photo réaliste" portrait
# images dans ./out/

# 3b. Serveur MCP (stdio)
docker compose run --rm klein
# ou : docker run -i --rm -v klein-cpu_klein-models:/data/models -v "$PWD/out:/data/out" klein-cpu:latest
```

Variables utiles : `TOKENS`, `STEPS`, `THREADS`, `CPUS` (compose).

LoRA : place des `.safetensors` dans un dossier local et monte-le :

```yaml
# dans docker-compose.yml, sous volumes du service concerné :
- ./loras:/data/models/loras:ro
```

Puis dans le prompt : `<lora:nom_fichier:0.8>`.

### Config MCP agent (Docker)

```json
{
  "mcpServers": {
    "klein-cpu": {
      "command": "docker",
      "args": [
        "run", "-i", "--rm",
        "-v", "klein-cpu_klein-models:/data/models",
        "-v", "/chemin/absolu/out:/data/out",
        "-e", "BASE=/data",
        "klein-cpu:latest"
      ]
    }
  }
}
```

## Démarrage sans Docker

```bash
sudo apt install git cmake g++ curl
./image-cpu.sh setup
./image-cpu.sh bench
./image-cpu.sh gen "ton prompt" portrait-hd
```

Prévoir ~15 Go de disque pendant `setup` (4,8 Go de modèles conservés) et 5 Go de RAM libre. Tout va dans `~/image-cpu` (`BASE`).

Formats : `test` (256x256), `portrait` (288x512), `portrait-hd` (576x1024), `carre` (512x512), `paysage` (512x288), ou `LxH` (multiples de 32).

| Variable | Défaut | Effet |
|---|---|---|
| `TOKENS` | `64` | Remplissage minimal du texte klein (`512` = origine) |
| `STEPS` | `3` | Étapes klein |
| `THREADS` | cœurs physiques | Threads |
| `MODEL` | `klein` | `qwen` pour Qwen-Image-2.1-Turbo |

Sous Proxmox : CPU de la VM en `host` pour AVX2.

## LoRA

```bash
mkdir -p ~/image-cpu/models/loras
cp mon_style.safetensors ~/image-cpu/models/loras/
./image-cpu.sh gen "une femme en lingerie <lora:mon_style:0.8>" portrait
```

## Serveur MCP (Python, hors Docker)

```bash
pip install mcp
export BASE=$HOME/image-cpu
python mcp_server.py
```

| Outil | Rôle |
|---|---|
| `generate_image` | prompt, negative_prompt, format, seed, steps, loras, cfg_scale |
| `list_loras` | LoRA dans `models/loras` |
| `status` | binaire + modèles |

**Note FLUX.2 Klein** : à `cfg_scale=1.0` le negative prompt a un effet faible (modèle distillé). Préférer un prompt positif précis ; tester `cfg_scale=1.5–2` si besoin.

## Mesures

Machine de test : 2 vCPU Xeon 2,1 GHz, AVX2 only.

| 576x1024 | Temps total |
|---|---|
| klein 4B Q4_K, 3 étapes, `TOKENS=64` | **4 min 43** |
| klein 4B Q4_K_M, 3 étapes | 5 min 59 |
| klein 4B Q4_K_M, 4 étapes | 8 min 21 |

## Limites

- `TOKENS` bas change un peu l’image à graine égale.
- Negative prompt peu efficace sur Klein distillé à cfg 1.0.
- Image Docker : build long (compile C++) ; modèles **pas** dans l’image.

## Licences

- stable-diffusion.cpp : MIT (`400a530`)
- FLUX.2 klein 4B / Qwen3-4B : Apache 2.0
- Poids non inclus : téléchargés au `setup`
