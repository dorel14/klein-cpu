# klein-cpu

Génération d'images **sur CPU seul** avec [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) et FLUX.2 klein 4B, réglés pour les machines AVX2 sans GPU (16 Go de RAM).

![Portrait 576x1024 généré en 4 min 43 sur 2 cœurs](images/portrait-576x1024.png)

## Démarrage (shell)

```bash
sudo apt install git cmake g++ curl
./image-cpu.sh setup                            # compile, télécharge, quantifie
./image-cpu.sh bench                            # secondes par étape selon les threads
./image-cpu.sh gen "ton prompt" portrait-hd     # 576x1024
```

Prévoir environ 15 Go de disque pendant `setup` (4,8 Go de modèles conservés) et 5 Go de RAM libre. Tout est installé dans `~/image-cpu`, modifiable avec `BASE`.

Formats : `test` (256x256), `portrait` (288x512), `portrait-hd` (576x1024), `carre` (512x512), `paysage` (512x288), ou `LxH` en multiples de 32. Un troisième argument fixe la graine.

| Variable | Défaut | Effet |
|---|---|---|
| `TOKENS` | `64` | Remplissage minimal du texte pour klein. `512` = comportement d'origine |
| `STEPS` | `3` | Étapes pour klein. `4` pour les scènes complexes |
| `THREADS` | cœurs physiques | Nombre de threads |
| `MODEL` | `klein` | `qwen` pour Qwen-Image-2.1-Turbo (8 étapes) |
| `DIT`, `LLM`, `BASE`, `BIN` | | Chemins des poids, du dossier et du binaire |

Sous Proxmox, régler le CPU de la VM sur `host`, sinon AVX2 peut manquer.

## LoRA

```bash
mkdir -p ~/image-cpu/models/loras
cp mon_style.safetensors ~/image-cpu/models/loras/
./image-cpu.sh gen "une femme en lingerie <lora:mon_style:0.8>" portrait
```

## Serveur MCP (Python)

Interface pour agents (Hermes, Claude, etc.) avec prompt positif, négatif et LoRA.

```bash
pip install mcp
# depuis la racine du repo, ou avec BASE/BIN déjà définis
python mcp_server.py
```

Config MCP typique (stdio) :

```json
{
  "mcpServers": {
    "klein-cpu": {
      "command": "python",
      "args": ["/chemin/vers/klein-cpu/mcp_server.py"],
      "env": {
        "BASE": "/home/toi/image-cpu"
      }
    }
  }
}
```

### Outils MCP

| Outil | Rôle |
|---|---|
| `generate_image` | prompt, negative_prompt, format, seed, steps, loras, cfg_scale |
| `list_loras` | noms des LoRA dans `models/loras` |
| `status` | binaire + modèles présents |

Exemple d'appel conceptuel :

```text
generate_image(
  prompt="photo réaliste d'une femme en lingerie noire, studio",
  negative_prompt="blurry, low quality, watermark",
  format="portrait",
  seed=42,
  steps=3,
  loras=["mon_style:0.8"]
)
```

**Note FLUX.2 Klein** : à `cfg_scale=1.0` (recommandé), le negative prompt a un effet faible ou nul (modèle distillé). Préférer décrire ce que tu veux dans le prompt positif. Tu peux tester `cfg_scale=1.5–2` pour un peu plus d'influence du négatif.

## Mesures

Machine de test : 2 vCPU Xeon à 2,1 GHz, compilation limitée à AVX2, un seul essai par ligne.

| 576x1024 | Temps total |
|---|---|
| Qwen-Image-2.1-Turbo Q4_K, 8 étapes | 26 min 25 |
| Qwen, deux passes (288x512 puis 576x1024) | 11 min 31 |
| klein 4B Q4_K_M, 4 étapes | 8 min 21 |
| klein 4B Q4_K_M, 3 étapes | 5 min 59 |
| **klein 4B Q4_K, 3 étapes, `TOKENS=64`** | **4 min 43** |

En 288x512, `TOKENS=64` fait passer klein de 2 min 12 à 1 min 12.

## Ce qui fait gagner du temps

- **Moins de remplissage du texte.** klein complète chaque prompt jusqu'à 512 jetons, recalculés à chaque étape. [Le correctif](patches/klein-min-tokens.patch) ajoute la variable `SD_KLEIN_MIN_TOKENS` pour abaisser ce minimum. Un prompt plus long n'est pas coupé.
- **3 étapes au lieu de 4**, avec un rendu presque identique sur l'image testée.
- **Q4_K plutôt que Q4_0.** Le calcul par blocs du moteur prend en charge les K-quants, pas Q4_0 : 17 s par étape contre 50 s (Qwen, 256x256).
- **Encodeur de texte libéré après usage** (`--params-backend te=disk`), pour limiter la RAM.

Q3_K a été testé : fichier plus petit, mais pas plus rapide.

![Q4_K_M, Q4_K, Q3_K, puis Q4_K avec TOKENS=64](images/variantes-288x512.png)

*De gauche à droite : Q4_K_M, Q4_K, Q3_K, Q4_K avec `TOKENS=64`.*

## Limites connues

- Réduire le remplissage change un peu l'image à graine égale. La qualité n'a été comparée que sur deux scènes ; sur celle-ci (512 à gauche, 64 à droite), un faux texte est apparu sous l'enseigne.
- `gen`, `bench`, la conversion et le correctif ont été testés séparément. `setup` n'a pas encore été exécuté d'un seul tenant.
- Aucune mesure sur un processeur de bureau pour l'instant.
- Sur FLUX.2 Klein distillé, le negative prompt est peu efficace à cfg 1.0.

![Remplissage 512 à gauche, 64 à droite](images/texte-512-vs-64.png)

## Licences des composants

- stable-diffusion.cpp : MIT (version utilisée : `400a530`)
- FLUX.2 klein 4B et Qwen3-4B : Apache 2.0
- Qwen-Image-2.1 (option `MODEL=qwen`) : licence de recherche, usage non commercial

Les poids ne sont pas inclus : `setup` les télécharge depuis Hugging Face.
