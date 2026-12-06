## EXO 0

**1) Sortie de `check_env.py` (job 57866)**

```
torch          : 2.14.1+cu130 (CUDA 13.0)
torchvision    : 0.29.2+cu132
torchao        : 0.18.0
CPU alloués    : 4
Drapeaux CPU   : avx512f, avx512_vnni, avx512_bf16
GPU            : NVIDIA H100 NVL
Mémoire GPU    : 95321 Mio au total
bf16 supporté  : True
```

Remarque : mon premier `check_env.py` affichait `torch 2.13.0 (CUDA None)` et
`GPU : aucun`. Trouvant ce résultat anormal, je me suis aidée d'une IA pour
diagnostiquer le problème (torch installé sans CUDA) et réinstaller
torch 2.14.1 / torchvision 0.29.2.

**2)** Avec 4 CPU (1 processus principal + 3 workers), le décodage des JPEG
risque d'être plus lent que le calcul du GPU : l'entraînement sera
probablement **limité par le chargement des données**.

## EXO 1

```sh
Job 54600 sur arcadia-slurm-node-3 ; GPU : MIG-98abd536-0548-5116-b4f8-70a7163dd6fb ; CPU : 4
```