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


J'ai obtenu un H100 entier (95 Go de mémoire), et pas un MIG de 12 Go.

**1) Résultats**

| Mesure | Débit (images/s) | Pic mémoire (Go) | Temps d'une époque (s) |
|---|---|---|---|
| ref-synth | 729,7 | 5,95 | – |
| ref-raw | 727,6 | 5,95 | 18,9 |

**2) Estimation de la mémoire**

Le modèle a 23,5 millions de paramètres. Chaque paramètre prend 4 octets en
fp32, donc les poids prennent 94 Mo.
Pendant l'entraînement, on garde 4 copies de cette taille : les poids, les
gradients, et deux mémoires pour AdamW. Cela fait 4 × 94 Mo ≈ 0,38 Go.
Les activations prennent 84 Mo par image. Avec 64 images : 84 × 64 ≈ 5,38 Go.
Total estimé : 0,38 + 5,38 ≈ 5,76 Go.
La mesure donne 5,95 Go, soit environ 0,2 Go de plus.
Cette différence vient de petites choses que l'estimation ne compte pas :
la mémoire de travail des convolutions (cuDNN), le batch d'images lui-même
et des tampons temporaires.

**3) ref-async**

Sans attendre le GPU, l'appel semble durer 15,6 ms. En réalité, le pas
d'entraînement dure 86,2 ms.
Le CPU donne les ordres au GPU puis continue tout de suite, sans attendre
que le GPU ait fini.
Si on ne met pas `torch.cuda.synchronize()`, on mesure seulement le temps
pour donner les ordres, pas le temps du calcul. La mesure serait environ
5 fois trop optimiste.

**4) Batch maximal**

Le batch maximal en fp32 est de 1128 images.
Le cours annonçait environ 120, mais pour un MIG de 12 Go.
Mon GPU a environ 8 fois plus de mémoire, et 1128 est environ 8 fois 140.
C'est cohérent : ce sont les activations qui remplissent la mémoire, donc
plus il y a de mémoire, plus on peut mettre d'images dans un batch.

**5) ref-raw comparé à ref-synth**

Les deux débits sont presque identiques (727,6 contre 729,7 images/s).
Cela veut dire que les 3 workers arrivent à préparer les images assez vite :
le GPU n'attend pas les données.
En fp32, c'est donc le calcul du GPU qui limite la vitesse, pas le
chargement des images.
Si on accélère le GPU (avec bf16 ou compile), le chargement des images
pourrait devenir le nouveau point de blocage.

## EXO 2

![alt text](image.png)

**1) Débits**

| Configuration | Débit (images/s) |
|---|---|
| raw-w0 | 190,2 |
| raw-w1 | 280,6 |
| raw-w2 | 610,8 |
| raw-w3 | 723,0 |
| raw-w3-nopin | 634,9 |
| small-w0 | 335,4 |
| small-w3 | 722,2 |

**2) Effet du nombre de workers**

Plus il y a de workers, plus le débit augmente : on passe de 190 à 723 images/s.
Avec 3 workers, on atteint presque le débit synthétique (729,7) : le GPU
n'attend plus les images.
On ne peut pas dépasser 3 workers utiles, car on n'a que 4 CPU. Un CPU sert au
processus principal (celui qui envoie les calculs au GPU). Il reste donc 3 CPU
pour les workers. Avec plus de workers, ils se partageraient les mêmes CPU et
n'iraient pas plus vite.
Avec 1 et 2 workers, les mesures varient beaucoup (par exemple 503 à 718 pour
w2), car les CPU du nœud sont partagés avec d'autres utilisateurs.

**3) Effet de pin_memory**

Sans pin_memory, le débit baisse de 723 à 635 images/s, soit environ 12 % de
moins.
pin_memory place les batchs dans une zone de la RAM qui ne peut pas être
déplacée. Le GPU peut alors copier ces données directement et en arrière-plan,
pendant que le CPU continue son travail. Sans pin_memory, il faut d'abord
faire une copie intermédiaire, ce qui ralentit le transfert.

**4) Pourquoi small est plus rapide**

Les images small sont déjà réduites (256 pixels sur le petit côté). Le CPU a
donc moins de pixels à décoder et à redimensionner qu'avec les JPEG d'origine,
qui sont plus grands.
Le modèle voit presque les mêmes images, car dans les deux cas elles sont
recadrées en 224 × 224. La seule différence : quand le recadrage zoome sur
une petite zone, l'image small a un peu moins de détails.

**5)** D'après la formule 1/D_w0 ≈ t_d + 1/D_synth, le temps de décodage d'une
image est d'environ 3,9 ms avec raw et 1,6 ms avec small.
Un worker peut donc préparer environ 257 images par seconde avec raw, et
environ 620 images par seconde avec small.
Avec 3 workers, on peut fournir environ 770 images par seconde avec raw, et
environ 1860 images par seconde avec small.
Si le GPU devient plus rapide que ces valeurs, les 3 workers ne suffiront plus
et le GPU devra attendre les images.

**6) Traces**
![alt text](image-1.png)
![alt text](image-2.png)

Sur les deux traces, la ligne jaune du GPU est presque continue : le GPU ne s'arrête jamais pour attendre les images.
Les 3 workers préparent donc les images assez vite.
Raw et small sont tous les deux **limités par le calcul**, pas par les données.

**7) Fraction du débit synthétique**

Meilleure configuration : raw-w3, avec 723,0 / 729,7 ≈ **99 %** du débit
synthétique.