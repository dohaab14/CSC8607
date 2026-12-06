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

## EXO 3
**1) Mesures** (H100 entier, batch 64)

| Config | Données | img/s | Mémoire (Go) | Compilation (s) |
|---|---|---|---|---|
| fp32 | synth | 731 | 5,95 | – |
| tf32 | synth | 1666 | 5,93 | – |
| bf16 | synth | 1996 | 3,29 | – |
| bf16-cl | synth | 3269 | 3,29 | – |
| bf16-cl-compile | synth | 4216 | 3,07 | 45,9 |
| bf16-cl | raw w1 | 252 | 3,29 | – |
| bf16-cl-compile | raw w1 | 283 | 3,07 | 4,8 |
| bf16-cl | raw w3 | 1838 | 3,29 | – |
| bf16-cl-compile | raw w3 | 1095 | 3,07 | 5,2 |
| bf16-cl | small w1 | 449 | 3,29 | – |
| bf16-cl-compile | small w1 | 336 | 3,07 | 4,2 |
| bf16-cl | small w3 | 1643 | 3,29 | – |
| bf16-cl-compile | small w3 | 2063 | 3,07 | 5,4 |

**2)** fp32-synthetic donne 731,3 img/s et ref-synth 729,7 img/s : l'écart est
de 0,2 %. Les mesures synthétiques sont donc très fiables. Un écart de moins
de 1 % entre deux configurations ne veut rien dire.

**3) Gain de chaque étape**
- TF32 : ×2,3. Les convolutions fp32 utilisent enfin les Tensor Cores.
- bf16 : ×1,2. Les nombres prennent 2 fois moins de place, donc moins de
  données à déplacer en mémoire (la mémoire passe de 5,95 à 3,29 Go).
- channels_last : ×1,6. C'est l'ordre des données que préfèrent les Tensor
  Cores : plus besoin de les réorganiser avant chaque convolution.
- compile : ×1,3. Plusieurs petites opérations sont fusionnées en une seule,
  donc moins d'allers-retours en mémoire.
- Au total : ×5,8 (de 731 à 4216 img/s).

**4) Avec de vraies images**
Avec de vraies images, on est toujours très en dessous du débit synthétique
(3269 et 4216 img/s) : le GPU attend les images, donc **le goulot est le
chargement**.
- Avec 1 worker, j'avais prévu environ 257 img/s (raw) et 620 img/s (small).
  Je mesure 252 et 449 : la prévision est bonne pour raw, un peu trop
  optimiste pour small.
- Avec 3 workers sur raw, j'avais prévu au plus 770 img/s, mais je mesure
  1838. Ce résultat ne colle pas. Les mesures varient énormément
  (de 1402 à 2651), donc elles ne sont pas fiables. Je n'ai pas
  d'explication certaine.
- compile ne rapporte rien quand le chargement limite : parfois c'est mieux,
  parfois moins bien, au hasard du bruit.
- Avec 1 worker, les mesures varient beaucoup (par exemple de 320 à 455),
  car le CPU est partagé avec d'autres utilisateurs.
- Lien avec Amdahl : si le chargement est la partie lente, accélérer le GPU
  ne change presque rien au temps total.

**5)** Un worker fournit environ 257 img/s (raw) ou 620 img/s (small).
Pour suivre 4216 img/s, il faudrait environ 16 workers en raw et 7 en small.
Les 30 cœurs d'un nœud arcadia suffiraient pour un seul H100, mais pas si le
nœud est partagé entre plusieurs GPU.

**6) Compilation**
La première compilation prend 45,9 s, les suivantes seulement 4 à 5 s.
PyTorch garde les noyaux déjà compilés dans un cache et les réutilise.
Un pas dure 19,6 ms sans compile et 15,2 ms avec compile : on gagne 4,4 ms
par pas.
- Sans cache : 45,9 s / 4,4 ms ≈ 10 400 pas pour rentabiliser.
- Avec cache : 5 s / 4,4 ms ≈ 1 100 pas.
Deux époques font 402 pas : compile n'est **pas rentable** ici.

**7)** Batch maximal en bf16 : 2200, contre 1128 en fp32, soit environ ×2.
C'est ce que prédit le cours : les activations remplissent la mémoire, et en
bf16 chaque nombre prend 2 octets au lieu de 4.

**8) Entraînement court (bf16 + channels_last + compile, small, 3 workers)**

| Époque | Temps (s) | img/s | Top-1 val |
|---|---|---|---|
| 0 | 50,1 | 257 | 0,990 |
| 1 | 12,3 | 1044 | 0,996 |

La première époque est plus lente, car elle contient la compilation du modèle
(environ 40 s) et le démarrage des workers.
La seconde époque prend 12,3 s, contre 18,9 s pour ref-raw (exercice 1). L'accélération totale est donc d'environ **×1,5**.
C'est beaucoup moins que le ×5,8 obtenu en synthétique, car avec de vraies images, c'est le chargement des données qui limite la vitesse.

## EXO 4

**1)** NCCL passe par **NET/Socket** (TCP, sans InfiniBand). Un all-reduce de
102 Mo prend 878,7 ms, à 0,12 Go/s, soit environ 1 Gbit/s : c'est de
l'**Ethernet 1 Gigabit**.

**2)**

| Config | Pas (ms) | img/s | S | E |
|---|---|---|---|---|
| l4-x1 | 138,2 | 463,1 | 1 | – |
| l4-x2 | 865,3 | 147,9 | 0,32 | 0,16 |
| l4-x2-bf16hook | 462,4 | 276,8 | 0,60 | 0,30 |
| l4-x1-accum8 | 1051,3 | 487,0 | 1 | – |
| l4-x2-accum8-bf16hook | 1372,6 | 746,1 | 1,53 | 0,77 |

**3)** t_c ≈ 810 ms pour 94 Mo. Le temps mesuré (865 ms) est entre
t1 + t_c (948 ms) et max(t1, t_c) (810 ms). Le recouvrement a caché environ
83 ms de calcul.

**4)** bf16-hook rend le pas 2 fois plus rapide, car on envoie 2 fois moins de
données. Le risque : des gradients moins précis.

**5)** Amdahl ne marche pas ici, car ajouter un GPU ajoute de la
communication. Prédiction : 1051 + 405 − 83 ≈ 1373 ms. Mesuré : 1372,6 ms.

**6)** Le DDP est rentable si le calcul dure longtemps par rapport à la
communication. Leviers : l'accumulation (prix : un batch plus grand) et la
compression bf16 (prix : moins de précision).

**7)** AdamW : multiplier le taux d'apprentissage par la racine du facteur
(×1,4 puis ×4). SGD : le multiplier par le facteur (×2 puis ×16).

**8)** Même graine pour avoir le même modèle partout ; données différentes
pour ne pas calculer deux fois la même chose. Sans `set_epoch`, l'ordre des
images serait le même à chaque époque. Sans `no_sync`, on communiquerait
8 fois au lieu d'une : même résultat, mais beaucoup plus lent.

## EXO 5
| Variante | Mo | ms | 1er appel (s) | Top-1 |
|---|---|---|---|---|
| fp32-eager | 94,3 | 55,9 | 0,1 | 0,998 |
| fp32 | 94,3 | 37,8 | 47,8 | 0,998 |
| bf16 | 47,2 | 20,9 | 6,3 | 0,998 |
| int8 | 23,9 | 12,7 | 3,8 | 0,998 |

**2)** Rapport 3,95 : biais et échelles restent en fp32. Le state_dict garde les anciens poids, donc trop gros.
**3)** int8 ×3 plus rapide que le fp32 compilé, la bonne référence (même compilateur). Gain grâce à VNNI, pas d'AMX.
**4)** Top-1 inchangé, mais tâche trop facile. Calib10 : accord 0,998, écart 0,101 ; calib200 : 1,0 et 0,093. Plus de calibration = meilleure échelle.
**5)** 4 threads : ×3, pas ×4. int8 sur 1 thread ≈ fp32 sur 4 threads.
**6)** La quantification dynamique ne touche que les couches linéaires, et un ResNet est surtout fait de convolutions.

## Rapport final

**1) Comparatif**
| Config | Matériel | Données | img/s | Mém. (Go) | Époque (s) |
|---|---|---|---|---|---|
| ref fp32 | H100 | raw w3 | 728 | 5,95 | 18,9 |
| bf16+cl+compile | H100 | synth | 4216 | 3,07 | – |
| bf16+cl+compile (train) | H100 | small w3 | 1044 | – | 12,3 |
| DDP x2 | 2×L4 | synth | 148 | – | – |
| DDP x2 accum8+bf16 | 2×L4 | synth | 746 | – | – |
| Inférence int8 | CPU 4 threads | – | 12,7 ms/img | 23,9 Mo | – |

**2) Écart au DDP idéal** : les données sont synthétiques, donc pas de
chargement. Presque toute la perte vient de la communication : 810 ms par
all-reduce sur Ethernet 1 Gbit/s, contre 138 ms de calcul. La synchronisation coûte peu : le modèle t1 + t_c − t_rec prédit la mesure à 1 ms près.

**3) Recommandation**
Entraînement : bf16 + channels_last sur un seul GPU, images small, le plus de
workers possible. compile seulement pour un entraînement long (plus de 1000 pas). Pas de DDP sur ce réseau.
Déploiement CPU : int8 (4 fois plus petit, 3 fois plus rapide, même précision).