# Pourquoi j’ai créé LIFT

[Read in English](WHY-LIFT.md) · [Périmètre de l’implémentation, en anglais](CAPABILITIES.md)

LIFT part d’un objectif de conception : rendre le calcul tensoriel et le calcul
quantique visibles dans une même infrastructure de compilation, avec des types,
des vérifications et une analyse des ressources explicites. C’est un framework
de recherche écrit en Rust pour explorer cet objectif.

Des représentations intermédiaires pour l’IA existent déjà. La question qui motive
LIFT est plus précise : quelles informations conserver, quels contrats vérifier
et quels outils construire autour de cette représentation ?

## Ce qu’une représentation intermédiaire change

Un compilateur transforme rarement un programme source en code machine en une
seule étape. Il travaille sur des représentations intermédiaires, ou IR : des
modèles qui rendent certaines propriétés du calcul faciles à exprimer et à
transformer.

Prenons une multiplication de matrices. À un niveau, c’est une opération sur des
tenseurs avec des formes et des types d’éléments. À un autre, elle devient des
boucles, des accès mémoire et des instructions arithmétiques. La vue de bas
niveau sert à produire du code. Celle de haut niveau permet de demander si les
matrices sont compatibles, si une activation peut être combinée à une opération,
ou quelle quantité de stockage intermédiaire une séquence nécessite.

Le quantique introduit d’autres questions : quels qubits une porte consomme,
où vont ses résultats, quel paramètre de rotation elle utilise, et sur quelles
hypothèses de ressources repose le circuit. Effacer ces concepts trop tôt rend
l’analyse du domaine plus difficile. Les conserver ouvre la possibilité de
vérifier et de transformer le programme avant de choisir sa représentation
d’exécution.

C’est à ce niveau que LIFT se place.

## L’IA a besoin d’informations au-delà de l’arithmétique

Dans LIFT, une opération tensorielle possède un nom, des opérandes typés, des
résultats et des attributs dans une représentation SSA. En SSA, chaque valeur
est définie une seule fois ; les opérations suivantes y font explicitement
référence. Cette structure permet de suivre les dépendances de données.

Le dialecte tensoriel y ajoute le sens du domaine. Une forme, un type d’élément
ou un attribut de convolution fait partie du modèle manipulé par le compilateur.
Certaines opérations disposent de vérifications de formes, de types et d’arité.
Le catalogue complet ne possède pas encore des contrats d’une couverture égale.

Ce socle permet de poser des questions concrètes :

- Cette opération prise en charge reçoit-elle des entrées compatibles et
  produit-elle un résultat conforme à sa déclaration ?
- Une transformation prise en charge peut-elle simplifier cette séquence en
  conservant le comportement qu’elle représente ?
- Que disent les formules statiques disponibles sur son travail et son stockage
  tensoriel ?
- Le programme respecte-t-il un budget configuré, ou manque-t-il des informations
  pour prendre cette décision ?

Ce sont des questions de compilation. Entraîner un modèle, choisir le meilleur
kernel GPU ou mesurer la latence réelle d’un service nécessite d’autres outils
et d’autres preuves.

## Pourquoi intégrer le calcul quantique ?

Le calcul tensoriel et le calcul quantique ont des sémantiques différentes.
Un qubit conserve ses propres contraintes ; les règles de copie des valeurs
classiques ne lui sont pas appliquées automatiquement. Les domaines partagent
l’infrastructure, avec des familles d’opérations et des vérifications distinctes.

Pour les graphes de fonctions pris en charge, le vérificateur quantique détecte
les consommations répétées et les qubits non restitués, contrôle les opérandes
et résultats des portes, et valide les paramètres de rotation. Il ne prouve pas
la correction de programmes quantiques avec un contrôle de flux général. Les
modèles de bruit et de matériel restent des hypothèses analytiques explicites.

Le dialecte hybride fournit un emplacement pour représenter des opérations
classiques–quantiques et les contrats de leurs valeurs. La question de recherche
est de savoir comment un compilateur peut raisonner entre ces domaines tout en
gardant leurs propriétés accessibles à l’analyse. Le projet ne fournit pas encore
de boucle générale d’exécution hybride, de moteur d’autodifférentiation ni de
runtime d’entraînement VQE/QAOA fonctionnel.

Une représentation commune constitue un socle pour ces travaux. Le système
d’exécution doit encore être développé et évalué.

## Les autres IR répondent déjà à des besoins importants

Chaque technologie a son objectif. Les documentations officielles restent la
référence pour évaluer leurs comportements pris en charge.

| Technologie | Sa contribution | Son rapport avec LIFT |
| --- | --- | --- |
| [LLVM IR](https://llvm.org/docs/LangRef.html) | Une représentation SSA de bas niveau pour l’optimisation et la génération de code. | LIFT abaisse un sous-ensemble tensoriel CPU vers LLVM IR. |
| [MLIR](https://mlir.llvm.org/) | Des dialectes extensibles et plusieurs niveaux d’abstraction, dont ceux du machine learning. | Une autre base crédible pour cette conception ; aucun pont LIFT/MLIR n’existe actuellement. |
| [StableHLO](https://openxla.org/stablehlo) | Des opérations ML de haut niveau et la portabilité entre frameworks et compilateurs. | LIFT n’importe ni n’exporte actuellement de StableHLO. |
| [ONNX](https://onnx.ai/onnx/intro/concepts.html) | La représentation des modèles ML et l’interopérabilité des opérateurs. | LIFT exporte de l’ONNX binaire vérifié et importe un petit sous-ensemble FP32 statique au format protobuf-JSON. |
| [QIR](https://github.com/qir-alliance/qir-spec/blob/main/specification/README.md) | Une représentation quantique fondée sur LLVM, qui accueille aussi du calcul classique. | LIFT n’est pas une implémentation QIR et n’en possède pas de backend. |

Dire que les IR existantes ne savent pas représenter l’IA, que MLIR ne peut pas
être étendu au quantique, ou que personne ne représente de programmes
classiques–quantiques serait inexact. La raison d’être de LIFT tient à
l’association de ses abstractions et de ses choix d’implémentation.

## Pourquoi un framework Rust autonome plutôt qu’un dialecte MLIR ?

Utiliser MLIR serait un choix d’ingénierie raisonnable : cette infrastructure
permet de construire des dialectes spécialisés. Réutiliser son écosystème
réduirait la quantité de composants qu’un projet doit maintenir lui-même.

LIFT explore une autre voie : un workspace Rust où la construction de l’IR,
le frontend, les vérificateurs, les passes, les analyses et les exporteurs sont
accessibles par des API Rust. La représentation elle-même devient un objet
d’expérimentation direct. Son modèle de valeurs, ses vérifications de ressources
et les frontières entre passes peuvent évoluer ensemble, dans l’écosystème Cargo.

Ce choix a un coût. LIFT doit maintenir de l’infrastructure, des contrats, des
importeurs et une interopérabilité qu’un écosystème plus large peut déjà fournir.
Une petite implémentation n’est pas automatiquement plus rapide, plus simple à
intégrer ou plus correcte. Aucun benchmark n’établit aujourd’hui une supériorité
générale de LIFT sur ces critères.

Rust ne prouve pas à lui seul la sémantique d’une transformation tensorielle ou
la validité des usages de qubits. Ces propriétés demandent des vérifications et
des tests explicites. Le chemin CPU LLVM exporté dépend également de son runtime
C et de son contrat d’appel documentés.

## Pourquoi rapprocher ressources, vérification et optimisation ?

Un programme peut être structurellement valide et rester inadapté à un budget de
ressources. LIFT expose des estimations statiques du travail, du stockage
tensoriel et de coûts de circuits, en signalant les analyses incomplètes.

La CLI contrôle les budgets d’optimisation configurés avant de remplacer la
sortie. Si une estimation nécessaire est incomplète, le contrôle échoue : le coût
inconnu n’est pas traité silencieusement comme nul. Les passes gérées restaurent
aussi l’IR dans les chemins d’échec pris en charge. L’appelant reçoit un échec
plutôt qu’un graphe partiellement accepté.

Ces mécanismes rendent les contraintes explicites dans une expérimentation.
Les formules statiques ne mesurent toutefois pas le pic réel de mémoire
résidente, la durée d’exécution, l’énergie consommée ou la fidélité obtenue
sur un appareil. Il faut les valider avec de vraies charges et du vrai matériel.

## Que peut-on évaluer aujourd’hui ?

La version 0.5.0 fournit des crates Rust publiées, une CLI, une représentation
textuelle, des contrats de domaine sélectionnés, des passes gérées et un
sous-ensemble d’exécution CPU documenté. Des tests indépendants comparent les
sorties exécutées LLVM/ONNX à des références numériques. Un simulateur idéal de
vecteur d’état fonctionne sur CPU, avec une limite de qubits et un ensemble
restreint de portes IR. Les contrats exacts sont dans
[CAPABILITIES.md](CAPABILITIES.md) et [PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md).

Une première évaluation utile consiste à choisir un petit graphe tensoriel dont
les opérateurs, les formes et les types sont tous pris en charge. On le vérifie,
on inspecte son analyse, on applique des passes sélectionnées, on l’exporte,
puis on compare le résultat exécuté à une référence indépendante.

Réussir à parser un modèle plus grand établit un autre résultat. Cela ne suffit
pas à démontrer son exécution, sa correction numérique ou un gain de performances.

## Les critiques auxquelles LIFT doit répondre

**« Pourquoi ne pas utiliser une chaîne mature ? »** Si elle répond déjà à votre
charge, utilisez-la. LIFT est surtout pertinent lorsque sa représentation, ses
vérifications ou son implémentation Rust sont précisément les éléments que vous
voulez étudier et étendre.

**« Une IR commune résout-elle l’exécution hybride ? »** Non. Transferts de
données, mesure, ordonnancement, différentiation et runtimes matériels nécessitent
encore des implémentations et des évaluations concrètes.

**« Le nombre d’opérations ou de passes démontre-t-il une couverture utile ? »**
Non. Un nom d’opération n’est pas un kernel exécutable. Chaque passe possède
sa couverture sémantique. Les chemins réellement pris en charge et les erreurs
explicites comptent davantage que la taille du catalogue.

**« LIFT a-t-il démontré que cette conception est meilleure ? »** Pas de manière
générale. Il faut des charges représentatives, des comparaisons numériques,
des exécutions soutenues et des compromis d’ingénierie et de performances mesurés
face aux alternatives pertinentes.

L’ambition est de construire un endroit utile pour étudier ces questions : un
modèle commun et inspectable du calcul tensoriel et quantique, où le sens du
domaine et les contraintes de ressources restent visibles pendant les
transformations prises en charge.

## Pour continuer

- [Guide utilisateur](LIFT_Guide.md), en anglais : API, configuration et CLI.
- [Capacités](CAPABILITIES.md), en anglais : implémentation et limites.
- [Sous-ensemble CPU et ABI](PRODUCTION-SUBSET.md), en anglais : contrat exécutable.
- [Guide d’évaluation](STRATEGY.md), en anglais : choix et mesure d’une charge.
- [Code et contributions](https://github.com/rustnew/Lift) : étudier la conception
  et aider à éprouver ses hypothèses.
