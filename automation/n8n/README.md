# Automatisation n8n (TP4)

L'API FetoVision envoie ses événements à un **webhook n8n** ; deux workflows prêts à importer
s'occupent du reste.

| Fichier | Déclencheur | Ce qu'il fait |
|---|---|---|
| `fetovision_alertes.json` | Webhook `POST /webhook/fetovision` | Ajoute chaque événement au classeur Google Sheets (feuille **Journal**) ; pour une **alerte de croissance**, envoie aussi un e-mail au médecin (nœud IF). |
| `fetovision_rapport_hebdo.json` | Chaque lundi à 8 h | Lit `GET /api/stats?days=7` (nœud HTTP Request), met les chiffres en forme (nœud Code) et envoie le rapport de la semaine par e-mail. |
| `exemple_alerte.json` | | Exemple de message envoyé par l'API, pour tester le webhook à la main. |

## Événements envoyés par l'API

| Événement | Quand | Contenu |
|---|---|---|
| `examen.cree` | À chaque nouvel examen | Code de la patiente, date, terme, EPF, percentile, mesures, lien vers le dossier |
| `alerte.croissance` | Poids fœtal estimé < p10 ou > p90, à la création de l'examen ou après une correction | Le même contenu |
| `test` | Bouton « Envoyer un événement de test » (écran Automatisations, administrateurs) | Un message de test |

Chaque événement porte l'en-tête `X-FetoVision-Event` et, si `N8N_SECRET` est défini,
l'en-tête `X-FetoVision-Secret`, que le webhook vérifie (identifiant **Header Auth**).
L'API enregistre chaque envoi : statut `envoye`, `echec` (code HTTP ou n8n injoignable) ou `desactive` (pas
d'URL configurée). L'écran **Automatisations** de l'interface les affiche.

Aucune donnée identifiante ne part vers n8n : seulement le code pseudonyme de la patiente
(loi 09-08, CNDP).

Workflows vérifiés de bout en bout avec n8n 2.50 : import, contrôle du secret (200, ou 403 sans le bon
secret), branche d'alerte jusqu'à l'e-mail, rapport hebdomadaire (HTTP Request puis Code) contre l'API.
Le fichier docker-compose.yml lance l'image n8n 3.6 : ces nœuds n'y changent pas. Une panne de Google
Sheets n'empêche pas l'e-mail d'alerte (le journal continue en cas d'erreur).

## Mise en route

1. **Lancer n8n.** Avec Docker Compose, à la racine du dépôt :

   ```bash
   # .env : N8N_SECRET=<une longue chaîne aléatoire>, N8N_WEBHOOK_URL=http://n8n:5678/webhook/fetovision
   docker compose --profile automation up --build
   ```

   n8n s'ouvre sur <http://localhost:5678> (créer le compte propriétaire au premier lancement).
   Sans Docker Compose : toute instance n8n fait l'affaire (n8n Cloud, Docker seul) ; l'API doit pouvoir
   joindre son adresse.

2. **Créer les identifiants** (menu *Credentials*) :
   - **Header Auth**, nommé « FetoVision · secret partagé » : *Name* `X-FetoVision-Secret`, *Value* la même
     valeur que `N8N_SECRET` dans le `.env` de l'API ;
   - **SMTP** (« SMTP du cabinet ») : par exemple Gmail avec un mot de passe d'application ;
   - **Google Sheets OAuth2** (« Google Sheets »).

3. **Importer les deux workflows** (*Workflows › Import from File*), puis dans chacun :
   - choisir les identifiants créés à l'étape 2 sur les nœuds signalés ;
   - remplacer `REMPLACER_PAR_L_ID_DU_CLASSEUR` par l'identifiant du classeur Google Sheets (la partie
     de son adresse entre `/d/` et `/edit`) et créer une feuille **Journal** ;
   - remplacer les adresses `@cabinet.example` des e-mails ;
   - rapport hebdomadaire : adapter l'adresse de l'API si elle ne tourne pas dans Docker Compose
     (`http://host.docker.internal:8000` quand n8n est dans Docker et l'API sur le poste Windows).

4. **Activer** les workflows (bouton *Active*), puis renseigner l'URL de production du webhook côté API :

   ```dotenv
   N8N_WEBHOOK_URL=http://localhost:5678/webhook/fetovision     # API lancée sur le poste
   N8N_SECRET=<la même valeur que l'identifiant Header Auth>
   UI_URL=http://localhost:8501                                  # liens « Ouvrir le dossier » des e-mails
   ```

   Redémarrer l'API, puis : écran **Automatisations › Envoyer un événement de test**. Le statut doit
   passer à « envoyé » et une ligne apparaître dans la feuille Journal.

## Tester le webhook sans l'API

```bash
curl -X POST http://localhost:5678/webhook/fetovision \
  -H "Content-Type: application/json" -H "X-FetoVision-Secret: <N8N_SECRET>" \
  -d @automation/n8n/exemple_alerte.json
```

Réponse `200` : le workflow a démarré (ligne dans le Journal, e-mail d'alerte). Réponse `403` : secret
différent de l'identifiant Header Auth. Pendant la mise au point, le bouton *Listen for test event*
de n8n écoute sur `/webhook-test/fetovision`.
