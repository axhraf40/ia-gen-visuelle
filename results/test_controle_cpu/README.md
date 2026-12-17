# Test de contrôle sur CPU

Exécution complète du notebook sur un processeur, avant l'entraînement sur Colab, pour valider le code :

- données : 400 motifs géométriques synthétiques (`SOURCE_DONNEES = "synthetique"`), pas de vraies photos de zelliges ;
- entraînements raccourcis : GAN 25 époques, VQ-VAE 30, PixelCNN 15 ;
- évaluation sur 30 images de test ; LPIPS et diversité non mesurés (poids AlexNet non téléchargeables sur la machine de test).

Ces fichiers prouvent que le pipeline fonctionne de bout en bout. Ils ne remplacent pas les résultats du rapport, qui viennent de l'exécution sur Colab avec le jeu Kaggle.
