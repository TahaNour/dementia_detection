\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{enumitem}
\geometry{margin=2.5cm}

\title{Description des fichiers}
\author{}
\date{}

\begin{document}
\maketitle

\section*{Vue generale}
Ce document decrit le role de chaque fichier principal dans le projet,
de la collecte des donnees jusqu'a l'entrainement et l'evaluation.

\section*{Fichiers principaux}
\begin{longtable}{@{}p{0.32\textwidth}p{0.64\textwidth}@{}}
\toprule
\textbf{Fichier} & \textbf{Role} \\
\midrule
glasses\_cleaning.py &
Filtre le CSV pour conserver uniquement les videos sans lunettes. \\
\addlinespace

download\_videos.py &
Telecharge les videos YouTube par classe a partir du CSV. \\
\addlinespace

timeTrack.py &
Detecte les segments video avec visage visible (detection ou mesh). \\
\addlinespace

batch\_process.py &
Applique timeTrack sur un lot de videos et exporte un Excel de segments. \\
\addlinespace


openface\_batch\_extract.py &
Extrait les CSV OpenFace pour tous les videos (FeatureExtraction). \\
\addlinespace

preprocess\_segments\_sliding\_window.py \\  &
Pipeline en deux passes pour extraire des clips depuis segments Excel. \\
\addlinespace


assign\_person\_ids.py &
Attribue un person\_id par correspondance de visage. \\
\addlinespace

Timesformer/dataset\_builder.py &
Construit les splits train/val/test (70/20/10) de facon stratifiee. \\
\addlinespace

Timesformer/dementia\_clip\_dataset \\ &
Dataset PyTorch + sampling temporel + augmentations. \\
\addlinespace

Timesformer/train.py &
Entrainement TimeSformer avec gel/degel progressif et early stopping. \\
\addlinespace

Timesformer/evaluate.py &
Evaluation complete (rapport, confusion matrix, ROC, results\_eval.json). \\
\addlinespace

requirements.txt &
Liste des dependances Python. \\
\bottomrule
\end{longtable}

\section*{Flux global du projet}
\begin{enumerate}
\item Filtrer le CSV (glasses\_cleaning.py)
\item Telecharger les videos (download\_videos.py)
\item Detecter les segments visage (timeTrack.py)
\item Generer les CSV OpenFace (openface\_batch\_extract.py)
\item Extraire les clips (preprocess\_segments\_sliding\_window.py)
\item Construire les splits (dataset\_builder.py)
\item Entrainement (train.py)
\item Evaluation (evaluate.py)
\end{enumerate}

\section*{Descriptions detaillees par fichier}


\subsection*{glasses\_cleaning.py}
\begin{itemize}[leftmargin=1.2em]
\item Lit le CSV d'origine et conserve les lignes avec \texttt{glasses = no}.
\item Ecrit un nouveau CSV filtre : \texttt{YTDemtalk\_filtred.csv}.
\item Sert de pre-filtrage avant le telechargement des videos.
\item \textbf{Entree :} \texttt{YTDemtalk.csv}
\item \textbf{Sortie :} \texttt{YTDemtalk\_filtred.csv}
\end{itemize}

\subsection*{download\_videos.py}
\begin{itemize}[leftmargin=1.2em]
\item Telecharge les videos YouTube listees dans le CSV.
\item Sauvegarde dans \texttt{downloaded\_videos/dementia} et \texttt{downloaded\_videos/normotypical}.
\item Conserve l'ordre du CSV via des noms de fichiers indexes.
\item Mode resume pour ignorer les fichiers deja telecharges.
\item \textbf{Entree :} \texttt{YTDemtalk\_filtred.csv}
\item \textbf{Sortie :} \texttt{downloaded\_videos/} (MP4 par classe)
\end{itemize}

\subsection*{timeTrack.py}
\begin{itemize}[leftmargin=1.2em]
\item Detecte les segments ou le visage est clairement visible.
\item Supporte deux backends : detection rapide ou face mesh.
\item Accepte fichiers locaux ou URL YouTube (download/stream).
\item Retourne des segments propres avec lissage des gaps.
\item \textbf{Entree :} video MP4 (ou URL)
\item \textbf{Sortie :} liste de segments (console)
\end{itemize}

\subsection*{batch\_process.py}
\begin{itemize}[leftmargin=1.2em]
\item Applique \texttt{timeTrack.process\_video} sur tout le CSV.
\item Genere un Excel a deux feuilles (Dementia / Normotypical).
\item Automatise la segmentation a grande echelle.
\item \textbf{Entree :} CSV videos + dossier videos
\item \textbf{Sortie :} \texttt{segments\_visage.xlsx}
\end{itemize}



\subsection*{preprocess\_segments\_sliding\_window.py}
\begin{itemize}[leftmargin=1.2em]
\item Pipeline en deux passes avec controles stricts.
\item Pass 1 : localisation des pics expressifs depuis Excel.
\item Pass 2 : selection equilibree + extraction des clips 10 frames.
\item Effectue recadrage stable et resize 224x224 pendant l’extraction.
\item Produit des logs d’audit (NO\_FACE, biais de classe).
\item Peut utiliser OpenFace via \texttt{--use-openface}.
\item \textbf{Entree :} Excel segments + videos (optionnel : CSV OpenFace)
\item \textbf{Sortie :} clips PNG par classe + logs
\end{itemize}


\subsection*{assign\_person\_ids.py}
\begin{itemize}[leftmargin=1.2em]
\item Assigne un \texttt{person\_id} conservateur via correspondance de visages.
\item Utilise InsightFace + seuils cosinus stricts.
\item Evite les fuites entre train/val/test.
\item \textbf{Entree :} CSV filtre + videos \texttt{downloaded\_videos/}
\item \textbf{Sortie :} CSV enrichi avec \texttt{person\_id}
\end{itemize}

\subsection*{openface\_batch\_extract.py}
\begin{itemize}[leftmargin=1.2em]
\item Lance OpenFace FeatureExtraction sur tous les videos MP4.
\item Genere un CSV par video dans \texttt{openface\_csv/}.
\item Supprime les anciens CSV avant de relancer le batch.
\item \textbf{Entree :} \texttt{downloaded\_videos/} (MP4)
\item \textbf{Sortie :} \texttt{openface\_csv/*.csv}
\end{itemize}

\subsection*{Timesformer/dataset\_builder.py}
\begin{itemize}[leftmargin=1.2em]
\item Construit les splits train/val/test (70/20/10).
\item Split au niveau personne si \texttt{person\_id} disponible.
\item Equilibre les clips par classe via interleaving.
\item Sauvegarde \texttt{train.json}, \texttt{val.json}, \texttt{test.json}.
\item \textbf{Entree :} clips classes + CSV personnes (optionnel)
\item \textbf{Sortie :} \texttt{splits/*.json}
\end{itemize}

\subsection*{Timesformer/dementia\_clip\_dataset.py}
\begin{itemize}[leftmargin=1.2em]
\item Dataset PyTorch pour TimeSformer.
\item Charge les clips et retourne un tenseur en format \texttt{[T,C,H,W]}.
\item Ajoute jitter temporel et drop de frames (train uniquement).
\item Augmentations spatiales fortes sur train, deterministes sur val/test.
\item \textbf{Entree :} \texttt{splits/*.json} + dossiers de frames
\item \textbf{Sortie :} batches PyTorch \texttt{video}, \texttt{label}
\end{itemize}

\subsection*{Timesformer/train.py}
\begin{itemize}[leftmargin=1.2em]
\item Entraine TimeSformer en classification binaire.
\item Supporte class weights, gradient checkpointing, et courbe de loss.
\item Degel progressif : backbone gele, degel des derniers blocks sur plateau.
\item Sauvegarde le meilleur checkpoint sur \texttt{val\_loss} et evalue sur test.
\item \textbf{Entree :} \texttt{splits/*.json} + frames
\item \textbf{Sortie :} checkpoint + logs \texttt{runs/}
\end{itemize}

\subsection*{Timesformer/evaluate.py}
\begin{itemize}[leftmargin=1.2em]
\item Charge un checkpoint et evalue sur le test set.
\item Genere rapport de classification, matrices de confusion, ROC, scores par classe.
\item Supporte selection de seuil (argmax, fixed, auto).
\item Sauvegarde \texttt{results\_eval.json}.
\item \textbf{Entree :} checkpoint + \texttt{splits/test.json}
\item \textbf{Sortie :} \texttt{results\_eval.json} + figures
\end{itemize}

\subsection*{requirements.txt}
\begin{itemize}[leftmargin=1.2em]
\item Liste complete des dependances Python pour tous les scripts.
\item \textbf{Entree :} n/a
\item \textbf{Sortie :} environnement Python installe
\end{itemize}

\end{document}