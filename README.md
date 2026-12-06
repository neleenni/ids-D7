# ids-D7

Project name: Spotify streaming insights

Authors: Nele Enni, Mia Grossthal, Kelis Laurimäe

Motivation: Genre prediction and finding correlations between popularity and other features (eg danceability).

Goals: 
  1. Predicting music genre from audio features.
  2. Finding correlations between popularity and danceability (and other features like genres). We also check whether danceability with other audio features can predict popularity.

## Data

Link to the original dataset: https://www.kaggle.com/datasets/darrylljk/spotify-tracks?fbclid=IwY2xjawVdmGRleHRuA2FlbQIxMQBwZG9mBHNydGMGYXBwX2lkATAAAR8xaDSW1aacm7ednum7-6fIRU6equP8laZMZuaWRcx-W_K47dc0xLb53Ny7DQ_aem_915nBeB_SXQMVwwawnAT6Q

og_dataset.csv - the original data

spotify-tracks.csv - the cleaned data

## Files

common.py - shared settings used by all scripts: file paths, the list of audio features, and our grouping of the 114 genres into 10 genre families.

dataCleaning.py - cleans og_dataset.csv and writes spotify-tracks.csv. It also has load_clean(), which the other scripts use to read the cleaned data.

genrePrediction.py - goal 1. Predicts the genre (114 genres and 10 genre families) with a baseline, logistic regression, KNN, random forest and gradient boosting. The data is split 80/20 by track_id, so the same song is never in both the training and test set. The evaluation function trains the model, predicts, and reports accuracy, macro F1 and top-3/top-5 accuracy. It also checks robustness with 5-fold cross-validation and with a split by artist.

popularityAnalysis.py - goal 2. Calculates correlations between popularity and the audio features, and tests whether audio features (with and without genre) can predict popularity (R², MAE) and recognise "hit" songs (ROC AUC).

danceabilityAnalysis.py - goal 2. Looks at which features are related to danceability and how well other audio features predict it with linear and gradient boosting models.

graphs.ipynb - notebook that makes all the figures for the poster, using the results of the scripts above.

## How to repeat the analysis

1. Install the libraries: "pip install pandas scikit-learn matplotlib seaborn jupyter".
2. (Optional) Run "python dataCleaning.py" to create spotify-tracks.csv again from og_dataset.csv.
3. Run "python genrePrediction.py", "python popularityAnalysis.py" and "python danceabilityAnalysis.py" to print the results.
4. Open graphs.ipynb and choose Run All to draw the figures. "QUICK = True" uses a smaller sample and gives faster but different numbers, so use "QUICK = False" for the final results.

Someone else can also run the same code on new data to further validate our results.