# ids-D7

https://www.kaggle.com/datasets/darrylljk/spotify-tracks?fbclid=IwY2xjawVdmGRleHRuA2FlbQIxMQBwZG9mBHNydGMGYXBwX2lkATAAAR8xaDSW1aacm7ednum7-6fIRU6equP8laZMZuaWRcx-W_K47dc0xLb53Ny7DQ_aem_915nBeB_SXQMVwwawnAT6Q

Project name: Spotify streaming insights
Authors: Nele Enni, Mia Grossthal, Kelis Laurimäe
Motivation: Genre prediction and finding correlations between popularity and other features (eg danceability).
Goals: 
  1. Predicting music genre from audio features.
  2. Finding correlations between popularity and danceability (and other features like genres). We also check whether danceability with other audio features can predict popularity.

What is in which file: we have the og_dataset.csv file (initial data), a clean spotify-tracks.csv file (cleaned data), a python file for the code and previous jupyter notebook files in the notebook folder.

How someone else would repeat your analysis: they could run our tests and predict using new data, that way they could validate further our results.

The file genrePrediction.py divides the data 80/20 for training and testing. We divide according to the track_id, so that same songs wont be in both. The function evaluation trains, predicts and finds the accuracy, macro F1 and top3/5 accuracy 
