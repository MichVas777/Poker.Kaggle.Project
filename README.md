# Predicting the winners of a Poker Tournament.
In this repository, I attempt to apply Machine Learning to Poker tournaments using data from "Poker Tournament Survivorship and Profitability" Kaggle challenge(https://www.kaggle.com/datasets/sergionefedov/poker-tournament-survivorship/data) to predict who ends up making a profit.
## Overview
Originally, this dataset was meant to be used to determine if either skill or luck determines your success in poker. Instead, the task for this repository would be to successfully predict who would end up leaving the poker table with a profit. The easiest way to do this would be to find the delta value of both the inital and final bankroll, but that would be boring and most likely result in the program getting an easy 100% accuracy rating. I decided to complete this task with a Random Forest Classifier. This model ended up achieving a ROC-AUC score of 98.11%. It was able to successfully predict 99% of the players that lost and 74% of the players that were profitable.
## Data
This dataset contains numeric values in a `.csv` format. It is made up of 17 features and 45,000 rows. `profitable` is the target value, `player_id` has string values, `went_broke` is categorial, `tournaments_played` `avg_field_size` `bankroll_buyins` are integers, and the other 11 features are floats.

| player_id   |   skill |   bankroll_mgmt |   tilt_control |   study_hours_week |   tournaments_played |   avg_field_size |   avg_buyin |   bankroll_buyins |   itm_rate |   final_table_rate |   win_rate |   biggest_cash_x |   final_bankroll_bi |   realized_roi |   went_broke |   profitable |
|:------------|--------:|----------------:|---------------:|-------------------:|---------------------:|-----------------:|------------:|------------------:|-----------:|-------------------:|-----------:|-----------------:|--------------------:|---------------:|-------------:|-------------:|
| PLR000000   |    3.35 |            4.74 |           5.67 |                0.7 |                   29 |              448 |       12.74 |                 9 |       13.3 |               6.67 |      0     |              5   |                 0   |          -55.7 |            1 |            0 |
| PLR000001   |    5.49 |            6.5  |           2.81 |               13.8 |                  634 |              157 |       41.91 |                76 |       15.3 |               2.05 |      0.315 |             25.7 |                67.3 |           -1.3 |            0 |            0 |
| PLR000002   |    4.87 |            4.62 |           8.88 |                7.4 |                  185 |               32 |       26.81 |                10 |        6.7 |               0    |      0     |              6.4 |                 0.2 |          -60.3 |            1 |            0 |
| PLR000003   |    4.81 |            5.84 |           5.53 |                6.1 |                   44 |              149 |       27.25 |                45 |       20.5 |               0    |      0     |              7.2 |                44.3 |           -1.4 |            0 |            0 |
| PLR000004   |    5.65 |            4.3  |           3.74 |                5.6 |                   13 |             1000 |      281.51 |                22 |       15.4 |               7.69 |      0     |             16   |                38.6 |          118.2 |            0 |            1 |


## Clean Up
Thankfully this dataset doesn't have any repeating or missing values in it. To avoid using the delta value to determine the profitability, it would be best to drop the features `final_bankroll_bi`, `realized_roi`, and `went_broke` since they provide hints on the outcome of every player. Alongside these, `player_id` and `profitable` can also be removed since one doesn't add any value to the prediction and the other is the target value for this task.

## Visualization
Below are multiple graphs that compare the features `skill`, `bankroll_mgmt`, `tilt_control`, `study_hours_week`, `tournaments_played` to one another.

![Pair plot of selected numerical features](graph1.png)
At first glance, all the graphs look like a mess due to all the 45,000 players in the dataset. It's hard to make out any patters. Since the house always wins in the long run, I understand why most of these graphs appear to have points that spread out evenly. One pattern that I did notice was in the 4 graphs along the left side. I can see that most of the profitable people tend to have a high skill value leading to most of the points being on the right half of the graph.

In the end, a poker player can have either one of two outcomes; they can leave without making a profit or they can succeed. With this as my target, I decided to go with a classification model. As I mentioned in the overview I want to avoid going with the easy route. To avoid this, the features `player_id`, `profitable`, `final_bankroll_bi`, `realized_roi`, and `went_broke` in the dataset would need to be dropped since one is just an identifier, one is the target value we are trying to predict, and the others can result in the model getting an unrealistic perfect score.
![Confusion Matrix](confusion_matrix.png)
![ROC Curve](roc_curve.png)

The classification model was able to achieve an ROC-AUC score of 98.11%. It was able to predict the non-profitable player (99%), but had trouble predicting the ones that profited (74%). There was a larger number of false positives produced by the RandomForestClassifier. This could be due to the idea that someone with a high skill level can only take advantage of that if they play a lot of tournaments or that a low-skilled player with a high bankroll has a higher chance of winning compared to a highly skilled player with a smaller bankroll.

## Overview of files
- `test.ipynb`: loads the data, the feature table, graphs, cleaning, and trains the model
- `poker.csv`: dataset (*the webpage doesn't appear anymore so here it is if someone wants to download it*)
