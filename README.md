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

![Pair plot of selected numerical features](graph1.png)

![Confusion Matrix](confusion_matrix.png)

![ROC Curve](roc_curve.png)