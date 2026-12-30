{
 "metadata": {
  "kernelspec": {
   "language": "python",
   "display_name": "Python 3",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.13.16",
   "mimetype": "text/x-python",
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "pygments_lexer": "ipython3",
   "nbconvert_exporter": "python",
   "file_extension": ".py"
  },
  "kaggle": {
   "accelerator": "none",
   "dataSources": [],
   "dockerImageVersionId": 28755,
   "isInternetEnabled": false,
   "language": "python",
   "sourceType": "notebook",
   "isGpuEnabled": false
  }
 },
 "nbformat_minor": 4,
 "nbformat": 4,
 "cells": [
  {
   "cell_type": "markdown",
   "source": [
    "## Amaç\n",
    "\n",
    "Bu çalışmanın amacı, reklam hedeflemesinde kullanılan 1.000 kullanıcı profilini KMeans ile davranışsal segmentlere ayırmaktır. Cinsiyet, konum, eğitim ve gelir gibi kategorik alanlar sayısal veya ikili biçime dönüştürülmüş, yaş aralıkları `age_0` ile `age_100` arasında 101 ikili sütunla temsil edilmiş, küme sayıları silhouette skoruyla karşılaştırılmış ve StandardScaler sonrası üç küme profili incelenmiştir."
   ],
   "metadata": {}
  },
  {
   "cell_type": "code",
   "source": "import pandas as pd",
   "metadata": {
    "_uuid": "8f2839f25d086af736a60e9eeb907d3b93b6e0e5",
    "_cell_guid": "b1076dfc-b9ad-4769-8c92-a6c4dae69d19",
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.781456Z",
     "iopub.execute_input": "2026-12-28T13:40:53.781668Z",
     "iopub.status.idle": "2026-12-28T13:40:53.787898Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.781650Z",
     "shell.execute_reply": "2026-12-28T13:40:53.787119Z"
    }
   },
   "outputs": [],
   "execution_count": 21
  },
  {
   "cell_type": "code",
   "source": "df=pd.read_csv(\"/kaggle/input/datasets/yusufbaranyildiz/segmentaionnn/user_profiles_for_ads.csv\")",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.788916Z",
     "iopub.execute_input": "2026-12-28T13:40:53.791503Z",
     "iopub.status.idle": "2026-12-28T13:40:53.829586Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.791474Z",
     "shell.execute_reply": "2026-12-28T13:40:53.825983Z"
    }
   },
   "outputs": [],
   "execution_count": 22
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.830625Z",
     "iopub.execute_input": "2026-12-28T13:40:53.830935Z",
     "iopub.status.idle": "2026-12-28T13:40:53.867118Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.830906Z",
     "shell.execute_reply": "2026-12-28T13:40:53.866336Z"
    }
   },
   "outputs": [
    {
     "execution_count": 23,
     "output_type": "execute_result",
     "data": {
      "text/plain": "   User ID    Age  Gender  Location Language Education Level  \\\n0        1  25-34  Female  Suburban    Hindi       Technical   \n1        2    65+    Male     Urban    Hindi             PhD   \n2        3  45-54  Female  Suburban  Spanish       Technical   \n3        4  35-44  Female     Rural  Spanish             PhD   \n4        5  25-34  Female     Urban  English       Technical   \n\n   Likes and Reactions  Followed Accounts  Device Usage  \\\n0                 5640                190   Mobile Only   \n1                 9501                375        Tablet   \n2                 4775                187   Mobile Only   \n3                 9182                152  Desktop Only   \n4                 6848                371   Mobile Only   \n\n   Time Spent Online (hrs/weekday)  Time Spent Online (hrs/weekend)  \\\n0                              4.5                              1.7   \n1                              0.5                              7.7   \n2                              4.5                              5.6   \n3                              3.1                              4.2   \n4                              2.0                              3.8   \n\n   Click-Through Rates (CTR)  Conversion Rates  Ad Interaction Time (sec)  \\\n0                      0.193             0.067                         25   \n1                      0.114             0.044                         68   \n2                      0.153             0.095                         80   \n3                      0.093             0.061                         65   \n4                      0.175             0.022                         99   \n\n  Income Level                                      Top Interests  \n0      20k-40k                                  Digital Marketing  \n1        0-20k                                       Data Science  \n2      60k-80k                               Fitness and Wellness  \n3        100k+                                 Gaming, DIY Crafts  \n4      20k-40k  Fitness and Wellness, Investing and Finance, G...  ",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>User ID</th>\n      <th>Age</th>\n      <th>Gender</th>\n      <th>Location</th>\n      <th>Language</th>\n      <th>Education Level</th>\n      <th>Likes and Reactions</th>\n      <th>Followed Accounts</th>\n      <th>Device Usage</th>\n      <th>Time Spent Online (hrs/weekday)</th>\n      <th>Time Spent Online (hrs/weekend)</th>\n      <th>Click-Through Rates (CTR)</th>\n      <th>Conversion Rates</th>\n      <th>Ad Interaction Time (sec)</th>\n      <th>Income Level</th>\n      <th>Top Interests</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>1</td>\n      <td>25-34</td>\n      <td>Female</td>\n      <td>Suburban</td>\n      <td>Hindi</td>\n      <td>Technical</td>\n      <td>5640</td>\n      <td>190</td>\n      <td>Mobile Only</td>\n      <td>4.5</td>\n      <td>1.7</td>\n      <td>0.193</td>\n      <td>0.067</td>\n      <td>25</td>\n      <td>20k-40k</td>\n      <td>Digital Marketing</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>2</td>\n      <td>65+</td>\n      <td>Male</td>\n      <td>Urban</td>\n      <td>Hindi</td>\n      <td>PhD</td>\n      <td>9501</td>\n      <td>375</td>\n      <td>Tablet</td>\n      <td>0.5</td>\n      <td>7.7</td>\n      <td>0.114</td>\n      <td>0.044</td>\n      <td>68</td>\n      <td>0-20k</td>\n      <td>Data Science</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>3</td>\n      <td>45-54</td>\n      <td>Female</td>\n      <td>Suburban</td>\n      <td>Spanish</td>\n      <td>Technical</td>\n      <td>4775</td>\n      <td>187</td>\n      <td>Mobile Only</td>\n      <td>4.5</td>\n      <td>5.6</td>\n      <td>0.153</td>\n      <td>0.095</td>\n      <td>80</td>\n      <td>60k-80k</td>\n      <td>Fitness and Wellness</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>4</td>\n      <td>35-44</td>\n      <td>Female</td>\n      <td>Rural</td>\n      <td>Spanish</td>\n      <td>PhD</td>\n      <td>9182</td>\n      <td>152</td>\n      <td>Desktop Only</td>\n      <td>3.1</td>\n      <td>4.2</td>\n      <td>0.093</td>\n      <td>0.061</td>\n      <td>65</td>\n      <td>100k+</td>\n      <td>Gaming, DIY Crafts</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>5</td>\n      <td>25-34</td>\n      <td>Female</td>\n      <td>Urban</td>\n      <td>English</td>\n      <td>Technical</td>\n      <td>6848</td>\n      <td>371</td>\n      <td>Mobile Only</td>\n      <td>2.0</td>\n      <td>3.8</td>\n      <td>0.175</td>\n      <td>0.022</td>\n      <td>99</td>\n      <td>20k-40k</td>\n      <td>Fitness and Wellness, Investing and Finance, G...</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 23
  },
  {
   "cell_type": "code",
   "source": "df.shape",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.868840Z",
     "iopub.execute_input": "2026-12-28T13:40:53.869182Z",
     "iopub.status.idle": "2026-12-28T13:40:53.875609Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.869148Z",
     "shell.execute_reply": "2026-12-28T13:40:53.874967Z"
    }
   },
   "outputs": [
    {
     "execution_count": 24,
     "output_type": "execute_result",
     "data": {
      "text/plain": "(1000, 16)"
     },
     "metadata": {}
    }
   ],
   "execution_count": 24
  },
  {
   "cell_type": "code",
   "source": "df.isnull().sum()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.876301Z",
     "iopub.execute_input": "2026-12-28T13:40:53.876524Z",
     "iopub.status.idle": "2026-12-28T13:40:53.890922Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.876505Z",
     "shell.execute_reply": "2026-12-28T13:40:53.889875Z"
    }
   },
   "outputs": [
    {
     "execution_count": 25,
     "output_type": "execute_result",
     "data": {
      "text/plain": "User ID                            0\nAge                                0\nGender                             0\nLocation                           0\nLanguage                           0\nEducation Level                    0\nLikes and Reactions                0\nFollowed Accounts                  0\nDevice Usage                       0\nTime Spent Online (hrs/weekday)    0\nTime Spent Online (hrs/weekend)    0\nClick-Through Rates (CTR)          0\nConversion Rates                   0\nAd Interaction Time (sec)          0\nIncome Level                       0\nTop Interests                      0\ndtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 25
  },
  {
   "cell_type": "code",
   "source": "df.info()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.892301Z",
     "iopub.execute_input": "2026-12-28T13:40:53.892845Z",
     "iopub.status.idle": "2026-12-28T13:40:53.914550Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.892813Z",
     "shell.execute_reply": "2026-12-28T13:40:53.913559Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "<class 'pandas.core.frame.DataFrame'>\nRangeIndex: 1000 entries, 0 to 999\nData columns (total 16 columns):\n #   Column                           Non-Null Count  Dtype  \n---  ------                           --------------  -----  \n 0   User ID                          1000 non-null   int64  \n 1   Age                              1000 non-null   object \n 2   Gender                           1000 non-null   object \n 3   Location                         1000 non-null   object \n 4   Language                         1000 non-null   object \n 5   Education Level                  1000 non-null   object \n 6   Likes and Reactions              1000 non-null   int64  \n 7   Followed Accounts                1000 non-null   int64  \n 8   Device Usage                     1000 non-null   object \n 9   Time Spent Online (hrs/weekday)  1000 non-null   float64\n 10  Time Spent Online (hrs/weekend)  1000 non-null   float64\n 11  Click-Through Rates (CTR)        1000 non-null   float64\n 12  Conversion Rates                 1000 non-null   float64\n 13  Ad Interaction Time (sec)        1000 non-null   int64  \n 14  Income Level                     1000 non-null   object \n 15  Top Interests                    1000 non-null   object \ndtypes: float64(4), int64(4), object(8)\nmemory usage: 125.1+ KB\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 26
  },
  {
   "cell_type": "code",
   "source": "df[\"Age\"].value_counts()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.915647Z",
     "iopub.execute_input": "2026-12-28T13:40:53.915986Z",
     "iopub.status.idle": "2026-12-28T13:40:53.932743Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.915960Z",
     "shell.execute_reply": "2026-12-28T13:40:53.931820Z"
    }
   },
   "outputs": [
    {
     "execution_count": 27,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Age\n25-34    255\n35-44    192\n45-54    188\n18-24    166\n55-64    153\n65+       46\nName: count, dtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 27
  },
  {
   "cell_type": "code",
   "source": "import numpy as np\n\nbounds = df['Age'].str.replace('+', '-100', regex=False).str.split('-', expand=True).astype('int64')\nages = np.arange(101)\ndf[[f'age_{i}' for i in ages]] = ((ages >= bounds[0].values[:, None]) & (ages <= bounds[1].values[:, None])).astype('int64')\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.933986Z",
     "iopub.execute_input": "2026-12-28T13:40:53.934769Z",
     "iopub.status.idle": "2026-12-28T13:40:53.985737Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.934745Z",
     "shell.execute_reply": "2026-12-28T13:40:53.984835Z"
    }
   },
   "outputs": [
    {
     "name": "stderr",
     "text": "/tmp/ipykernel_157/2636975630.py:5: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`\n  df[[f'age_{i}' for i in ages]] = ((ages >= bounds[0].values[:, None]) & (ages <= bounds[1].values[:, None])).astype('int64')\n/tmp/ipykernel_157/2636975630.py:5: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`\n  df[[f'age_{i}' for i in ages]] = ((ages >= bounds[0].values[:, None]) & (ages <= bounds[1].values[:, None])).astype('int64')\n/tmp/ipykernel_157/2636975630.py:5: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`\n  df[[f'age_{i}' for i in ages]] = ((ages >= bounds[0].values[:, None]) & (ages <= bounds[1].values[:, None])).astype('int64')\n/tmp/ipykernel_157/2636975630.py:5: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`\n  df[[f'age_{i}' for i in ages]] = ((ages >= bounds[0].values[:, None]) & (ages <= bounds[1].values[:, None])).astype('int64')\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 28
  },
  {
   "cell_type": "code",
   "source": "df.drop('Age', axis=1, inplace=True)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.986956Z",
     "iopub.execute_input": "2026-12-28T13:40:53.987381Z",
     "iopub.status.idle": "2026-12-28T13:40:53.996455Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.987348Z",
     "shell.execute_reply": "2026-12-28T13:40:53.995771Z"
    }
   },
   "outputs": [],
   "execution_count": 29
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:53.998096Z",
     "iopub.execute_input": "2026-12-28T13:40:53.998537Z",
     "iopub.status.idle": "2026-12-28T13:40:54.023786Z",
     "shell.execute_reply.started": "2026-12-28T13:40:53.998503Z",
     "shell.execute_reply": "2026-12-28T13:40:54.022851Z"
    }
   },
   "outputs": [
    {
     "execution_count": 30,
     "output_type": "execute_result",
     "data": {
      "text/plain": "   User ID  Gender  Location Language Education Level  Likes and Reactions  \\\n0        1  Female  Suburban    Hindi       Technical                 5640   \n1        2    Male     Urban    Hindi             PhD                 9501   \n2        3  Female  Suburban  Spanish       Technical                 4775   \n3        4  Female     Rural  Spanish             PhD                 9182   \n4        5  Female     Urban  English       Technical                 6848   \n\n   Followed Accounts  Device Usage  Time Spent Online (hrs/weekday)  \\\n0                190   Mobile Only                              4.5   \n1                375        Tablet                              0.5   \n2                187   Mobile Only                              4.5   \n3                152  Desktop Only                              3.1   \n4                371   Mobile Only                              2.0   \n\n   Time Spent Online (hrs/weekend)  ...  age_91  age_92  age_93 age_94 age_95  \\\n0                              1.7  ...       0       0       0      0      0   \n1                              7.7  ...       1       1       1      1      1   \n2                              5.6  ...       0       0       0      0      0   \n3                              4.2  ...       0       0       0      0      0   \n4                              3.8  ...       0       0       0      0      0   \n\n   age_96  age_97  age_98  age_99  age_100  \n0       0       0       0       0        0  \n1       1       1       1       1        1  \n2       0       0       0       0        0  \n3       0       0       0       0        0  \n4       0       0       0       0        0  \n\n[5 rows x 116 columns]",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>User ID</th>\n      <th>Gender</th>\n      <th>Location</th>\n      <th>Language</th>\n      <th>Education Level</th>\n      <th>Likes and Reactions</th>\n      <th>Followed Accounts</th>\n      <th>Device Usage</th>\n      <th>Time Spent Online (hrs/weekday)</th>\n      <th>Time Spent Online (hrs/weekend)</th>\n      <th>...</th>\n      <th>age_91</th>\n      <th>age_92</th>\n      <th>age_93</th>\n      <th>age_94</th>\n      <th>age_95</th>\n      <th>age_96</th>\n      <th>age_97</th>\n      <th>age_98</th>\n      <th>age_99</th>\n      <th>age_100</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>1</td>\n      <td>Female</td>\n      <td>Suburban</td>\n      <td>Hindi</td>\n      <td>Technical</td>\n      <td>5640</td>\n      <td>190</td>\n      <td>Mobile Only</td>\n      <td>4.5</td>\n      <td>1.7</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>2</td>\n      <td>Male</td>\n      <td>Urban</td>\n      <td>Hindi</td>\n      <td>PhD</td>\n      <td>9501</td>\n      <td>375</td>\n      <td>Tablet</td>\n      <td>0.5</td>\n      <td>7.7</td>\n      <td>...</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>3</td>\n      <td>Female</td>\n      <td>Suburban</td>\n      <td>Spanish</td>\n      <td>Technical</td>\n      <td>4775</td>\n      <td>187</td>\n      <td>Mobile Only</td>\n      <td>4.5</td>\n      <td>5.6</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>4</td>\n      <td>Female</td>\n      <td>Rural</td>\n      <td>Spanish</td>\n      <td>PhD</td>\n      <td>9182</td>\n      <td>152</td>\n      <td>Desktop Only</td>\n      <td>3.1</td>\n      <td>4.2</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>5</td>\n      <td>Female</td>\n      <td>Urban</td>\n      <td>English</td>\n      <td>Technical</td>\n      <td>6848</td>\n      <td>371</td>\n      <td>Mobile Only</td>\n      <td>2.0</td>\n      <td>3.8</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n  </tbody>\n</table>\n<p>5 rows × 116 columns</p>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 30
  },
  {
   "cell_type": "code",
   "source": "df[\"Location\"].value_counts()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.025072Z",
     "iopub.execute_input": "2026-12-28T13:40:54.025441Z",
     "iopub.status.idle": "2026-12-28T13:40:54.040955Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.025394Z",
     "shell.execute_reply": "2026-12-28T13:40:54.040045Z"
    }
   },
   "outputs": [
    {
     "execution_count": 31,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Location\nUrban       350\nSuburban    332\nRural       318\nName: count, dtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 31
  },
  {
   "cell_type": "code",
   "source": "df[\"Language\"].value_counts()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.042606Z",
     "iopub.execute_input": "2026-12-28T13:40:54.042953Z",
     "iopub.status.idle": "2026-12-28T13:40:54.058320Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.042928Z",
     "shell.execute_reply": "2026-12-28T13:40:54.057400Z"
    }
   },
   "outputs": [
    {
     "execution_count": 32,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Language\nEnglish     258\nSpanish     251\nMandarin    250\nHindi       241\nName: count, dtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 32
  },
  {
   "cell_type": "code",
   "source": "df[\"Education Level\"].value_counts()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.059782Z",
     "iopub.execute_input": "2026-12-28T13:40:54.060117Z",
     "iopub.status.idle": "2026-12-28T13:40:54.076113Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.060087Z",
     "shell.execute_reply": "2026-12-28T13:40:54.075191Z"
    }
   },
   "outputs": [
    {
     "execution_count": 33,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Education Level\nTechnical      211\nMaster         209\nHigh School    205\nBachelor       189\nPhD            186\nName: count, dtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 33
  },
  {
   "cell_type": "code",
   "source": "df[\"Device Usage\"].value_counts()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.077407Z",
     "iopub.execute_input": "2026-12-28T13:40:54.078193Z",
     "iopub.status.idle": "2026-12-28T13:40:54.091901Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.078157Z",
     "shell.execute_reply": "2026-12-28T13:40:54.090833Z"
    }
   },
   "outputs": [
    {
     "execution_count": 34,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Device Usage\nDesktop Only        262\nMobile Only         253\nMobile + Desktop    250\nTablet              235\nName: count, dtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 34
  },
  {
   "cell_type": "code",
   "source": "df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1}).astype('int64')\ndf['Location'] = df['Location'].map({'Rural': 0, 'Suburban': 1, 'Urban': 2}).astype('int64')\ndf['Education Level'] = df['Education Level'].map({'High School': 0, 'Technical': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}).astype('int64')\ndf = pd.get_dummies(df, columns=['Language', 'Device Usage'], dtype='int64')\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.093121Z",
     "iopub.execute_input": "2026-12-28T13:40:54.093768Z",
     "iopub.status.idle": "2026-12-28T13:40:54.125150Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.093731Z",
     "shell.execute_reply": "2026-12-28T13:40:54.124317Z"
    }
   },
   "outputs": [],
   "execution_count": 35
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.126334Z",
     "iopub.execute_input": "2026-12-28T13:40:54.126640Z",
     "iopub.status.idle": "2026-12-28T13:40:54.150832Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.126611Z",
     "shell.execute_reply": "2026-12-28T13:40:54.149945Z"
    }
   },
   "outputs": [
    {
     "execution_count": 36,
     "output_type": "execute_result",
     "data": {
      "text/plain": "   User ID  Gender  Location  Education Level  Likes and Reactions  \\\n0        1       0         1                1                 5640   \n1        2       1         2                4                 9501   \n2        3       0         1                1                 4775   \n3        4       0         0                4                 9182   \n4        5       0         2                1                 6848   \n\n   Followed Accounts  Time Spent Online (hrs/weekday)  \\\n0                190                              4.5   \n1                375                              0.5   \n2                187                              4.5   \n3                152                              3.1   \n4                371                              2.0   \n\n   Time Spent Online (hrs/weekend)  Click-Through Rates (CTR)  \\\n0                              1.7                      0.193   \n1                              7.7                      0.114   \n2                              5.6                      0.153   \n3                              4.2                      0.093   \n4                              3.8                      0.175   \n\n   Conversion Rates  ...  age_99 age_100 Language_English  Language_Hindi  \\\n0             0.067  ...       0       0                0               1   \n1             0.044  ...       1       1                0               1   \n2             0.095  ...       0       0                0               0   \n3             0.061  ...       0       0                0               0   \n4             0.022  ...       0       0                1               0   \n\n   Language_Mandarin  Language_Spanish  Device Usage_Desktop Only  \\\n0                  0                 0                          0   \n1                  0                 0                          0   \n2                  0                 1                          0   \n3                  0                 1                          1   \n4                  0                 0                          0   \n\n   Device Usage_Mobile + Desktop  Device Usage_Mobile Only  \\\n0                              0                         1   \n1                              0                         0   \n2                              0                         1   \n3                              0                         0   \n4                              0                         1   \n\n   Device Usage_Tablet  \n0                    0  \n1                    1  \n2                    0  \n3                    0  \n4                    0  \n\n[5 rows x 122 columns]",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>User ID</th>\n      <th>Gender</th>\n      <th>Location</th>\n      <th>Education Level</th>\n      <th>Likes and Reactions</th>\n      <th>Followed Accounts</th>\n      <th>Time Spent Online (hrs/weekday)</th>\n      <th>Time Spent Online (hrs/weekend)</th>\n      <th>Click-Through Rates (CTR)</th>\n      <th>Conversion Rates</th>\n      <th>...</th>\n      <th>age_99</th>\n      <th>age_100</th>\n      <th>Language_English</th>\n      <th>Language_Hindi</th>\n      <th>Language_Mandarin</th>\n      <th>Language_Spanish</th>\n      <th>Device Usage_Desktop Only</th>\n      <th>Device Usage_Mobile + Desktop</th>\n      <th>Device Usage_Mobile Only</th>\n      <th>Device Usage_Tablet</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>1</td>\n      <td>0</td>\n      <td>1</td>\n      <td>1</td>\n      <td>5640</td>\n      <td>190</td>\n      <td>4.5</td>\n      <td>1.7</td>\n      <td>0.193</td>\n      <td>0.067</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>2</td>\n      <td>1</td>\n      <td>2</td>\n      <td>4</td>\n      <td>9501</td>\n      <td>375</td>\n      <td>0.5</td>\n      <td>7.7</td>\n      <td>0.114</td>\n      <td>0.044</td>\n      <td>...</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>3</td>\n      <td>0</td>\n      <td>1</td>\n      <td>1</td>\n      <td>4775</td>\n      <td>187</td>\n      <td>4.5</td>\n      <td>5.6</td>\n      <td>0.153</td>\n      <td>0.095</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>4</td>\n      <td>0</td>\n      <td>0</td>\n      <td>4</td>\n      <td>9182</td>\n      <td>152</td>\n      <td>3.1</td>\n      <td>4.2</td>\n      <td>0.093</td>\n      <td>0.061</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>5</td>\n      <td>0</td>\n      <td>2</td>\n      <td>1</td>\n      <td>6848</td>\n      <td>371</td>\n      <td>2.0</td>\n      <td>3.8</td>\n      <td>0.175</td>\n      <td>0.022</td>\n      <td>...</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n  </tbody>\n</table>\n<p>5 rows × 122 columns</p>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 36
  },
  {
   "cell_type": "code",
   "source": "from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.151993Z",
     "iopub.execute_input": "2026-12-28T13:40:54.152421Z",
     "iopub.status.idle": "2026-12-28T13:40:54.164775Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.152377Z",
     "shell.execute_reply": "2026-12-28T13:40:54.163919Z"
    }
   },
   "outputs": [],
   "execution_count": 37
  },
  {
   "cell_type": "code",
   "source": "x = df.drop(['User ID'], axis=1)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.166066Z",
     "iopub.execute_input": "2026-12-28T13:40:54.166420Z",
     "iopub.status.idle": "2026-12-28T13:40:54.180144Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.166388Z",
     "shell.execute_reply": "2026-12-28T13:40:54.179223Z"
    }
   },
   "outputs": [],
   "execution_count": 38
  },
  {
   "cell_type": "code",
   "source": "model=KMeans(3)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:43:58.846090Z",
     "iopub.execute_input": "2026-12-28T13:43:58.846590Z",
     "iopub.status.idle": "2026-12-28T13:43:58.850440Z",
     "shell.execute_reply.started": "2026-12-28T13:43:58.846560Z",
     "shell.execute_reply": "2026-12-28T13:43:58.849605Z"
    }
   },
   "outputs": [],
   "execution_count": 52
  },
  {
   "cell_type": "code",
   "source": "df['Income Level'] = df['Income Level'].map({'0-20k': 0, '20k-40k': 1, '40k-60k': 2, '60k-80k': 3, '80k-100k': 4, '100k+': 5}).astype('int64')\nx = df.select_dtypes(exclude='object').drop('User ID', axis=1)\nmodel=model.fit(x)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:40:54.195837Z",
     "iopub.execute_input": "2026-12-28T13:40:54.196169Z",
     "iopub.status.idle": "2026-12-28T13:40:54.223462Z",
     "shell.execute_reply.started": "2026-12-28T13:40:54.196140Z",
     "shell.execute_reply": "2026-12-28T13:40:54.222455Z"
    }
   },
   "outputs": [],
   "execution_count": 40
  },
  {
   "cell_type": "code",
   "source": "tahmin=model.predict(x)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:41:28.358845Z",
     "iopub.execute_input": "2026-12-28T13:41:28.359824Z",
     "iopub.status.idle": "2026-12-28T13:41:28.368016Z",
     "shell.execute_reply.started": "2026-12-28T13:41:28.359781Z",
     "shell.execute_reply": "2026-12-28T13:41:28.367364Z"
    }
   },
   "outputs": [],
   "execution_count": 41
  },
  {
   "cell_type": "code",
   "source": "x['cluster']=tahmin",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:41:58.489939Z",
     "iopub.execute_input": "2026-12-28T13:41:58.490808Z",
     "iopub.status.idle": "2026-12-28T13:41:58.495258Z",
     "shell.execute_reply.started": "2026-12-28T13:41:58.490774Z",
     "shell.execute_reply": "2026-12-28T13:41:58.494363Z"
    }
   },
   "outputs": [],
   "execution_count": 42
  },
  {
   "cell_type": "code",
   "source": "import seaborn as sns",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:42:42.228244Z",
     "iopub.execute_input": "2026-12-28T13:42:42.229202Z",
     "iopub.status.idle": "2026-12-28T13:42:42.585565Z",
     "shell.execute_reply.started": "2026-12-28T13:42:42.229169Z",
     "shell.execute_reply": "2026-12-28T13:42:42.584661Z"
    }
   },
   "outputs": [],
   "execution_count": 45
  },
  {
   "cell_type": "code",
   "source": "sns.countplot(x=x['cluster'])",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:42:42.918576Z",
     "iopub.execute_input": "2026-12-28T13:42:42.918980Z",
     "iopub.status.idle": "2026-12-28T13:42:43.142582Z",
     "shell.execute_reply.started": "2026-12-28T13:42:42.918951Z",
     "shell.execute_reply": "2026-12-28T13:42:43.141819Z"
    }
   },
   "outputs": [
    {
     "execution_count": 46,
     "output_type": "execute_result",
     "data": {
      "text/plain": "<Axes: xlabel='cluster', ylabel='count'>"
     },
     "metadata": {}
    },
    {
     "output_type": "display_data",
     "data": {
      "text/plain": "<Figure size 640x480 with 1 Axes>",
      "image/png": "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FBMTo4KCgkse91//+pcGDhwof39/lZeXt8Q/BQA3aufpAQDgooyMDL3yyitasWKFRo4cqRMnTuiLL75o1n0lJSXp5ptv1urVq+Xr66u9e/eqffv2uu2227Ry5UotWrRIJSUlkqTOnTtLklJTU3Xo0CGtW7dOkZGRWr9+vSZMmKD9+/erb9++kqSzZ8/qmWee0V/+8hd16dJFYWFh7nnyAFoMsQPAK5w5c0bPP/+8XnzxRSUnJ0uSevfurZEjR+rLL7/82fdXXl6u+fPnq3///pLkjBVJCg4OlsVikdVqdVmfnZ2t8vJyRUZGSpIeffRR5eXlKTs7W08//bQkqb6+Xi+99JKGDh3a3KcKoJUROwC8wuHDh2W32zVu3Di33F9aWpp+85vf6K9//avi4uJ01113qXfv3pddv3//fjU0NKhfv34u++12u7p06eK87efnpyFDhrhlRgCtg9gB4BUCAgJ+8lofHx85HA6XffX19S63lyxZovvuu0/vvvuu3n//fS1evFjr1q3TnXfe2eR91tbWytfXV8XFxfL19XU5dvFtrotzfv/aIADejwuUAXiFvn37KiAgQPn5+Vdc261bN505c0Z1dXXOfU19B0+/fv00d+5cbdmyRVOnTlV2drak787ONDQ0uKy9+eab1dDQoMrKSvXp08dl+/7bXQCuPcQOAK/QoUMHpaena8GCBXrjjTdUWlqqHTt26NVXX71kbUxMjDp27KjHHntMpaWlys3NVU5OjvP4t99+q9TUVBUUFOi///2vPvnkE+3evVsDBgyQJF1//fWqra1Vfn6+vvnmG509e1b9+vVTUlKSpk+frnfeeUdlZWXatWuXMjMz9e6777bWPwOAFkDsAPAaCxcu1Lx587Ro0SINGDBA99xzjyorKy9ZFxoaqr/97W967733NHjwYP397393fnxcknx9fXXq1ClNnz5d/fr10913362EhAQtXbpUknTbbbfpoYce0j333KNu3bpp+fLlkqTs7GxNnz5d8+bN04033qgpU6Zo9+7d6tGjR6s8fwAtw+L44RvfAAAABuHMDgAAMBqxAwAAjEbsAAAAoxE7AADAaMQOAAAwGrEDAACMRuwAAACjETsAAMBoxA4AADAasQMAAIxG7AAAAKP9Hx3rbX0bDFXYAAAAAElFTkSuQmCC\n"
     },
     "metadata": {}
    }
   ],
   "execution_count": 46
  },
  {
   "cell_type": "code",
   "source": "silhouette_score(x, tahmin)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:42:45.847639Z",
     "iopub.execute_input": "2026-12-28T13:42:45.848462Z",
     "iopub.status.idle": "2026-12-28T13:42:45.882865Z",
     "shell.execute_reply.started": "2026-12-28T13:42:45.848433Z",
     "shell.execute_reply": "2026-12-28T13:42:45.882064Z"
    }
   },
   "outputs": [
    {
     "execution_count": 47,
     "output_type": "execute_result",
     "data": {
      "text/plain": "np.float64(0.5600559387000339)"
     },
     "metadata": {}
    }
   ],
   "execution_count": 47
  },
  {
   "cell_type": "code",
   "source": "#wcss= within cluster sum of squares\nwcss=[]\nss=[]\nfor i in range(2,10):\n    model=KMeans(i)\n    model=model.fit(x)\n    tahmin=model.predict(x)\n    ss1=silhouette_score(x,tahmin)\n    ss.append(ss1)\n    print(ss1)\n    wcss.append(model.inertia_)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:43:09.511175Z",
     "iopub.execute_input": "2026-12-28T13:43:09.512134Z",
     "iopub.status.idle": "2026-12-28T13:43:10.156027Z",
     "shell.execute_reply.started": "2026-12-28T13:43:09.512104Z",
     "shell.execute_reply": "2026-12-28T13:43:10.155358Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "0.6216188711115264\n0.5708410910414639\n0.5596613044262241\n0.551347351050308\n0.5339857508951832\n0.4943611786046375\n0.5108907482320217\n0.49586692217846745\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 48
  },
  {
   "cell_type": "code",
   "source": "import matplotlib.pyplot as plt",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:43:43.338965Z",
     "iopub.execute_input": "2026-12-28T13:43:43.339431Z",
     "iopub.status.idle": "2026-12-28T13:43:43.344025Z",
     "shell.execute_reply.started": "2026-12-28T13:43:43.339393Z",
     "shell.execute_reply": "2026-12-28T13:43:43.343047Z"
    }
   },
   "outputs": [],
   "execution_count": 50
  },
  {
   "cell_type": "code",
   "source": "plt.plot(range(2,10),wcss) # dirsek nerede kirilirsa optimim grup o kadardir/",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:43:44.208938Z",
     "iopub.execute_input": "2026-12-28T13:43:44.209775Z",
     "iopub.status.idle": "2026-12-28T13:43:44.350235Z",
     "shell.execute_reply.started": "2026-12-28T13:43:44.209745Z",
     "shell.execute_reply": "2026-12-28T13:43:44.349409Z"
    }
   },
   "outputs": [
    {
     "execution_count": 51,
     "output_type": "execute_result",
     "data": {
      "text/plain": "[<matplotlib.lines.Line2D at 0x7c5263ebca50>]"
     },
     "metadata": {}
    },
    {
     "output_type": "display_data",
     "data": {
      "text/plain": "<Figure size 640x480 with 1 Axes>",
      "image/png": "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\n"
     },
     "metadata": {}
    }
   ],
   "execution_count": 51
  },
  {
   "cell_type": "code",
   "source": "from sklearn.preprocessing import StandardScaler\n\nscaler = StandardScaler()\nx_scaled = scaler.fit_transform(x.drop('cluster', axis=1, errors='ignore'))\n\nmodel = KMeans(n_clusters=3, random_state=42)\ndf['cluster'] = model.fit_predict(x_scaled)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:45:51.454205Z",
     "iopub.execute_input": "2026-12-28T13:45:51.455359Z",
     "iopub.status.idle": "2026-12-28T13:45:51.476052Z",
     "shell.execute_reply.started": "2026-12-28T13:45:51.455307Z",
     "shell.execute_reply": "2026-12-28T13:45:51.475015Z"
    }
   },
   "outputs": [],
   "execution_count": 53
  },
  {
   "cell_type": "code",
   "source": "df.groupby('cluster').mean(numeric_only=True)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:46:02.739922Z",
     "iopub.execute_input": "2026-12-28T13:46:02.740621Z",
     "iopub.status.idle": "2026-12-28T13:46:02.773706Z",
     "shell.execute_reply.started": "2026-12-28T13:46:02.740590Z",
     "shell.execute_reply": "2026-12-28T13:46:02.772861Z"
    }
   },
   "outputs": [
    {
     "execution_count": 54,
     "output_type": "execute_result",
     "data": {
      "text/plain": "            User ID    Gender  Location  Education Level  Likes and Reactions  \\\ncluster                                                                         \n0        502.233190  0.496423  1.037196         1.968526          5012.994278   \n1        439.282609  0.586957  0.956522         2.152174          4705.891304   \n2        506.792157  0.470588  1.031373         1.901961          5006.000000   \n\n         Followed Accounts  Time Spent Online (hrs/weekday)  \\\ncluster                                                       \n0               249.563662                         2.823605   \n1               219.347826                         2.502174   \n2               262.364706                         2.622353   \n\n         Time Spent Online (hrs/weekend)  Click-Through Rates (CTR)  \\\ncluster                                                               \n0                               4.563090                   0.125516   \n1                               4.510870                   0.128087   \n2                               4.723529                   0.124333   \n\n         Conversion Rates  ...  age_99  age_100  Language_English  \\\ncluster                    ...                                      \n0                0.048755  ...     0.0      0.0          0.263233   \n1                0.054217  ...     1.0      1.0          0.391304   \n2                0.051886  ...     0.0      0.0          0.219608   \n\n         Language_Hindi  Language_Mandarin  Language_Spanish  \\\ncluster                                                        \n0              0.240343           0.248927          0.247496   \n1              0.195652           0.195652          0.217391   \n2              0.250980           0.262745          0.266667   \n\n         Device Usage_Desktop Only  Device Usage_Mobile + Desktop  \\\ncluster                                                             \n0                         0.261803                       0.246066   \n1                         0.260870                       0.304348   \n2                         0.262745                       0.250980   \n\n         Device Usage_Mobile Only  Device Usage_Tablet  \ncluster                                                 \n0                        0.263233             0.228898  \n1                        0.195652             0.239130  \n2                        0.235294             0.250980  \n\n[3 rows x 121 columns]",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>User ID</th>\n      <th>Gender</th>\n      <th>Location</th>\n      <th>Education Level</th>\n      <th>Likes and Reactions</th>\n      <th>Followed Accounts</th>\n      <th>Time Spent Online (hrs/weekday)</th>\n      <th>Time Spent Online (hrs/weekend)</th>\n      <th>Click-Through Rates (CTR)</th>\n      <th>Conversion Rates</th>\n      <th>...</th>\n      <th>age_99</th>\n      <th>age_100</th>\n      <th>Language_English</th>\n      <th>Language_Hindi</th>\n      <th>Language_Mandarin</th>\n      <th>Language_Spanish</th>\n      <th>Device Usage_Desktop Only</th>\n      <th>Device Usage_Mobile + Desktop</th>\n      <th>Device Usage_Mobile Only</th>\n      <th>Device Usage_Tablet</th>\n    </tr>\n    <tr>\n      <th>cluster</th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>502.233190</td>\n      <td>0.496423</td>\n      <td>1.037196</td>\n      <td>1.968526</td>\n      <td>5012.994278</td>\n      <td>249.563662</td>\n      <td>2.823605</td>\n      <td>4.563090</td>\n      <td>0.125516</td>\n      <td>0.048755</td>\n      <td>...</td>\n      <td>0.0</td>\n      <td>0.0</td>\n      <td>0.263233</td>\n      <td>0.240343</td>\n      <td>0.248927</td>\n      <td>0.247496</td>\n      <td>0.261803</td>\n      <td>0.246066</td>\n      <td>0.263233</td>\n      <td>0.228898</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>439.282609</td>\n      <td>0.586957</td>\n      <td>0.956522</td>\n      <td>2.152174</td>\n      <td>4705.891304</td>\n      <td>219.347826</td>\n      <td>2.502174</td>\n      <td>4.510870</td>\n      <td>0.128087</td>\n      <td>0.054217</td>\n      <td>...</td>\n      <td>1.0</td>\n      <td>1.0</td>\n      <td>0.391304</td>\n      <td>0.195652</td>\n      <td>0.195652</td>\n      <td>0.217391</td>\n      <td>0.260870</td>\n      <td>0.304348</td>\n      <td>0.195652</td>\n      <td>0.239130</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>506.792157</td>\n      <td>0.470588</td>\n      <td>1.031373</td>\n      <td>1.901961</td>\n      <td>5006.000000</td>\n      <td>262.364706</td>\n      <td>2.622353</td>\n      <td>4.723529</td>\n      <td>0.124333</td>\n      <td>0.051886</td>\n      <td>...</td>\n      <td>0.0</td>\n      <td>0.0</td>\n      <td>0.219608</td>\n      <td>0.250980</td>\n      <td>0.262745</td>\n      <td>0.266667</td>\n      <td>0.262745</td>\n      <td>0.250980</td>\n      <td>0.235294</td>\n      <td>0.250980</td>\n    </tr>\n  </tbody>\n</table>\n<p>3 rows × 121 columns</p>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 54
  },
  {
   "cell_type": "code",
   "source": "\ndf[['cluster']]\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T13:47:16.232365Z",
     "iopub.execute_input": "2026-12-28T13:47:16.233053Z",
     "iopub.status.idle": "2026-12-28T13:47:16.243626Z",
     "shell.execute_reply.started": "2026-12-28T13:47:16.233024Z",
     "shell.execute_reply": "2026-12-28T13:47:16.242775Z"
    }
   },
   "outputs": [
    {
     "execution_count": 55,
     "output_type": "execute_result",
     "data": {
      "text/plain": "     cluster\n0          2\n1          1\n2          0\n3          0\n4          2\n..       ...\n995        0\n996        0\n997        0\n998        1\n999        0\n\n[1000 rows x 1 columns]",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>cluster</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>2</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>2</td>\n    </tr>\n    <tr>\n      <th>...</th>\n      <td>...</td>\n    </tr>\n    <tr>\n      <th>995</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>996</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>997</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>998</th>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>999</th>\n      <td>0</td>\n    </tr>\n  </tbody>\n</table>\n<p>1000 rows × 1 columns</p>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 55
  },
  {
   "cell_type": "code",
   "source": "",
   "metadata": {
    "trusted": true
   },
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "source": [
    "## Sonuç\n",
    "\n",
    "Üç küme için silhouette skoru 0,5601 hesaplandı. Küme sayısı taramasında en yüksek değer `k=2` için 0,6216, `k=3` için yaklaşık 0,56 oldu. Ölçeklendirilmiş veride üç kümenin ortalamaları beğeni sayısında yaklaşık 4.706-5.013, takip edilen hesapta 219-262, hafta içi oturumda 2,50-2,82, hafta sonu oturumda 4,51-4,72 ve tıklama oranında 0,124-0,128 aralığında kaldı. Kümeler arasındaki farklar ince olduğu için segmentler reklam stratejisi açısından yeterince belirgin değil. Yaşın 101 ikili değişkene ayrılması boyutu ve seyrekliği artırarak anlamlı ayrışmayı zorlaştırıyor. Daha kompakt yaş grupları ve daha seçici özellik setiyle yeniden denenmelidir."
   ],
   "metadata": {}
  }
 ]
}
