import numpy as np
# Features: [avg_pts_per_game, avg_pts_allowed_per_game, win_percentage, fg_percentage, rebounds_per_game]
def getData():
    championship_teams = [
        # 2023-24 Boston Celtics
        [120.6, 109.2, 0.756, 0.477, 44.8],
        # 2022-23 Denver Nuggets  
        [114.7, 111.4, 0.646, 0.474, 44.9],
        # 2021-22 Golden State Warriors
        [112.0, 106.5, 0.695, 0.468, 45.6],
        # 2020-21 Milwaukee Bucks
        [120.1, 110.5, 0.583, 0.477, 47.0],
        # 2019-20 Los Angeles Lakers
        [113.4, 107.6, 0.732, 0.464, 45.8],
        # 2018-19 Toronto Raptors
        [111.7, 108.4, 0.707, 0.463, 44.4],
        # 2017-18 Golden State Warriors
        [113.5, 107.5, 0.707, 0.494, 43.5],
        # 2016-17 Golden State Warriors
        [115.9, 104.3, 0.817, 0.495, 45.1],
        # 2015-16 Cleveland Cavaliers
        [104.5, 102.9, 0.695, 0.459, 42.3],
        # 2014-15 Golden State Warriors
        [110.0, 101.4, 0.817, 0.470, 44.1],
        # 2013-14 San Antonio Spurs
        [105.4, 98.2, 0.756, 0.476, 42.9],
        # 2012-13 Miami Heat
        [102.9, 97.1, 0.805, 0.488, 41.8],
        # 2011-12 Miami Heat (lockout season)
        [98.9, 91.4, 0.719, 0.473, 40.5],
        # 2010-11 Dallas Mavericks
        [100.2, 96.0, 0.695, 0.467, 40.7],
        # 2009-10 Los Angeles Lakers
        [109.1, 98.5, 0.695, 0.481, 42.0],
        # 2008-09 Los Angeles Lakers
        [108.3, 98.9, 0.793, 0.482, 42.8],
        # 2007-08 Boston Celtics
        [100.4, 90.3, 0.805, 0.469, 41.3],
        # 2006-07 San Antonio Spurs
        [99.8, 91.4, 0.707, 0.471, 40.6],
        # 2005-06 Miami Heat
        [97.0, 92.1, 0.634, 0.463, 40.1],
        # 2004-05 San Antonio Spurs
        [93.4, 88.4, 0.720, 0.467, 40.8]
    ]

    # Non-championship teams (30 examples) - y = 0
    non_championship_teams = [
        # Strong teams that didn't win
        [118.2, 113.1, 0.646, 0.471, 43.2],  # 2023 Nuggets before championship
        [115.1, 111.7, 0.634, 0.469, 44.5],  # 2022 Suns
        [114.8, 107.3, 0.659, 0.473, 45.1],  # 2021 Jazz
        [117.3, 113.4, 0.634, 0.465, 43.8],  # 2020 Rockets
        [112.4, 109.8, 0.610, 0.461, 44.2],  # 2019 Warriors
        [110.9, 105.6, 0.671, 0.467, 43.9],  # 2018 Rockets
        [109.3, 104.1, 0.634, 0.459, 42.8],  # 2017 Cavs
        [108.8, 105.2, 0.610, 0.455, 43.1],  # 2016 Thunder
        [105.6, 99.8, 0.671, 0.466, 44.0],   # 2015 Hawks
        [104.1, 100.2, 0.659, 0.463, 42.5],  # 2014 Pacers
        [101.7, 98.4, 0.610, 0.458, 41.9],   # 2013 Pacers
        [99.5, 95.8, 0.634, 0.461, 40.7],    # 2012 Thunder
        [102.3, 97.1, 0.695, 0.469, 41.8],   # 2011 Bulls
        [107.8, 102.4, 0.695, 0.471, 42.3],  # 2010 Cavs
        [106.2, 99.9, 0.793, 0.473, 41.9],   # 2009 Cavs
        [98.9, 94.1, 0.634, 0.464, 40.2],    # 2008 Pistons
        [97.8, 93.4, 0.610, 0.457, 39.8],    # 2007 Pistons
        [95.6, 91.2, 0.598, 0.459, 39.4],    # 2006 Pistons
        [94.1, 90.8, 0.646, 0.461, 40.1],    # 2005 Pistons
        # Average/mediocre teams
        [109.3, 115.8, 0.439, 0.448, 42.1],  # Poor defensive team
        [95.2, 102.4, 0.378, 0.441, 41.3],   # Low scoring team
        [103.7, 110.6, 0.427, 0.453, 43.2],  # Mediocre team
        [106.1, 112.3, 0.463, 0.457, 42.8],  # Below average
        [101.4, 107.9, 0.390, 0.445, 41.9],  # Struggling team
        [108.2, 114.1, 0.451, 0.449, 43.6],  # Inconsistent team
        [104.8, 109.7, 0.415, 0.452, 42.4],  # Rebuilding team
        [99.7, 106.2, 0.402, 0.446, 41.7],   # Young team
        [107.3, 113.5, 0.476, 0.454, 43.1],  # Middle of pack
        [102.6, 108.9, 0.427, 0.448, 42.0],  # Disappointing season
        [105.9, 111.8, 0.463, 0.451, 42.7]   # Average team
    ]

    # Convert to numpy arrays
    X = np.array(championship_teams + non_championship_teams)
    y = np.array([1] * 20 + [0] * 30)  # 20 champions (1), 30 non-champions (0)
    return (X,y)


