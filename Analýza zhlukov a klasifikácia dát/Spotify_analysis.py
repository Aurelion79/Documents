# -*- coding: utf-8 -*-
"""
Created on Sun Apr  5 10:15:58 2026

@author: Marek
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
import time
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

songs = pd.read_json('C://Users//Marek//OneDrive//Desktop//VŠ_UK//Magisterský//AZKD//users//user_2//Streaming_History_Audio_2018-2020_0.json')

# print(songs.head())
# print(songs.shape)
# print(songs.columns)

# print(songs['master_metadata_album_artist_name'])
# print(songs['master_metadata_track_name'])
# print(songs['platform'])
# print(songs['ms_played'])
# print(songs['conn_country'])

#data = [songs['master_metadata_album_artist_name'], songs['master_metadata_track_name'], songs['spotify_track_uri']]

data = songs[['master_metadata_album_artist_name', 'master_metadata_track_name', 'spotify_track_uri']].copy()

#data = pd.concat(data, axis=1)

#print(data.head())

#delete duplicates

data = data.drop_duplicates(
    subset=['master_metadata_album_artist_name', 'master_metadata_track_name'],
    keep='first'
).reset_index(drop=True)
#print(data)

data['track_id'] = data['spotify_track_uri'].str.split(':').str[-1]

# Your credentials from the Spotify Developer Dashboard
client_id = 'bf4f3402a90d451b8e42aaf38b7a4678'
client_secret = '4a669b93bedd455b943351064bc0c5c8'
# Authenticate
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
    client_id=client_id,
    client_secret=client_secret
))
# Your list of track IDs
track_ids = data['track_id'].tolist()  # example IDs
all_features = []
for i in range(0, len(track_ids), 100):
    batch = track_ids[i:i+100]
    all_features.extend(sp.audio_features(batch))
df_features = pd.DataFrame(all_features)
# Fetch audio features (batch of up to 100 at a time)
#features = sp.audio_features(track_ids)