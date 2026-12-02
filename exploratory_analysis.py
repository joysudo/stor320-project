import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

mpl.rcdefaults()
PALETTE = ['#68fa6d', '#10a9a3', '#006eb0', '#012f80']
C_GREEN, C_TEAL, C_BLUE, C_NAVY = PALETTE
CUSTOM_CMAP = LinearSegmentedColormap.from_list('custom_ocean', PALETTE[::-1], N=256)

OUTPUT_DIR = 'eda_visuals'
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv('dataset.csv')
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

# This just copies the data cleaning from before
df_unique = df.drop_duplicates(subset=['track_id']).copy()
df_unique['duration_min'] = df_unique['duration_ms'] / 60000.0
df['duration_min'] = df['duration_ms'] / 60000.0

# Continuous audio features
CONTINUOUS_FEATURES = [
    'popularity', 'duration_min', 'danceability', 'energy',
    'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo'
]

# 1
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

counts = [len(df), df['track_id'].nunique(), df['track_name'].nunique(), df['artists'].nunique()]
labels = ['Total Rows', 'Unique Track IDs', 'Unique Track Names', 'Unique Artists']
bars = ax.bar(labels, counts, color=PALETTE)
ax.set_title('Dataset Cardinality & Track Duplication Across Genres')
ax.set_ylabel('Count')
ax.tick_params(axis='x', rotation=15)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1500, f'{int(h):,}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/01_dataset_overview_quality.png', dpi=150)
plt.close()

# 2
fig, axes = plt.subplots(4, 3, figsize=(15, 16))
axes = axes.flatten()

for idx, col in enumerate(CONTINUOUS_FEATURES):
    ax = axes[idx]
    series = df_unique[col].dropna()
    # Clip extreme duration outliers (> 12 min) purely for visual readability
    if col == 'duration_min':
        series = series[series <= 12]
        xlabel = 'duration_min (clipped at 12 min)'
    else:
        xlabel = col

    ax.hist(series, bins=40, color=C_TEAL, edgecolor=C_NAVY, alpha=0.85)
    mean_val = series.mean()
    med_val = series.median()
    ax.axvline(mean_val, color=C_NAVY, linestyle='--', linewidth=1.8, label=f'Mean: {mean_val:.2f}')
    ax.axvline(med_val, color=C_GREEN, linestyle='-', linewidth=1.8, label=f'Median: {med_val:.2f}')
    ax.set_title(f'Distribution of {col}')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Track Count')
    ax.legend(fontsize=8)
axes[-1].axis('off')
fig.suptitle('Continuous Feature Distributions (Unique Tracks)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/02_continuous_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# 3
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Explicit
exp_counts = df_unique['explicit'].value_counts()
axes[0, 0].bar(['Non-Explicit (False)', 'Explicit (True)'], exp_counts.values, color=[C_BLUE, C_GREEN])
axes[0, 0].set_title('Explicit Content Breakdown')
axes[0, 0].set_ylabel('Track Count')
for i, v in enumerate(exp_counts.values):
    axes[0, 0].text(i, v + 800, f'{v:,} ({v/len(df_unique)*100:.1f}%)', ha='center')

# Mode (0 = Minor, 1 = Major)
mode_counts = df_unique['mode'].value_counts().sort_index()
axes[0, 1].bar(['Minor (0)', 'Major (1)'], mode_counts.values, color=[C_NAVY, C_TEAL])
axes[0, 1].set_title('Musical Mode Distribution')
axes[0, 1].set_ylabel('Track Count')
for i, v in enumerate(mode_counts.values):
    axes[0, 1].text(i, v + 800, f'{v:,} ({v/len(df_unique)*100:.1f}%)', ha='center')

# Key
pitch_names = ['C', 'C#/Db', 'D', 'D#/Eb', 'E', 'F', 'F#/Gb', 'G', 'G#/Ab', 'A', 'A#/Bb', 'B']
key_counts = df_unique['key'].value_counts().sort_index()
key_colors = [PALETTE[i % len(PALETTE)] for i in range(len(key_counts))]
axes[1, 0].bar(pitch_names, key_counts.values, color=key_colors)
axes[1, 0].set_title('Musical Key Distribution (Pitch Class)')
axes[1, 0].set_ylabel('Track Count')

# Time Signature
ts_counts = df_unique['time_signature'].value_counts().sort_index()
ts_colors = [PALETTE[i % len(PALETTE)] for i in range(len(ts_counts))]
axes[1, 1].bar([str(k) for k in ts_counts.index], ts_counts.values, color=ts_colors)
axes[1, 1].set_title('Time Signature Distribution (Beats per Bar)')
axes[1, 1].set_xlabel('Time Signature')
axes[1, 1].set_ylabel('Track Count')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/03_categorical_distributions.png', dpi=150)
plt.close()

# 4
genre_stats = df.groupby('track_genre').agg(
    mean_pop=('popularity', 'mean'),
    mean_energy=('energy', 'mean'),
    mean_acoustic=('acousticness', 'mean'),
    mean_dance=('danceability', 'mean'),
    mean_instr=('instrumentalness', 'mean')
).sort_values('mean_pop', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

top_15 = genre_stats.head(15).iloc[::-1]
axes[0].barh(top_15.index, top_15['mean_pop'], color=C_TEAL)
axes[0].set_title('Top 15 Genres by Average Popularity (Out of 114 Genres)')
axes[0].set_xlabel('Mean Popularity (0-100)')
for i, v in enumerate(top_15['mean_pop']):
    axes[0].text(v + 0.5, i, f'{v:.1f}', va='center', fontsize=8)

bot_15 = genre_stats.tail(15).iloc[::-1]
axes[1].barh(bot_15.index, bot_15['mean_pop'], color=C_NAVY)
axes[1].set_title('Bottom 15 Genres by Average Popularity')
axes[1].set_xlabel('Mean Popularity (0-100)')
axes[1].set_xlim(0, max(top_15['mean_pop']) + 8)
for i, v in enumerate(bot_15['mean_pop']):
    axes[1].text(v + 0.5, i, f'{v:.1f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/04_genre_popularity_extremes.png', dpi=150)
plt.close()

# 5
selected_genres = [
    'classical', 'ambient', 'acoustic', 'jazz',
    'pop', 'hip-hop', 'edm', 'heavy-metal'
]
available_genres = [g for g in selected_genres if g in df['track_genre'].unique()]
profile_cols = ['danceability', 'energy', 'acousticness', 'instrumentalness', 'valence', 'speechiness']
genre_profiles = df[df['track_genre'].isin(available_genres)].groupby('track_genre')[profile_cols].mean()

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(available_genres))
width = 0.13
bar_colors = [C_NAVY, C_BLUE, C_TEAL, C_GREEN, '#45c4b0', '#02457a']

for i, col in enumerate(profile_cols):
    offset = (i - len(profile_cols) / 2 + 0.5) * width
    ax.bar(x + offset, genre_profiles[col], width, label=col, color=bar_colors[i % len(bar_colors)])

ax.set_xticks(x)
ax.set_xticklabels(available_genres, rotation=20)
ax.set_ylabel('Mean Feature Value (0-1 Scale)')
ax.set_title('Audio Feature Signatures Across Contrasting Genres')
ax.legend(ncol=3, loc='upper right')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/05_genre_audio_signatures.png', dpi=150)
plt.close()

# 6
df_unique['high_popularity'] = (df_unique['popularity'] >= 50).astype(int)
compare_cols = ['danceability', 'energy', 'speechiness', 'acousticness', 'instrumentalness', 'valence']

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Explicit vs Non-Explicit
exp_means = df_unique.groupby('explicit')[compare_cols].mean()
x = np.arange(len(compare_cols))
w = 0.35
axes[0].bar(x - w/2, exp_means.loc[False], w, label='Non-Explicit (False)', color=C_BLUE)
axes[0].bar(x + w/2, exp_means.loc[True], w, label='Explicit (True)', color=C_GREEN)
axes[0].set_xticks(x)
axes[0].set_xticklabels(compare_cols, rotation=25)
axes[0].set_ylabel('Mean Value')
axes[0].set_title('Mean Audio Profile: Explicit vs. Non-Explicit Tracks')
axes[0].legend()

# High Popularity (>=50) vs Standard (<50)
pop_means = df_unique.groupby('high_popularity')[compare_cols].mean()
axes[1].bar(x - w/2, pop_means.loc[0], w, label='Popularity < 50', color=C_NAVY)
axes[1].bar(x + w/2, pop_means.loc[1], w, label='Popularity >= 50', color=C_TEAL)
axes[1].set_xticks(x)
axes[1].set_xticklabels(compare_cols, rotation=25)
axes[1].set_ylabel('Mean Value')
axes[1].set_title('Mean Audio Profile: High Popularity (>=50) vs. Lower (<50)')
axes[1].legend()

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/06_binary_group_comparisons.png', dpi=150)
plt.close()

# 7
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Popularity breakdown
zero_pop = (df_unique['popularity'] == 0).sum()
nonzero_pop = (df_unique['popularity'] > 0).sum()
axes[0].bar(['Zero Popularity (0)', 'Non-Zero Popularity (1-100)'], [zero_pop, nonzero_pop], color=[C_NAVY, C_TEAL])
axes[0].set_title('Zero-Popularity Inflation Check')
axes[0].set_ylabel('Unique Track Count')
for i, v in enumerate([zero_pop, nonzero_pop]):
    axes[0].text(i, v + 800, f'{v:,} ({v/len(df_unique)*100:.1f}%)', ha='center')

# Binned popularity trends vs audio attributes
df_unique['pop_bin'] = pd.cut(df_unique['popularity'], bins=[-1, 0, 20, 40, 60, 80, 100],
                                labels=['0', '1-20', '21-40', '41-60', '61-80', '81-100'])
trend_cols = ['danceability', 'energy', 'acousticness', 'instrumentalness']
binned_means = df_unique.groupby('pop_bin', observed=False)[trend_cols].mean()

for col, color in zip(trend_cols, PALETTE):
    axes[1].plot(binned_means.index.astype(str), binned_means[col], marker='o', linewidth=2.2, color=color, label=col)

axes[1].set_title('Mean Audio Features Across Popularity Tiers')
axes[1].set_xlabel('Popularity Tier')
axes[1].set_ylabel('Mean Feature Value (0-1)')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/07_popularity_tiers_and_zero_inflation.png', dpi=150)
plt.close()

print("Successfully generated 10 EDA visualization figures in:", OUTPUT_DIR)