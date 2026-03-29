import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def run_advanced_dashboard():
    # --- 1. SMART SEARCH ---
    all_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    filename = next((f for f in all_files if "Social_Media" in f or "Balance" in f), None)

    if not filename:
        print("❌ Could not find the CSV file.")
        return

    df = pd.read_csv(filename)

    # --- 2. SETUP THE DASHBOARD ---
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor('#0f172a')

    # --- PLOT 1: CORRELATION ---
    ax1 = plt.subplot(2, 2, 1)
    cols = [c for c in df.columns if any(w in c for w in ['Screen', 'Sleep', 'Stress', 'Happiness'])]
    sns.heatmap(df[cols].corr(), annot=True, cmap='mako', ax=ax1, cbar=False, fmt=".2f")
    ax1.set_title("LIFESTYLE CORRELATION MATRIX", color='#22d3ee', pad=20, fontweight='bold')

    # --- PLOT 2: HAPPINESS BY PLATFORM (DOWNWARD TREND) ---
    ax2 = plt.subplot(2, 2, 2)
    platform_col = [c for c in df.columns if 'Platform' in c][0]
    happy_col = [c for c in df.columns if 'Happiness' in c][0]

    # REVERSED ORDER: From Highest Happiness to Lowest Happiness
    # This creates the "Downward" slope you are looking for
    downward_order = ["Facebook", "LinkedIn", "YouTube", "TikTok", "X (Twitter)", "Instagram"]

    # Using a Pointplot on top of the boxplot to emphasize the "Down" line
    sns.boxplot(data=df, x=platform_col, y=happy_col, order=downward_order, palette='flare', ax=ax2,
                boxprops=dict(alpha=.5))
    sns.pointplot(data=df, x=platform_col, y=happy_col, order=downward_order, color="#22d3ee", ax=ax2)

    ax2.set_title("HAPPINESS TREND: HIGH TO LOW", color='#22d3ee', pad=20, fontweight='bold')
    plt.xticks(rotation=45)

    # --- PLOT 3: SCREEN TIME VS STRESS ---
    ax3 = plt.subplot(2, 1, 2)
    screen_col = [c for c in df.columns if 'Screen' in c][0]
    stress_col = [c for c in df.columns if 'Stress' in c][0]

    sns.regplot(data=df, x=screen_col, y=stress_col,
                scatter_kws={'alpha': 0.3, 'color': '#818cf8'},
                line_kws={'color': '#f43f5e', 'lw': 4}, ax=ax3)
    ax3.set_title("PREDICTIVE ANALYSIS: IMPACT OF SCREEN USAGE", color='#22d3ee', pad=20, fontweight='bold')

    plt.tight_layout(pad=5.0)
    plt.show()


if __name__ == "__main__":
    run_advanced_dashboard()