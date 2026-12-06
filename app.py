"""
Personalized Restaurant Recommendation for Kuala Lumpur
WIH3001 Data Science Project - Wong Lin Wei

Restaurant attribute scores (food, price, service, ambience) were derived from
71,351 Kuala Lumpur restaurant reviews using aspect-based sentiment analysis (see the
project notebooks). This app ranks restaurants using the user's own weights:
    S(r) = sum of w'_a * s(r, a)   over the attributes a that r has enough evidence for,
where the weights of the available attributes are rescaled to total 1.
"""
import html
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

ASPECTS = ['food', 'price', 'service', 'ambience']
LABELS = {'food': 'Food quality', 'price': 'Price', 'service': 'Service', 'ambience': 'Dining environment'}
PROFILES = {
    'Custom': None,
    'Food-focused': {'food': 55, 'price': 15, 'service': 15, 'ambience': 15},
    'Price-focused': {'food': 15, 'price': 55, 'service': 15, 'ambience': 15},
    'Service-focused': {'food': 15, 'price': 15, 'service': 55, 'ambience': 15},
    'Balanced': {'food': 25, 'price': 25, 'service': 25, 'ambience': 25},
}

st.set_page_config(page_title='KL Restaurant Recommendation', layout='wide')

# ---------------- design: fonts and small style tweaks ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@700;800&family=DM+Sans:wght@400;500;700&display=swap');
:root { --cream:#FDF7E7; --tan:#F5E6C6; --red:#C4472F; --green:#2F5B3A; --yellow:#F3C845; --ink:#2A2A2A; --muted:#6B5E4B; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
.stApp button, .stApp td, .stApp th, .stApp [data-baseweb="select"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Montserrat', sans-serif !important;
    font-weight: 800 !important;
    color: var(--green);
}
/* keep Streamlit's icons working */
[data-testid="stIconMaterial"], .material-symbols-rounded {
    font-family: 'Material Symbols Rounded' !important;
}
.app-title { font-size: 2.8rem !important; margin-bottom: 0 !important; padding-bottom: 0 !important; letter-spacing: -0.5px; }
.app-sub { font-family: 'Montserrat', sans-serif !important; font-weight: 700; font-size: 1.9rem !important; line-height: 1.3 !important; color: var(--red); margin: 0.2rem 0 1rem 0; }
.app-intro-1 { font-size: 1.15rem; font-weight: 700; margin: 0; }
.app-intro-2 { color: var(--muted); margin: 0 0 0.5rem 0; }
.stTabs [data-baseweb="tab"] p { font-size: 1.05rem; }
.list-title { font-family: 'Montserrat', sans-serif; font-weight: 800; font-size: 1.5rem; color: var(--ink); margin: 0.5rem 0 0.8rem 0; }
.pill { display: inline-block; background: var(--yellow); border: 2px solid var(--ink); border-radius: 20px;
        padding: 1px 12px; font-family: 'DM Sans', sans-serif; font-size: 0.85rem; font-weight: 700; margin-left: 10px; vertical-align: middle; }
/* red gingham band across the top, like a picnic cloth */
header[data-testid="stHeader"] {
    height: 72px;
    background:
        repeating-linear-gradient(90deg, rgba(196,71,47,0.45) 0 18px, transparent 18px 36px),
        repeating-linear-gradient(0deg, rgba(196,71,47,0.45) 0 18px, transparent 18px 36px),
        #FDF7E7 !important;
}
.block-container { padding-top: 6.5rem !important; }
/* small translucent bar around Fork, GitHub and the menu (only those 3) */
[data-testid="stToolbarActions"], [data-testid="stMainMenu"] {
    background: rgba(253, 247, 231, 0.92);
    backdrop-filter: blur(3px);
}
[data-testid="stToolbarActions"] {
    border-radius: 12px 0 0 12px;
    padding-left: 10px;
    box-shadow: -1px 1px 4px rgba(0, 0, 0, 0.10);
}
[data-testid="stMainMenu"] {
    border-radius: 0 12px 12px 0;
    padding-right: 6px;
    box-shadow: 1px 1px 4px rgba(0, 0, 0, 0.10);
}
.tbl-wrap { overflow-x: auto; border: 2px solid var(--ink); border-radius: 12px; background: #FFFFFF; margin-bottom: 1.2rem; }
table.nice { border-collapse: collapse; width: 100%; font-size: 0.95rem; }
table.nice th { background: var(--green); color: #FFFFFF; text-align: left; padding: 9px 12px; font-weight: 700; border: none; }
table.nice td { padding: 8px 12px; border: none; border-top: 1px solid #EFE3C8; }
table.nice tr:nth-child(even) td { background: #FFFBF1; }
table.nice td.n { text-align: right; }
.up { color: var(--green); font-weight: 700; }
.dn { color: var(--red); font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def html_table(df, num_cols=(), cls_cols=None):
    """Render a small DataFrame as a styled HTML table. Empty values are shown as blank."""
    cls_cols = cls_cols or {}
    head = ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            text = '' if pd.isna(v) else (f'{v:,.2f}' if isinstance(v, float) else (f'{v:,}' if isinstance(v, (int, np.integer)) and c == 'Reviews' else str(v)))
            klass = 'n' if c in num_cols else cls_cols.get(c, lambda x: '')(v)
            cells.append(f'<td class="{klass}">{html.escape(text)}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    return f'<div class="tbl-wrap"><table class="nice"><tr>{head}</tr>{"".join(rows)}</table></div>'



# ---------------- data and scoring ----------------
@st.cache_data
def load_data(path='restaurant_scores.csv'):
    df = pd.read_csv(path)
    keep = df[[f'{a}_score' for a in ASPECTS]].notna().any(axis=1)   # needs at least one attribute
    return df[keep].reset_index(drop=True)


def weighted_score(df, weights):
    """Equation 1: weights of attributes without enough evidence are shared among the others."""
    S = df[[f'{a}_score' for a in ASPECTS]].to_numpy(dtype=float)
    W = np.array([weights[a] for a in ASPECTS], dtype=float)
    avail = ~np.isnan(S)
    total_w = (W * avail).sum(axis=1)
    score = np.nansum(S * W, axis=1) / np.where(total_w > 0, total_w, np.nan)
    return pd.Series(score, index=df.index)


def rank_restaurants(df, weights):
    out = df.copy()
    # baseline: rank by adjusted average overall rating, within the same restaurant pool
    out['baseline_rank'] = out['adj_rating'].rank(ascending=False, method='min').astype(int)
    out['match_score'] = weighted_score(out, weights)
    out = out.dropna(subset=['match_score'])
    out['rank'] = out['match_score'].rank(ascending=False, method='min').astype(int)
    out['rank_change'] = out['baseline_rank'] - out['rank']   # positive = moved up vs baseline
    return out.sort_values(['rank', 'n_reviews'], ascending=[True, False])


def apply_profile():
    p = PROFILES[st.session_state['profile']]
    if p:
        for a in ASPECTS:
            st.session_state[f'w_{a}'] = p[a]


def mark_custom():
    st.session_state['profile'] = 'Custom'


# ---------------- page ----------------
try:
    data = load_data()
except FileNotFoundError:
    st.error('restaurant_scores.csv was not found. Upload it to the same folder as app.py.')
    st.stop()

for a in ASPECTS:
    st.session_state.setdefault(f'w_{a}', 25)
st.session_state.setdefault('profile', 'Balanced')

st.markdown('<h1 class="app-title">Restaurant Recommendation</h1>'
            '<p class="app-sub">Kuala Lumpur</p>'
            '<p class="app-intro-1">Tell us what matters most to you!</p>'
            '<p class="app-intro-2">Restaurants are ranked using what customers wrote about food, price, '
            'service and dining environment in their reviews.</p>', unsafe_allow_html=True)

# sidebar: preferences
with st.sidebar:
    st.header('Your preferences')
    st.selectbox('Quick profile', list(PROFILES), key='profile', on_change=apply_profile,
                 help='Pick a ready-made profile, or move the sliders to make your own.')
    st.write('How important is each attribute to you?')
    for a in ASPECTS:
        st.slider(LABELS[a], 0, 100, step=5, key=f'w_{a}', on_change=mark_custom)

    raw = {a: st.session_state[f'w_{a}'] for a in ASPECTS}
    total = sum(raw.values())
    if total > 0:
        weights = {a: raw[a] / total for a in ASPECTS}
        st.caption('Weights used: ' + ', '.join(f'{LABELS[a]} {weights[a]:.0%}' for a in ASPECTS))
    else:
        weights = None

    st.header('Filters')
    min_reviews = st.slider('Minimum number of reviews', 0, 200, 0, step=10,
                            help='Restaurants with very few reviews have less reliable scores.')
    search = st.text_input('Search restaurant name')
    top_n = st.selectbox('Show top', [10, 20, 50, 100], index=1)

tab_rank, tab_detail, tab_about = st.tabs(['Recommendations', 'Restaurant details', 'About'])

# ---------------- tab 1: ranking ----------------
with tab_rank:
    if weights is None:
        st.warning('All sliders are at 0. Give at least one attribute some importance to see recommendations.')
    else:
        pool = data[data['n_reviews'] >= min_reviews]           # filter first, then rank within the pool
        ranked = rank_restaurants(pool, weights) if not pool.empty else pool
        if search:
            ranked = ranked[ranked['Restaurant'].str.contains(search, case=False, na=False, regex=False)]

        if ranked.empty:
            if search and not data['Restaurant'].str.contains(search, case=False, na=False, regex=False).any():
                st.info(f'No restaurant names contain "{search}". Check the spelling or try part of the name.')
            elif search:
                st.info(f'Restaurants matching "{search}" have fewer than {min_reviews} reviews. '
                        'Lower the minimum number of reviews to see them.')
            else:
                st.info(f'No restaurants have at least {min_reviews} reviews. Try a lower minimum number of reviews.')
        else:
            st.markdown(f'<p class="list-title">Top {min(top_n, len(ranked))} of {len(ranked)} restaurants for you'
                        f'<span class="pill">{html.escape(st.session_state["profile"])}</span></p>',
                        unsafe_allow_html=True)
            show = ranked.head(top_n)
            table = pd.DataFrame({
                'Rank': show['rank'],
                'Restaurant': show['Restaurant'],
                'Match score': show['match_score'].round(2).astype(float),
                **{LABELS[a]: show[f'{a}_score'].astype(float) for a in ASPECTS},
                'Avg rating': show['avg_rating'].astype(float),
                'Reviews': show['n_reviews'].astype(int),
                'vs. rating-only rank': show['rank_change'].map(
                    lambda x: f'▲ {x}' if x > 0 else (f'▼ {-x}' if x < 0 else '–')),
            })
            arrow_cls = lambda x: 'up' if str(x).startswith('▲') else ('dn' if str(x).startswith('▼') else '')
            num = ['Match score'] + [LABELS[a] for a in ASPECTS] + ['Avg rating', 'Reviews']
            st.markdown(html_table(table, num_cols=num, cls_cols={'vs. rating-only rank': arrow_cls}),
                        unsafe_allow_html=True)
            st.caption('Scores are on a 1–5 scale. An empty cell means fewer than 5 reviews mentioned that '
                       'attribute, so its weight was shared among the other attributes. '
                       '"vs. rating-only rank" shows how many places the restaurant moved compared with a '
                       'ranking by average overall rating only.')

# ---------------- tab 2: details ----------------
with tab_detail:
    names = sorted(data['Restaurant'])
    choice = st.selectbox('Choose a restaurant', names)
    r = data[data['Restaurant'] == choice].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric('Average rating', f"{r['avg_rating']:.2f} / 5")
    c2.metric('Reviews', f"{int(r['n_reviews']):,}")
    if weights is not None:
        ranked_all = rank_restaurants(data, weights)
        row = ranked_all[ranked_all['Restaurant'] == choice]
        if not row.empty:
            c3.metric('Your match score', f"{row['match_score'].iloc[0]:.2f} / 5",
                      help=f"Rank {int(row['rank'].iloc[0])} of {len(ranked_all)} with your current weights")

    detail = pd.DataFrame({
        'Attribute': [LABELS[a] for a in ASPECTS],
        'Score': [r[f'{a}_score'] for a in ASPECTS],
        'Mentions': [int(r[f'{a}_n']) for a in ASPECTS],
    })
    has = detail.dropna(subset=['Score'])
    if not has.empty:
        chart = alt.Chart(has).mark_bar(cornerRadiusEnd=4, size=22, color='#2F5B3A').encode(
            x=alt.X('Score:Q', scale=alt.Scale(domain=[1, 5]), title='Attribute score (1–5)'),
            x2=alt.datum(1),   # bars start at 1, the lowest possible score
            y=alt.Y('Attribute:N', sort=None, title=None,
                    axis=alt.Axis(labelLimit=300, labelFontSize=14, labelPadding=10, labelColor='#2A2A2A', ticks=False, domain=False)),
            tooltip=['Attribute', alt.Tooltip('Score:Q', format='.2f'), 'Mentions'],
        ).properties(height=40 * len(has) + 30)
        st.altair_chart(chart)
    missing = detail[detail['Score'].isna()]
    for _, m in missing.iterrows():
        st.info(f"{m['Attribute']}: not enough evidence (only {m['Mentions']} mentions, at least 5 needed).")
    st.markdown(html_table(detail, num_cols=['Score', 'Mentions']), unsafe_allow_html=True)

# ---------------- tab 3: about ----------------
with tab_about:
    st.markdown(f"""
**How it works**

1. **Data:** {int(data['n_reviews'].sum()):,} English reviews of {len(data)} restaurants in Kuala Lumpur
   (Malaysia Restaurant Review Datasets, Kaggle).
2. **Finding opinions:** each review is split into sentences, and sentences mentioning food, price,
   service or dining environment are found using keyword lists.
3. **Sentiment:** a pre-trained aspect-based sentiment analysis model judges whether each sentence is
   positive or negative about that attribute. Together with the review's overall rating, this is
   converted to a 1–5 score.
4. **Restaurant scores:** review scores are averaged per restaurant. The average is adjusted so that
   restaurants with only a few reviews are pulled towards the overall average. An attribute needs at
   least 5 mentions to get a score.
5. **Your ranking:** your weights are combined with the attribute scores. If a restaurant has no score
   for an attribute, that weight is shared among its other attributes.

**Limitations**

- Scores come from what reviewers wrote, not from separate customer ratings for each attribute.
- Opinions written without an attribute word (e.g. "we waited 40 minutes") may be missed.
- Only English reviews are used, and location is not considered.
""")
