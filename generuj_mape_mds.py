import os
import json
import base64
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances, r2_score
import plotly.graph_objects as go


df_em = pd.read_excel("plik_pretest_filmy_caly.xlsx", sheet_name="Arkusz1")
df_img = pd.read_excel("obrazy_skompresowane.xlsx", sheet_name="Arkusz1")

df = pd.merge(
    df_em,
    df_img[["Podpis"]].drop_duplicates(),
    left_on="Film",
    right_on="Podpis",
    how="left"
)


EMOTION_LABELS = {
    "Radość": "Joy",
    "Duma": "Pride",
    "Smutek": "Sadness",
    "Strach": "Fear",
    "Wstyd": "Shame",
    "Wstręt": "Disgust",
    "Zaskoczenie": "Surprise",
    "Złość": "Anger",
    "Żal": "Regret"
}

def translate_emotion(name):
    return EMOTION_LABELS.get(str(name).strip(), str(name).strip())


m_cols = [c for c in df.columns if c.endswith("_M")]
sd_cols = [c for c in df.columns if c.endswith("_SD")]
emotions = [c.replace("_M", "") for c in m_cols]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[m_cols])


mds = MDS(n_components=2, random_state=42, normalized_stress="auto")
coords = mds.fit_transform(X_scaled)

df["MDS_1"] = coords[:, 0]
df["MDS_2"] = coords[:, 1]


orig_dist = pairwise_distances(X_scaled, metric="euclidean")
mds_dist = pairwise_distances(coords, metric="euclidean")

iu = np.triu_indices_from(orig_dist, k=1)
d_orig = orig_dist[iu]
d_mds = mds_dist[iu]

r2_val = float(r2_score(d_orig, d_mds))
corr_val = float(np.corrcoef(d_orig, d_mds)[0, 1])
explained_var_pct = float((corr_val ** 2) * 100.0)


def load_small_image_data_uri(film_id):
    folder = "obrazy"
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        path = os.path.join(folder, f"{film_id}{ext}")
        if os.path.exists(path):
            mime = "jpeg" if ext in [".jpg", ".jpeg"] else ext.lstrip(".")
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/{mime};base64,{b64}"
    return ""

records = []
hover_texts = []

for idx, row in df.iterrows():
    img_uri = load_small_image_data_uri(row["Film"])
    em_stats = []
    for em in emotions:
        m_val = float(row[f"{em}_M"])
        sd_val = float(row[f"{em}_SD"])
        em_stats.append({
            "emotion": translate_emotion(em),
            "mean": m_val,
            "sd": sd_val
        })
    em_stats_sorted = sorted(em_stats, key=lambda x: x["mean"], reverse=True)

    records.append({
        "film": str(row["Film"]),
        "mds1": round(float(row["MDS_1"]), 3),
        "mds2": round(float(row["MDS_2"]), 3),
        "img_uri": img_uri,
        "emotions": em_stats_sorted
    })

    top3_str = ", ".join([f"{e['emotion']}: {e['mean']:.2f}" for e in em_stats_sorted[:3]])
    hover_texts.append(
        f"<b>Stimulus: {row['Film']}</b><br>"
        f"MDS 1: {row['MDS_1']:.2f} | MDS 2: {row['MDS_2']:.2f}<br>"
        f"Top M: {top3_str}"
    )


single_color = "#2563eb"

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df["MDS_1"],
    y=df["MDS_2"],
    mode="markers+text",
    showlegend=False,
    text=df["Film"],
    textposition="top center",
    textfont=dict(size=10, color="#1f2937"),
    marker=dict(
        size=11,
        color=single_color,
        line=dict(width=1, color="#1e3a8a")
    ),
    customdata=list(range(len(df))),
    hovertext=hover_texts,
    hovertemplate="%{hovertext}<extra></extra>"
))

fig.update_layout(
    title="Two-Dimensional Map of Experimental Stimuli (MDS)",
    xaxis_title="MDS Dimension 1",
    yaxis_title="MDS Dimension 2",
    hovermode="closest",
    template="plotly_white",
    height=640,
    margin=dict(l=50, r=20, t=55, b=50),
    showlegend=False
)

plot_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

mds_params = {
    "n_components": 2,
    "n_stimuli": int(len(df)),
    "n_emotions": int(len(emotions)),
    "stress": round(float(mds.stress_), 4),
    "explained_var": round(explained_var_pct, 2),
    "r2": round(r2_val, 4)
}

html_page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MDS Map — CineStim</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0;
      padding: 16px;
      background: #f8f9fa;
      color: #1f2937;
    }}
    .params-bar {{
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 20px;
      font-size: 13px;
    }}
    .main-grid {{
      display: grid;
      grid-template-columns: 1fr 310px;
      gap: 16px;
      align-items: start;
    }}
    @media (max-width: 900px) {{
      .main-grid {{ grid-template-columns: 1fr; }}
    }}
    .chart-box, .inspector {{
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 10px;
    }}
    .inspector {{
      padding: 14px;
      font-size: 13px;
    }}
    .thumb-wrap {{
      text-align: center;
      margin: 10px 0;
      min-height: 70px;
    }}
    .thumb-wrap img {{
      width: 110px;
      height: auto;
      border-radius: 6px;
      border: 1px solid #d1d5db;
    }}
    .stat-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      background: #f3f4f6;
      padding: 8px;
      border-radius: 6px;
      margin-bottom: 10px;
      font-size: 12px;
    }}
    .em-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    .em-table th, .em-table td {{
      padding: 4px 6px;
      border-bottom: 1px solid #f1f5f9;
      text-align: left;
    }}
    .em-table th:last-child, .em-table td:last-child {{
      text-align: right;
    }}
  </style>
</head>
<body>
  <div class="params-bar">
    <div><strong>STRESS:</strong> {mds_params["stress"]}</div>
    <div><strong>EXPLAINED VARIANCE:</strong> {mds_params["explained_var"]}%</div>
    <div><strong>GOODNESS OF FIT R2:</strong> {mds_params["r2"]}</div>
    <div><strong>Layout:</strong> 2 dimensions | {mds_params["n_stimuli"]} stimuli | {mds_params["n_emotions"]} emotions</div>
  </div>

  <div class="main-grid">
    <div class="chart-box">
      {plot_html}
    </div>
    <div class="inspector" id="inspector">
      <h3 style="margin:0 0 4px 0;">Stimulus preview</h3>
      <div style="color:#6b7280;font-size:12px;">Hover over or click a point on the map</div>
      <div id="details"></div>
    </div>
  </div>

  <script>
    const data = {json.dumps(records, ensure_ascii=False)};

    function renderInspector(rec) {{
      const imgHtml = rec.img_uri
        ? `<div class="thumb-wrap"><img src="${{rec.img_uri}}" alt="${{rec.film}}"></div>`
        : `<div class="thumb-wrap" style="color:#9ca3af;font-size:12px;">No image found in obrazy/</div>`;

      const rows = rec.emotions.map(e =>
        `<tr><td>${{e.emotion}}</td><td>M = ${{e.mean.toFixed(2)}}, SD =${{e.sd.toFixed(2)}}</td></tr>`
      ).join("");

      document.getElementById("details").innerHTML = `
        <div style="margin-top:8px;"><strong>Stimulus:</strong> ${{rec.film}}</div>${{imgHtml}}
        <div class="stat-grid">
          <div><strong>MDS 1:</strong> ${{rec.mds1}}</div>
          <div><strong>MDS 2:</strong> ${{rec.mds2}}</div>
        </div>
        <table class="em-table">
          <thead><tr><th>Emotion</th><th>Statistics</th></tr></thead>
          <tbody>${{rows}}</tbody>
        </table>
      `;
    }}

    if (data.length > 0) {{
      renderInspector(data[0]);
    }}

    document.addEventListener("DOMContentLoaded", function() {{
      const plotDiv = document.querySelector(".plotly-graph-div");
      if (plotDiv) {{
        plotDiv.on("plotly_hover", function(ev) {{
          if (ev.points && ev.points.length > 0) {{
            const idx = ev.points[0].customdata;
            if (typeof idx === "number" && data[idx]) {{
              renderInspector(data[idx]);
            }}
          }}
        }});
        plotDiv.on("plotly_click", function(ev) {{
          if (ev.points && ev.points.length > 0) {{
            const idx = ev.points[0].customdata;
            if (typeof idx === "number" && data[idx]) {{
              renderInspector(data[idx]);
            }}
          }}
        }});
      }}
    }});
  </script>
</body>
</html>
"""

with open("mapa_mds.html", "w", encoding="utf-8") as f:
    f.write(html_page)

print("Saved updated mapa_mds.html")
