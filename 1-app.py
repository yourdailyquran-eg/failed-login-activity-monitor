"""
Failed-Login Activity Rate Monitor
Calculus Level One - Cybersecurity Project 1

Model (simulated classroom data, not a real security system):
    y(x)  = 0.5x^2 + 2x + 5     activity index of failed-login attempts
    y'(x) = x + 2               rate of change (index units per minute)
    y''(x)= 1                   convex: the index accelerates upward
Domain: x in [0, 7] minutes after monitoring starts.

Run with:  streamlit run app.py
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# 1. Project settings
# ----------------------------------------------------------------------------
PROJECT_TITLE = "Failed-Login Activity Rate Monitor"
SPECIALIZATION = "Cybersecurity - Level 3"
TEAM = "Mohamed Sedik"

X_MIN, X_MAX = 0.0, 7.0          # monitoring window, in minutes
AMBER_RATE = 5.0                 # classroom thresholds on y'(x)
RED_RATE = 7.0

C_GREEN, C_AMBER, C_RED = "#22c55e", "#f59e0b", "#ef4444"
C_ACCENT, C_TANGENT, C_TEXT = "#38bdf8", "#a78bfa", "#e7ecf7"


# ----------------------------------------------------------------------------
# 2. The model and its calculus
# ----------------------------------------------------------------------------
def activity_index(x: float) -> float:
    """y(x) = 0.5x^2 + 2x + 5"""
    return 0.5 * x ** 2 + 2 * x + 5


def growth_rate(x: float) -> float:
    """y'(x) = x + 2  (first derivative)"""
    return x + 2


def alert_for(rate: float) -> tuple:
    """Classroom alert level from the growth rate."""
    if rate >= RED_RATE:
        return "RED", C_RED, "Rapid growth - flag for review"
    if rate >= AMBER_RATE:
        return "AMBER", C_AMBER, "Watching - growth is picking up"
    return "GREEN", C_GREEN, "Calm - growth is slow"


# ----------------------------------------------------------------------------
# 3. Page + styling
# ----------------------------------------------------------------------------
st.set_page_config(page_title=PROJECT_TITLE, page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
  .stApp {
      background: radial-gradient(1100px 620px at 10% -12%, #16224a 0%, #0a1020 42%, #070a14 100%);
      color: #e7ecf7;
      font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
  }
  .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1240px; }
  [data-testid="stHeader"] { background: transparent; }
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }

  .hero {
      border: 1px solid rgba(56,189,248,.22);
      background: linear-gradient(135deg, rgba(23,34,72,.92) 0%, rgba(11,16,34,.92) 60%, rgba(28,20,58,.9) 100%);
      border-radius: 20px; padding: 26px 30px 22px 30px; margin-bottom: 18px;
      box-shadow: 0 18px 50px rgba(4,8,20,.55), inset 0 1px 0 rgba(255,255,255,.05);
      position: relative; overflow: hidden;
  }
  .hero:before {
      content: ""; position: absolute; right: -90px; top: -110px; width: 300px; height: 300px;
      background: radial-gradient(circle, rgba(56,189,248,.28), transparent 65%); filter: blur(6px);
  }
  .hero-badge {
      display: inline-block; font-size: 11px; letter-spacing: .18em; font-weight: 700;
      color: #7dd3fc; border: 1px solid rgba(56,189,248,.45); background: rgba(56,189,248,.10);
      padding: 5px 12px; border-radius: 999px; margin-bottom: 14px;
  }
  .hero h1 { font-size: 40px; line-height: 1.08; margin: 0 0 10px 0; font-weight: 800; letter-spacing: -.02em;
      background: linear-gradient(92deg, #ffffff 10%, #a5d8ff 55%, #c4b5fd 95%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .hero-sub { color: #9fb0cf; font-size: 15px; max-width: 780px; margin: 0 0 14px 0; line-height: 1.55; }
  .hero-meta { display: flex; gap: 10px; flex-wrap: wrap; }
  .chip { font-size: 12px; color: #c7d5ee; background: rgba(255,255,255,.05);
      border: 1px solid rgba(255,255,255,.10); padding: 6px 12px; border-radius: 999px; }
  .chip b { color: #ffffff; font-weight: 700; }

  .panel {
      border: 1px solid rgba(255,255,255,.09); background: rgba(17,23,49,.72);
      border-radius: 16px; padding: 18px 20px; height: 100%;
      box-shadow: 0 10px 28px rgba(4,8,20,.35);
  }
  .panel-title { font-size: 11px; letter-spacing: .16em; font-weight: 700; color: #7dd3fc; margin-bottom: 12px; }
  .formula { font-family: 'DejaVu Sans Mono', ui-monospace, monospace; font-size: 19px; color: #ffffff;
      background: rgba(56,189,248,.07); border-left: 3px solid #38bdf8;
      padding: 10px 14px; border-radius: 8px; margin-bottom: 10px; }
  .formula.alt { border-left-color: #a78bfa; background: rgba(167,139,250,.08); }
  .note { color: #93a4c4; font-size: 13px; line-height: 1.6; }
  .note b { color: #dbe6f8; }

  .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 4px 0; }
  .card { border-radius: 16px; padding: 16px 18px 15px 18px; background: linear-gradient(160deg, rgba(23,31,63,.95), rgba(13,18,38,.95));
      border: 1px solid rgba(255,255,255,.09); box-shadow: 0 10px 26px rgba(4,8,20,.35); }
  .card-label { font-size: 10.5px; letter-spacing: .15em; color: #8fa2c4; font-weight: 700; margin-bottom: 8px; }
  .card-value { font-size: 33px; font-weight: 800; line-height: 1.05; color: #ffffff; letter-spacing: -.02em; }
  .card-value small { font-size: 13px; font-weight: 600; color: #8fa2c4; letter-spacing: 0; }
  .card-sub { font-size: 11.5px; color: #8fa2c4; margin-top: 7px; line-height: 1.45; }
  .card.acc  { border-top: 3px solid #38bdf8; }
  .card.vio  { border-top: 3px solid #a78bfa; }
  .card.grn  { border-top: 3px solid #22c55e; }
  .card.amb  { border-top: 3px solid #f59e0b; }
  .card.red  { border-top: 3px solid #ef4444; }

  .decision { border-radius: 16px; padding: 18px 22px; margin-top: 6px;
      border: 1px solid rgba(255,255,255,.10); background: rgba(17,23,49,.75); }
  .decision-head { font-size: 11px; letter-spacing: .16em; font-weight: 700; color: #8fa2c4; margin-bottom: 9px; }
  .decision-body { font-size: 15.5px; line-height: 1.65; color: #eef3fb; }
  .pill { display: inline-block; font-weight: 800; font-size: 12px; letter-spacing: .12em;
      padding: 4px 12px; border-radius: 999px; margin-right: 8px; }

  .disclaimer { margin-top: 16px; font-size: 12.5px; line-height: 1.6; color: #f6c98a;
      background: rgba(245,158,11,.08); border: 1px dashed rgba(245,158,11,.45);
      border-radius: 12px; padding: 12px 16px; }

  div[data-testid="stSlider"] label p, div[data-testid="stButton"] button p { font-size: 14px; }
  .stButton > button {
      width: 100%; background: linear-gradient(95deg, #38bdf8, #818cf8); color: #06101f;
      border: 0; border-radius: 12px; padding: 12px 18px; font-weight: 800; font-size: 15px;
      letter-spacing: .02em; box-shadow: 0 12px 28px rgba(56,189,248,.28);
  }
  .stButton > button:hover { filter: brightness(1.07); color: #06101f; }
  [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
  h2, h3 { color: #e7ecf7 !important; }
  .sec { font-size: 13px; letter-spacing: .16em; font-weight: 700; color: #7dd3fc; margin: 22px 0 8px 0; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 4. Header
# ----------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="hero-badge">CALCULUS · LEVEL ONE · CYBERSECURITY · PROJECT 1</div>
  <h1>{PROJECT_TITLE}</h1>
  <p class="hero-sub">A dashboard that reads a simulated failed-login activity index over the first
  seven minutes of monitoring, uses the first derivative to measure how fast that activity grows,
  and raises a green / amber / red classroom alert when growth looks rapid.</p>
  <div class="hero-meta">
    <span class="chip">Prepared by <b>{TEAM}</b></span>
    <span class="chip">Specialization <b>{SPECIALIZATION}</b></span>
    <span class="chip">Model <b>y = 0.5x² + 2x + 5</b></span>
    <span class="chip">Data <b>simulated</b></span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 5. Input panel + model panel
# ----------------------------------------------------------------------------
if "x_committed" not in st.session_state:
    st.session_state.x_committed = 3.0
if "t2_committed" not in st.session_state:
    st.session_state.t2_committed = 6.0

left, right = st.columns([1.05, 1.35], gap="large")

with left:
    st.markdown('<div class="panel"><div class="panel-title">INPUT PANEL</div>', unsafe_allow_html=True)
    x_sel = st.slider("Time after monitoring starts, x (minutes)", X_MIN, X_MAX, 3.0, 0.1)
    t2_sel = st.slider("Compare the rate with a second time, t₂ (minutes)", X_MIN, X_MAX, 6.0, 0.1)
    go = st.button("⚡  Calculate activity & rate")
    st.markdown(
        '<div class="note">Press <b>Calculate</b> to send the selected times through the model. '
        "The results, the plot and the alert below always show the last calculated input.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

if go:
    st.session_state.x_committed = float(x_sel)
    st.session_state.t2_committed = float(t2_sel)

x = st.session_state.x_committed
t2 = st.session_state.t2_committed
y = activity_index(x)
rate = growth_rate(x)
y2 = activity_index(t2)
rate2 = growth_rate(t2)
level, level_color, level_text = alert_for(rate)

with right:
    st.markdown(
        f"""
<div class="panel">
  <div class="panel-title">MODEL PANEL</div>
  <div class="formula">y(x) = 0.5x² + 2x + 5</div>
  <div class="formula alt">y′(x) = dy/dx = x + 2</div>
  <div class="note">
    <b>Stationary point:</b> y′(x) = 0 → x = −2, which is outside the monitoring window 0 ≤ x ≤ 7.
    So the model has <b>no turning point inside the window</b>: the index rises on the whole interval,
    and the smallest value on [0, 7] sits at the left endpoint, x = 0, where y = 5.<br>
    <b>Second derivative:</b> y″(x) = 1 &gt; 0, so the curve is convex (it bends upward) and the
    growth rate itself increases by 1 unit/min every minute.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# 6. Results cards
# ----------------------------------------------------------------------------
delta = rate2 - rate
trend_word = "faster" if delta > 0 else ("slower" if delta < 0 else "at the same speed")
card_alert_class = "grn" if level == "GREEN" else ("amb" if level == "AMBER" else "red")

st.markdown('<div class="sec">RESULTS PANEL</div>', unsafe_allow_html=True)
st.markdown(
    f"""
<div class="cards">
  <div class="card acc">
    <div class="card-label">ACTIVITY INDEX  y(x)</div>
    <div class="card-value">{y:.2f} <small>units</small></div>
    <div class="card-sub">y({x:.1f}) = 0.5·{x:.1f}² + 2·{x:.1f} + 5</div>
  </div>
  <div class="card vio">
    <div class="card-label">GROWTH RATE  y′(x)</div>
    <div class="card-value">{rate:.2f} <small>units/min</small></div>
    <div class="card-sub">y′({x:.1f}) = {x:.1f} + 2 &nbsp;·&nbsp; tangent slope at x = {x:.1f}</div>
  </div>
  <div class="card {card_alert_class}">
    <div class="card-label">EDUCATIONAL ALERT</div>
    <div class="card-value" style="color:{level_color}">{level}</div>
    <div class="card-sub">{level_text}</div>
  </div>
  <div class="card acc">
    <div class="card-label">RATE COMPARISON</div>
    <div class="card-value">{delta:+.2f} <small>units/min</small></div>
    <div class="card-sub">y′({t2:.1f}) = {rate2:.2f} vs y′({x:.1f}) = {rate:.2f} → growth is {trend_word} at t₂</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 7. One model plot
# ----------------------------------------------------------------------------
def build_plot(x_now: float, t_now: float) -> plt.Figure:
    xs = np.linspace(X_MIN, X_MAX, 400)
    ys = activity_index(xs)
    fig, ax = plt.subplots(figsize=(11.4, 4.7), dpi=170)
    fig.patch.set_facecolor("#0d1226")
    ax.set_facecolor("#0d1226")

    ax.fill_between(xs, ys, 0, color=C_ACCENT, alpha=0.09, zorder=1)
    ax.plot(xs, ys, color=C_ACCENT, lw=2.8, zorder=3, label="y = 0.5x² + 2x + 5  (model)")

    # tangent line at the selected time
    y_now, slope = activity_index(x_now), growth_rate(x_now)
    tx = np.linspace(max(X_MIN, x_now - 2.0), min(X_MAX, x_now + 2.0), 80)
    ax.plot(
        tx, y_now + slope * (tx - x_now), "--", color="#e9d5ff", lw=2.1, zorder=4,
        label=f"tangent at x = {x_now:.1f}  (slope = y′ = {slope:.2f})",
    )
    ax.scatter([x_now], [y_now], s=170, color="#fbbf24", edgecolor="#0d1226", linewidth=2.2, zorder=7)
    ax.annotate(
        f"selected input\nx = {x_now:.1f} min,  y = {y_now:.2f}",
        (x_now, y_now), textcoords="offset points", xytext=(14, 16),
        color="#fbbf24", fontsize=9.5, fontweight="bold", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.45", fc="#1a2140", ec="#fbbf24", lw=1.1, alpha=0.96), zorder=8,
    )

    # comparison point
    y_two = activity_index(t_now)
    ax.scatter([t_now], [y_two], s=110, marker="D", color="#7dd3fc",
               edgecolor="#0d1226", linewidth=1.8, zorder=6)
    if t_now > 5.6:
        off, ha = (-12, -28), "right"
    elif t_now < 1.4:
        off, ha = (14, -40), "left"
    else:
        off, ha = (0, -30), "center"
    ax.annotate(
        f"comparison t₂ = {t_now:.1f}  (rate {growth_rate(t_now):.2f})",
        (t_now, y_two), textcoords="offset points", xytext=off,
        color="#7dd3fc", fontsize=9, ha=ha, zorder=9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#0b1020", ec="#1d4ed8", lw=0.8, alpha=0.92),
    )

    # interval minimum at x = 0
    ax.scatter([X_MIN], [activity_index(X_MIN)], s=70, color=C_GREEN, edgecolor="#0d1226",
               linewidth=1.6, zorder=6)
    ax.annotate(
        "interval minimum\nx = 0,  y = 5",
        (X_MIN, activity_index(X_MIN)), textcoords="offset points", xytext=(8, 30),
        color=C_GREEN, fontsize=8.8, linespacing=1.3,
    )

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(0, 50)
    ax.set_xlabel("x  ·  time after monitoring starts (minutes)", color="#9fb0cf", fontsize=10.5, labelpad=8)
    ax.set_ylabel("y  ·  failed-login activity index (simulated)", color="#9fb0cf", fontsize=10.5, labelpad=8)
    ax.set_title("Model curve, selected input and tangent line (rate of change)",
                 color=C_TEXT, fontsize=12.5, fontweight="bold", loc="left", pad=12)
    ax.grid(True, color="#ffffff", alpha=0.07, linestyle="-", linewidth=0.8)
    ax.tick_params(colors="#8fa2c4", labelsize=9.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2b3556")
    leg = ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor="#131a33",
                    edgecolor="#2b3556", labelcolor="#dbe6f8")
    leg.get_frame().set_alpha(0.95)
    fig.tight_layout()
    return fig


st.markdown('<div class="sec">VISUALIZATION</div>', unsafe_allow_html=True)
fig = build_plot(x, t2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# ----------------------------------------------------------------------------
# 8. Decision message
# ----------------------------------------------------------------------------
verdict = {
    "GREEN": f"At x = {x:.1f} min the index is <b>{y:.2f}</b> and rising at only <b>{rate:.2f} units/min</b>, "
             f"below the {AMBER_RATE:.1f} classroom threshold. The simulated activity is calm, so no alert is raised.",
    "AMBER": f"At x = {x:.1f} min the index is <b>{y:.2f}</b> and rising at <b>{rate:.2f} units/min</b>, "
             f"between {AMBER_RATE:.1f} and {RED_RATE:.1f}. Growth is picking up: in a monitoring console this is "
             f"the point where an analyst would start watching the trend more closely.",
    "RED": f"At x = {x:.1f} min the index is <b>{y:.2f}</b> and climbing at <b>{rate:.2f} units/min</b>, "
           f"above the {RED_RATE:.1f} rapid-growth threshold. Because y″ = 1 &gt; 0 the curve keeps steepening, "
           f"so waiting costs more than acting: in a real console this is when lockout counts and source IPs "
           f"would be checked.",
}[level]

st.markdown(
    f"""
<div class="decision">
  <div class="decision-head">DECISION MESSAGE</div>
  <div class="decision-body">
    <span class="pill" style="background:{level_color}22; color:{level_color}; border:1px solid {level_color}66">{level}</span>
    {verdict}
    Comparing the two times: y′({t2:.1f}) − y′({x:.1f}) = {rate2:.2f} − {rate:.2f} = <b>{delta:+.2f} units/min</b>,
    so the activity is growing <b>{trend_word}</b> at t₂ than at x.
  </div>
</div>
<div class="disclaimer">
  ⚠️ <b>Teaching model only.</b> These numbers are simulated classroom data from a fixed quadratic curve.
  This application is <b>not</b> a production intrusion-detection system: it does not read logs, network traffic
  or real accounts, it does not detect attacks, and its alert must never be used for a real security decision.
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 9. Simulated data table (x = 0..7)
# ----------------------------------------------------------------------------
with st.expander("📊  Simulated sample data  (x = 0 … 7 minutes)"):
    xd = np.arange(0, 8)
    table = pd.DataFrame({
        "x (min)": xd,
        "y = 0.5x² + 2x + 5": [round(float(activity_index(v)), 2) for v in xd],
        "y′ = x + 2 (units/min)": [round(float(growth_rate(v)), 2) for v in xd],
        "Δy from previous minute": ["—"] + [
            f"{activity_index(v) - activity_index(v - 1):.1f}" for v in xd[1:]
        ],
        "classroom alert": [alert_for(growth_rate(v))[0] for v in xd],
    })
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption(
        "The finite difference Δy between consecutive minutes equals the growth rate at the midpoint "
        "(mean value idea): Δy = 0.5(2x + 1) + 2. All values are simulated educational data."
    )
