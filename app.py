
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import minimize

# ==================================================
# QUANTVISTA 3.1 - PREMIUM PURPLE WEALTH STUDIO
# Mathematical Analysis for Finance
# ==================================================

st.set_page_config(
    page_title="QuantVista | Wealth Intelligence",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

PURPLE = "#a855f7"
PINK = "#e38bff"
CYAN = "#6ee7f9"
GOLD = "#fbbf24"
BG = "#100d1e"
PANEL = "#1b1630"
WHITE = "#f5efff"
DAYS = 252

# ==================================================
# PREMIUM USER INTERFACE
# ==================================================

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(
            ellipse at 85% 0%,
            #30204c 0%,
            transparent 42%
        ),
        linear-gradient(135deg, #171027, #0c0b18);
    color: #f5efff;
}

[data-testid="stHeader"] {
    background: rgba(12, 11, 24, 0.75);
}

[data-testid="stSidebar"] {
    background: #130e25;
    border-right: 1px solid #35244d;
}

[data-testid="stSidebar"] * {
    color: #f5efff;
}

.block-container {
    max-width: 1550px;
    padding-top: 3.5rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #f5efff !important;
}

.qv-hero {
    padding: 15px 24px;
    border-radius: 16px;
    background: linear-gradient(
        115deg,
        #24143e 0%,
        #1b1430 60%,
        #3b1c60 100%
    );
    border: 1px solid #493165;
    margin-bottom: 12px;
}

.qv-brand {
    color: #d6a4ff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.qv-hero h1 {
    font-size: 29px;
    margin: 5px 0;
    font-weight: 750;
    color: white !important;
}

.qv-hero p {
    color: #c9bbdf;
    font-size: 13px;
    margin: 4px 0;
}

.qv-card {
    padding: 17px;
    border-radius: 15px;
    background: linear-gradient(
        145deg, #231b3a, #171326
    );
    border: 1px solid #3c3055;
    min-height: 112px;
}

.qv-label {
    color: #b8aacd;
    font-size: 11px;
    letter-spacing: 0.5px;
}

.qv-number {
    color: white;
    font-size: 25px;
    font-weight: 750;
    margin-top: 8px;
}

.qv-note {
    color: #c48bff;
    font-size: 11px;
    margin-top: 6px;
}

.qv-feature {
    background:
        radial-gradient(
            circle at 90% 10%,
            #b54bf2,
            transparent 38%
        ),
        linear-gradient(
            135deg, #442176, #211336
        );
    border: 1px solid #7947ac;
    border-radius: 18px;
    padding: 20px;
    min-height: 210px;
}

.qv-feature h2 {
    color: white !important;
    font-size: 27px;
    margin: 10px 0;
}

.qv-feature p {
    color: #e0c9f7;
    font-size: 13px;
}

.qv-small {
    background: linear-gradient(
        120deg, #211833, #291c3d
    );
    border: 1px solid #46345f;
    border-radius: 12px;
    padding: 11px 15px;
    margin-bottom: 7px;
}

.qv-small-title {
    color: #bcaed1;
    font-size: 12px;
}

.qv-small-value {
    color: #f7eaff;
    font-size: 17px;
    font-weight: 700;
    margin-top: 3px;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(
        90deg, #6936c9, #c15bdb
    );
    color: white;
    border: none;
    border-radius: 12px;
}

div[data-testid="stMetric"] {
    background: #211932;
    border: 1px solid #403054;
    border-radius: 15px;
    padding: 16px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #403054;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# PSX STOCK DATABASE
# ==================================================

STOCKS = {
    "OGDC": "OGDC.KA",
    "Meezan Bank": "MEBL.KA",
    "Systems Limited": "SYS.KA",
    "Lucky Cement": "LUCK.KA",
    "Fauji Fertilizer": "FFC.KA",
    "MCB Bank": "MCB.KA",
    "Hub Power": "HUBC.KA",
    "Pakistan State Oil": "PSO.KA"
}

# ==================================================
# HISTORICAL DATA ENGINE
# ==================================================

@st.cache_data(ttl=1800, show_spinner=False)
def get_prices(tickers, period):
    data = yf.download(
        list(tickers),
        period=period,
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if data.empty:
        raise ValueError(
            "Yahoo Finance returned no market data."
        )

    prices = data["Close"]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.reindex(columns=list(tickers))

    prices = prices.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if any(prices.count() < 65):
        raise ValueError(
            "One or more stocks have insufficient data."
        )

    prices = prices.dropna()

    if len(prices) < 65:
        raise ValueError(
            "Not enough overlapping price observations."
        )

    return prices


@st.cache_data(show_spinner=False)
def demo_prices(tickers):
    rng = np.random.default_rng(2026)

    n = len(tickers)
    days = 756

    market = rng.normal(
        0.00035, 0.009, (days, 1)
    )

    noise = rng.normal(
        0.0002, 0.012, (days, n)
    )

    daily = 0.7 * market + noise

    prices = 100 * np.exp(
        np.cumsum(daily, axis=0)
    )

    dates = pd.bdate_range(
        end="2026-11-27",
        periods=days
    )

    return pd.DataFrame(
        prices,
        index=dates,
        columns=list(tickers)
    )

# ==================================================
# FINANCIAL MATHEMATICS
# ==================================================

def statistics(w, mu, cov, rf):
    expected_return = float(w @ mu)

    variance = float(w @ cov @ w)

    volatility = np.sqrt(
        max(variance, 0.0)
    )

    sharpe = (
        (expected_return - rf) / volatility
        if volatility > 1e-12
        else np.nan
    )

    return expected_return, volatility, sharpe


def optimize(
    mu, cov, rf, cap,
    method="min", target=None
):
    n = len(mu)

    if n * cap < 1 - 1e-9:
        return None

    if n == 1:
        if (
            target is not None
            and abs(mu[0] - target) > 1e-7
        ):
            return None
        return np.ones(1)

    bounds = [(0.0, cap)] * n

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: w.sum() - 1
        }
    ]

    if target is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w, t=target: w @ mu - t
        })

    def objective(w):
        r, v, _ = statistics(w, mu, cov, rf)

        if method == "sharpe":
            return -(r - rf) / max(v, 1e-10)

        return float(w @ cov @ w)

    starts = [np.ones(n) / n]

    for i in range(n):
        w = np.full(
            n, (1 - cap) / (n - 1)
        )
        w[i] = cap

        if np.all(w <= cap + 1e-9):
            starts.append(w)

    solutions = []

    for start in starts:
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 1200,
                "ftol": 1e-10
            }
        )

        if result.success:
            w = result.x

            valid = (
                abs(w.sum() - 1) < 1e-5
                and np.all(w >= -1e-6)
                and np.all(w <= cap + 1e-6)
            )

            if target is not None:
                valid = (
                    valid
                    and abs(w @ mu - target) < 1e-5
                )

            if valid:
                solutions.append(w)

    if not solutions:
        return None

    return min(solutions, key=objective)


def highest_return(mu, cap):
    weights = np.zeros(len(mu))
    remaining = 1.0

    for i in np.argsort(-mu):
        take = min(cap, remaining)
        weights[i] = take
        remaining -= take

        if remaining <= 1e-10:
            break

    return float(weights @ mu)


def monte_carlo(n, cap, count):
    rng = np.random.default_rng(42)

    if n == 1:
        return np.ones((1, 1))

    results = []

    for _ in range(60):
        sample = rng.dirichlet(
            np.ones(n) * 3,
            size=max(400, count)
        )

        valid = sample[
            np.max(sample, axis=1) <= cap + 1e-10
        ]

        results.extend(
            valid[:count - len(results)]
        )

        if len(results) >= count:
            break

    if not results:
        return np.empty((0, n))

    return np.array(results)

# ==================================================
# CHART STYLE
# ==================================================

def plot_style(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(color=WHITE),
        height=height,
        margin=dict(
            l=25, r=25, t=60, b=25
        ),
        legend=dict(
            orientation="h",
            y=-0.25
        )
    )

    return fig


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="qv-card">
            <div class="qv-label">{label}</div>
            <div class="qv-number">{value}</div>
            <div class="qv-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==================================================
# LEFT NAVIGATION
# ==================================================

with st.sidebar:
    st.markdown("## ✦ QuantVista")
    st.caption("WEALTH INTELLIGENCE STUDIO")
    st.divider()

    page = st.radio(
        "MENU",
        [
            "Dashboard",
            "Portfolio Builder",
            "Optimization Studio",
            "Risk Intelligence",
            "Future Wealth Lab"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    with st.expander(
        "Market & Data Settings",
        expanded=False
    ):
        source = st.radio(
            "Data Source",
            ["Demo", "Live PSX"]
        )

        period = st.selectbox(
            "Historical Period",
            ["1y", "3y", "5y"],
            index=1
        )

    with st.expander(
        "Investment Settings",
        expanded=False
    ):
        capital = st.number_input(
            "Capital (PKR)",
            min_value=1000,
            value=100000,
            step=10000
        )

        rf = st.number_input(
            "Risk-free rate (%)",
            0.0, 40.0, 10.0, 0.5
        ) / 100

        cap_pct = st.slider(
            "Maximum Stock Weight (%)",
            20, 100, 40, 5
        )

        cap = cap_pct / 100

        profile = st.selectbox(
            "Investor Profile",
            [
                "Conservative",
                "Balanced",
                "Growth"
            ]
        )

        years = st.slider(
            "Investment Horizon (Years)",
            1, 15, 5
        )

    with st.expander(
        "Selected Stocks",
        expanded=False
    ):
        selected = st.multiselect(
            "PSX Companies",
            list(STOCKS.keys()),
            default=list(STOCKS.keys())[:5]
        )

    st.divider()
    st.caption("● QuantVista 3.1")
    st.caption(
        "Mathematical Analysis for Finance"
    )

# ==================================================
# PORTFOLIO ENGINE
# ==================================================

if not selected:
    st.warning(
        "Please select at least one stock."
    )
    st.stop()

tickers = tuple(
    STOCKS[x] for x in selected
)

n = len(tickers)

if n * cap < 1 - 1e-9:
    st.error(
        f"{n} stocks cannot satisfy a "
        f"{cap_pct}% maximum allocation. "
        "Increase the limit."
    )
    st.stop()

try:
    with st.spinner(
        "Preparing your financial dashboard..."
    ):
        if source == "Demo":
            prices = demo_prices(tickers)
        else:
            prices = get_prices(tickers, period)

        returns = prices.pct_change().dropna()

        mu = (
            returns.mean().to_numpy() * DAYS
        )

        cov = (
            returns.cov().to_numpy() * DAYS
        )

        cov = (cov + cov.T) / 2

        equal_w = np.ones(n) / n

        min_w = optimize(
            mu, cov, rf, cap, "min"
        )

        max_w = optimize(
            mu, cov, rf, cap, "sharpe"
        )

        if min_w is None or max_w is None:
            raise ValueError(
                "Optimization did not converge."
            )

except Exception as error:
    st.error(
        f"Analysis failed: {error}"
    )
    st.info(
        "Choose Demo mode to test offline."
    )
    st.stop()

profiles = {
    "Conservative": min_w,
    "Balanced": (min_w + max_w) / 2,
    "Growth": max_w
}

weights = profiles[profile]

ret, vol, sharpe = statistics(
    weights, mu, cov, rf
)

allocation = pd.DataFrame({
    "Stock": selected,
    "Weight (%)": weights * 100,
    "Investment (PKR)": weights * capital
})

strategies = {
    "Equal Weight": equal_w,
    "Minimum Risk": min_w,
    "Maximum Sharpe": max_w,
    "Your Portfolio": weights
}

summary = []

for name, w in strategies.items():
    r, v, s = statistics(
        w, mu, cov, rf
    )

    summary.append({
        "Strategy": name,
        "Return (%)": round(r * 100, 2),
        "Risk (%)": round(v * 100, 2),
        "Sharpe": (
            round(s, 3)
            if np.isfinite(s)
            else np.nan
        )
    })

summary_df = pd.DataFrame(summary)

# ==================================================
# COMPACT PREMIUM HEADER
# ==================================================

st.markdown(
    f"""
    <div class="qv-hero">
        <div class="qv-brand">
            ✦ QUANTVISTA / WEALTH STUDIO
        </div>
        <h1>{page}</h1>
        <p>
            Investment intelligence,
            beautifully simplified.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

if source == "Demo":
    st.caption(
        "● DEMO DATA — Synthetic prices for "
        "educational testing; not actual "
        "PSX observations."
    )
else:
    st.caption(
        f"● PSX historical data: "
        f"{prices.index[0].date()} to "
        f"{prices.index[-1].date()}"
    )

# ==================================================
# PAGE 1 - DASHBOARD
# ==================================================

if page == "Dashboard":

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TOTAL INVESTMENT",
            f"Rs. {capital:,.0f}",
            f"{n} stocks in portfolio"
        )

    with c2:
        metric_card(
            "ESTIMATED ANNUAL RETURN",
            f"{ret * 100:.2f}%",
            "Historical annualized estimate"
        )

    with c3:
        metric_card(
            "PORTFOLIO VOLATILITY",
            f"{vol * 100:.2f}%",
            "Annualized standard deviation"
        )

    st.write("")

    main, side = st.columns(
        [2.2, 1],
        gap="medium"
    )

    with main:
        st.subheader(
            "Portfolio Performance"
        )

        normalized = (
            prices / prices.iloc[0] * 100
        )

        weighted_index = (
            normalized @ weights
        )

        fig = go.Figure()

        stock_colors = [
            "#7464d8",
            "#5b7cdb",
            "#8a6ecb",
            "#557caa",
            "#9d709f",
            "#4e9caa",
            "#bb8f67",
            "#6c8a77"
        ]

        for i, symbol in enumerate(tickers):
            fig.add_trace(
                go.Scatter(
                    x=normalized.index,
                    y=normalized[symbol],
                    name=selected[i],
                    mode="lines",
                    line=dict(
                        color=stock_colors[
                            i % len(stock_colors)
                        ],
                        width=1.4
                    ),
                    opacity=0.32,
                    hovertemplate=(
                        "%{x|%d %b %Y}<br>"
                        "Index: %{y:.2f}"
                        "<extra></extra>"
                    )
                )
            )

        fig.add_trace(
            go.Scatter(
                x=normalized.index,
                y=weighted_index,
                name="Your Portfolio",
                mode="lines",
                line=dict(
                    color=PINK,
                    width=3.8,
                    shape="spline",
                    smoothing=0.35
                ),
                fill="tozeroy",
                fillcolor="rgba(188,94,245,0.10)",
                hovertemplate=(
                    "%{x|%d %b %Y}<br>"
                    "Portfolio index: %{y:.2f}"
                    "<extra></extra>"
                )
            )
        )

        fig.update_layout(
            title=dict(
                text="Portfolio Performance Overview",
                font=dict(
                    size=17,
                    color=WHITE
                )
            ),
            xaxis=dict(
                title=None,
                showgrid=False,
                showline=False
            ),
            yaxis=dict(
                title="Index (Base = 100)",
                gridcolor="rgba(180,150,220,0.10)",
                zeroline=False
            ),
            hovermode="x unified",
            showlegend=True
        )

        st.plotly_chart(
            plot_style(fig, 435),
            use_container_width=True
        )

        st.caption(
            "The portfolio line is a fixed-weight "
            "combination of normalized stock prices, "
            "not a rebalanced portfolio backtest."
        )

    with side:
        st.markdown(
            f"""
            <div class="qv-feature">
                <div class="qv-label">
                    YOUR PORTFOLIO
                </div>
                <h2>Rs. {capital:,.0f}</h2>
                <p>{profile} Strategy</p>
                <p>Estimated Sharpe Ratio</p>
                <h2>
                    {sharpe:.2f}
                </h2>
                <p>{n} PSX stocks selected</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")
        st.subheader("Top Holdings")

        top = allocation.sort_values(
            "Weight (%)",
            ascending=False
        ).head(4)

        for _, item in top.iterrows():
            st.markdown(
                f"""
                <div class="qv-small">
                    <div class="qv-small-title">
                        {item['Stock']}
                    </div>
                    <div class="qv-small-value">
                        {item['Weight (%)']:.1f}%
                    </div>
                    <div class="qv-note">
                        Rs. {item['Investment (PKR)']:,.0f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.subheader(
        "Your Asset Collection"
    )

    cols = st.columns(min(n, 4))

    for i, name in enumerate(selected):
        with cols[i % len(cols)]:
            st.markdown(
                f"""
                <div class="qv-small">
                    <div class="qv-small-title">
                        {name}
                    </div>
                    <div class="qv-small-value">
                        {weights[i] * 100:.1f}%
                    </div>
                    <div class="qv-note">
                        Rs. {weights[i] * capital:,.0f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

# ==================================================
# PAGE 2 - PORTFOLIO BUILDER
# ==================================================

elif page == "Portfolio Builder":

    st.subheader(
        "Design Your Investment Portfolio"
    )

    st.write(
        "Choose stocks and investment preferences "
        "using the settings in the left navigation."
    )

    left, right = st.columns([1, 1.3])

    with left:
        fig = px.pie(
            allocation,
            names="Stock",
            values="Investment (PKR)",
            hole=0.65,
            title="Your Investment Mix"
        )

        st.plotly_chart(
            plot_style(fig, 440),
            use_container_width=True
        )

    with right:
        st.subheader(
            "Allocation Breakdown"
        )

        st.dataframe(
            allocation.round(2),
            hide_index=True,
            use_container_width=True
        )

        st.metric(
            "Total Investment",
            f"Rs. {capital:,.0f}"
        )

        st.metric(
            "Estimated Sharpe Ratio",
            f"{sharpe:.2f}"
        )

    st.subheader(
        "Stock Statistics"
    )

    asset_stats = pd.DataFrame({
        "Stock": selected,
        "Expected Return (%)":
            np.round(mu * 100, 2),
        "Volatility (%)":
            np.round(
                np.sqrt(
                    np.maximum(np.diag(cov), 0)
                ) * 100,
                2
            )
    })

    st.dataframe(
        asset_stats,
        hide_index=True,
        use_container_width=True
    )

# ==================================================
# PAGE 3 - OPTIMIZATION STUDIO
# ==================================================

elif page == "Optimization Studio":

    st.subheader(
        "Discover Your Optimal Portfolio"
    )

    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True
    )

    if n >= 2:
        samples = monte_carlo(
            n, cap, 1500
        )

        fig = go.Figure()

        if len(samples):
            sim_returns = samples @ mu

            sim_vol = np.sqrt(
                np.maximum(
                    np.einsum(
                        "ij,jk,ik->i",
                        samples,
                        cov,
                        samples
                    ),
                    0
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=sim_vol * 100,
                    y=sim_returns * 100,
                    mode="markers",
                    name="Possible Allocations",
                    marker=dict(
                        size=5,
                        opacity=0.45,
                        color=sim_returns * 100,
                        colorscale="Purples"
                    )
                )
            )

        low = float(min_w @ mu)

        high = highest_return(
            mu, cap
        )

        points = []

        if high - low > 1e-7:
            for target in np.linspace(
                low, high, 35
            ):
                w = optimize(
                    mu,
                    cov,
                    rf,
                    cap,
                    method="min",
                    target=target
                )

                if w is not None:
                    r, v, _ = statistics(
                        w, mu, cov, rf
                    )

                    points.append(
                        (v * 100, r * 100)
                    )

        if points:
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in points],
                    y=[p[1] for p in points],
                    mode="lines",
                    name="Efficient Frontier",
                    line=dict(
                        color=PINK,
                        width=4
                    )
                )
            )

        for label, w, color in [
            ("Minimum Risk", min_w, CYAN),
            ("Maximum Sharpe", max_w, GOLD),
            ("Your Portfolio", weights, PINK)
        ]:
            r, v, _ = statistics(
                w, mu, cov, rf
            )

            fig.add_trace(
                go.Scatter(
                    x=[v * 100],
                    y=[r * 100],
                    mode="markers",
                    name=label,
                    marker=dict(
                        size=15,
                        color=color
                    )
                )
            )

        fig.update_layout(
            title=(
                "Efficient Frontier & "
                "Feasible Portfolios"
            ),
            xaxis_title="Annualized Risk (%)",
            yaxis_title="Expected Return (%)"
        )

        st.plotly_chart(
            plot_style(fig, 510),
            use_container_width=True
        )

        st.caption(
            f"{len(samples)} feasible Monte Carlo "
            "portfolios generated."
        )

    else:
        st.info(
            "Select at least two stocks."
        )

    st.subheader(
        "Strategy Comparison"
    )

    fig_bar = px.bar(
        summary_df,
        x="Strategy",
        y=["Return (%)", "Risk (%)"],
        barmode="group",
        color_discrete_sequence=[
            PURPLE, CYAN
        ]
    )

    st.plotly_chart(
        plot_style(fig_bar),
        use_container_width=True
    )

# ==================================================
# PAGE 4 - RISK INTELLIGENCE
# ==================================================

elif page == "Risk Intelligence":

    st.subheader(
        "Understand Your Investment Risk"
    )

    portfolio_daily = (
        returns.to_numpy() @ weights
    )

    losses = (
        -portfolio_daily * capital
    )

    var = float(
        np.quantile(losses, 0.95)
    )

    cvar = float(
        losses[losses >= var].mean()
    )

    a, b, c = st.columns(3)

    a.metric(
        "Historical 1-Day VaR (95%)",
        f"Rs. {max(var, 0):,.0f}"
    )

    b.metric(
        "Historical 1-Day CVaR (95%)",
        f"Rs. {max(cvar, 0):,.0f}"
    )

    c.metric(
        "Worst Observed Daily Loss",
        f"Rs. {max(losses.max(), 0):,.0f}"
    )

    left, right = st.columns(2)

    with left:
        fig_hist = px.histogram(
            x=portfolio_daily * 100,
            nbins=40,
            title="Daily Return Distribution",
            labels={
                "x": "Daily Return (%)"
            }
        )

        st.plotly_chart(
            plot_style(fig_hist),
            use_container_width=True
        )

    with right:
        corr = returns.corr()

        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            title="Asset Correlation Matrix"
        )

        st.plotly_chart(
            plot_style(fig_corr),
            use_container_width=True
        )

    st.subheader(
        "Market Stress Simulator"
    )

    scenarios = {
        "Baseline": (0, 1),
        "Bull Market": (0.08, 0.90),
        "Bear Market": (-0.12, 1.30),
        "Interest Rate Shock": (-0.05, 1.15)
    }

    stress = pd.DataFrame([
        {
            "Scenario": name,
            "Expected Return (%)":
                round((ret + shift) * 100, 2),
            "Volatility (%)":
                round(vol * mult * 100, 2)
        }
        for name, (shift, mult)
        in scenarios.items()
    ])

    st.dataframe(
        stress,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Historical VaR and CVaR are estimates. "
        "Stress scenarios are illustrative assumptions."
    )

# ==================================================
# PAGE 5 - FUTURE WEALTH LAB
# ==================================================

elif page == "Future Wealth Lab":

    st.subheader(
        "Explore Your Financial Future"
    )

    timeline = np.arange(
        years + 1
    )

    wealth = pd.DataFrame({
        "Year": timeline
    })

    for name, w in strategies.items():
        r, v, s = statistics(
            w, mu, cov, rf
        )

        if 1 + r > 0:
            wealth[name] = (
                capital * (1 + r) ** timeline
            )
        else:
            wealth[name] = np.nan

    fig_wealth = px.line(
        wealth,
        x="Year",
        y=list(strategies.keys()),
        markers=True,
        title="Illustrative Investment Growth (PKR)",
        color_discrete_sequence=[
            PURPLE,
            CYAN,
            PINK,
            GOLD
        ]
    )

    st.plotly_chart(
        plot_style(fig_wealth, 480),
        use_container_width=True
    )

    st.dataframe(
        wealth.round(0),
        hide_index=True,
        use_container_width=True
    )

    st.subheader(
        "Download Your Analysis"
    )

    st.download_button(
        "Download Portfolio Allocation",
        allocation.to_csv(index=False),
        file_name="QuantVista_Allocation.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Strategy Comparison",
        summary_df.to_csv(index=False),
        file_name="QuantVista_Strategies.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Wealth Projection",
        wealth.to_csv(index=False),
        file_name="QuantVista_Wealth.csv",
        mime="text/csv"
    )

    st.warning(
        "Future values assume constant historical "
        "estimated returns. They exclude inflation, "
        "taxes and fees and are not forecasts."
    )

# ==================================================
# APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(
    "✦ QUANTVISTA 3.1 | "
    "Mathematical Analysis for Finance | "
    "Educational portfolio analytics. "
    "Historical performance does not "
    "guarantee future returns."
)
